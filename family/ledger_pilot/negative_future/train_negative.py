"""Fit the probability of each candidate event's observed absence over one specified step."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import signal
import sys
import time

# If decoder.py and train.py sit next to this file they are imported from here;
# in this repository they sit one level up, in family/ledger_pilot, which is then put on sys.path.
HERE = Path(__file__).resolve().parent
if not (HERE / "decoder.py").is_file():
    sys.path.insert(0, str(HERE.parent))

# SHA-256 of the parent checkpoint that train fine-tunes. It is not part of this release, so train and predict
# refuse every checkpoint shipped here; ladder.py and ladder2.py import only strict_fp32() from this file.
PARENT_SHA = "d8b76a47acd29549eebbee35c769ba8865edbd68e8f1e94fe396b159dad73c5c"
SEED = 120412


def read_rows(path):
    with path.open(encoding="utf-8-sig") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{path}: empty or duplicate ids")
    return rows


def targets(row):
    labels = row["excluded"]
    if len(labels) != len(row["candidates"]) or not labels:
        raise ValueError(f"{row['id']}: target width")
    if any(x is not None and (type(x) is not int or x not in (0, 1)) for x in labels):
        raise ValueError(f"{row['id']}: expected observed absence 0, 1 or null")
    return labels


def json_output(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def architecture():
    import torch
    from torch import nn
    from train import Selectors, HEAD_WIDTH

    class Absence(Selectors):
        """One logit per possible event, with no normalization across events."""

        def __init__(self, backbone):
            super().__init__(backbone)
            self.event_readout = nn.Linear(4, 1)

        def forward(self, ids, query_position, end_positions, instruction_end):
            net = self.backbone
            row = torch.arange(ids.size(0), device=ids.device)
            h = net.token(ids) + net.pos(torch.arange(ids.size(1), device=ids.device))
            for block in net.blocks:
                h = block(h)
            h = net.norm(h)
            # The prefix represents the query and its history, each end represents
            # an event, and the final token sees the entire list of possible events.
            q = self.query(h[row, instruction_end]).view(-1, 2, HEAD_WIDTH)
            window = self.query(h[row, query_position]).view(-1, 2, HEAD_WIDTH)
            evidence = self.key(h[row[:, None], end_positions.clamp_min(0)])
            def relative(vector):
                return (vector @ evidence.transpose(1, 2) -
                        (vector * self.missing).sum(-1, keepdim=True)) / math.sqrt(HEAD_WIDTH)
            features = torch.cat((relative(q), relative(window)), dim=1).transpose(1, 2)
            return self.event_readout(features).squeeze(-1)

    return Absence


def strict_fp32():
    import torch
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise RuntimeError("TF32 still enabled")


def load_model(path, device, *, record_training_parent=False):
    import torch
    from decoder import Config, Decoder, Tokenizer, sha256
    import decoder
    blob = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    if blob["decoder_sha256"] != sha256(Path(decoder.__file__)):
        raise ValueError("Decoder code differs from the checkpoint's")
    new = blob.get("kind") == "observed_absence"
    input_sha256 = sha256(path) if record_training_parent or not new else None
    if not new and input_sha256 != PARENT_SHA:
        raise ValueError("The parent checkpoint's SHA-256 differs from PARENT_SHA")
    # parent_sha256 always holds the original ancestor; original_ancestor_sha256, missing from older checkpoints,
    # must agree with it when present.
    if new and (blob["parent_sha256"] != PARENT_SHA
                or blob.get("original_ancestor_sha256", PARENT_SHA) != PARENT_SHA):
        raise ValueError("Wrong saved ancestor")
    tok = Tokenizer(blob["pieces"])
    with torch.device("meta"):
        model = architecture()(Decoder(Config(**blob["config"])))
    if not new:
        # A fresh neutral event head gives each candidate independent odds near
        # 1:1. The head is drawn from the fixed SEED, so every load of the parent starts from the same head.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            blob["model"]["event_readout.weight"] = torch.randn(1, 4) * 0.05
        blob["model"]["event_readout.bias"] = torch.zeros(1)
    model.load_state_dict(blob["model"], strict=True, assign=True)
    model.to(device)
    if any(p.dtype != torch.float32 or not p.requires_grad for p in model.parameters()):
        raise RuntimeError("A parameter is frozen or is not FP32")
    metadata = dict(config=blob["config"], pieces=tok.pieces, decoder_sha256=blob["decoder_sha256"],
                    kind="observed_absence", parent_sha256=PARENT_SHA)
    if record_training_parent:
        metadata.update(original_ancestor_sha256=PARENT_SHA, immediate_parent_sha256=input_sha256)
    return model, tok, metadata


def encode(rows, tok, context):
    from train import encoded
    data = encoded(rows, tok, context)
    return [(ids, ends, len(tok.encode(r["instruction"])) + 1)
            for (ids, ends), r in zip(data, rows)]


def batch(model, data, rows, ix, device, with_gold):
    import torch
    from train import batch_tensors
    selected = [data[i] for i in ix]
    ids, q, ends = batch_tensors([(ids, ends) for ids, ends, _ in selected], device)
    prefix = torch.tensor([pos for _, _, pos in selected], device=device)
    logits = model(ids, q, ends, prefix)
    if not with_gold:
        return logits
    labels = [[-1 if x is None else x for x in targets(rows[i])] for i in ix]
    y = torch.tensor([s + [-1] * (logits.shape[1]-len(s)) for s in labels],
                     device=device, dtype=torch.float32)
    return logits, y


def bce(logits, y):
    from torch.nn import functional as F
    known = y >= 0
    return F.binary_cross_entropy_with_logits(logits[known], y[known], reduction="sum"), known.sum()


def evaluation(model, rows, data, size, device, with_gold):
    import torch
    model.eval()
    total = known = 0
    preds = []
    with torch.inference_mode():
        for i in range(0, len(rows), size):
            ix = list(range(i, min(i + size, len(rows))))
            result = batch(model, data, rows, ix, device, with_gold)
            if with_gold:
                logits, y = result
                loss, count = bce(logits, y)
                total += loss.item()
                known += count.item()
            else:
                for j, p in zip(ix, result.sigmoid().tolist()):
                    vals = p[:len(rows[j]["candidates"])]
                    if not all(math.isfinite(x) for x in vals):
                        raise RuntimeError("Nonfinite prediction")
                    preds.append(dict(id=rows[j]["id"], p_absent=vals))
    if with_gold and (not known or not math.isfinite(total)):
        raise ValueError("Empty or nonfinite dev loss")
    return total / known if with_gold else preds


def samples(model):
    out = {}
    for name, param in model.named_parameters():
        if name.endswith(".qkv.weight") or name in ("backbone.token.weight", "query.weight",
                                                      "key.weight", "missing", "event_readout.weight"):
            out[name] = param.detach().flatten()[:64].cpu().clone()
    return out


def train(args):
    import torch
    from decoder import atomic_json, clock_utc, json_text, sha256
    from train import save
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    strict_fp32()
    started = time.monotonic()
    def timeout(*_):
        raise TimeoutError("Wall clock budget exceeded")
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, args.seconds)
    args.out.mkdir(exist_ok=False, parents=True)
    def event(kind, **kv):
        item = json_text(dict(event=kind, utc=clock_utc(), **kv))
        with (args.out / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(item+"\n")
        print(item, flush=True)
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    m, tok, metadata = load_model(args.checkpoint, device, record_training_parent=True)
    source_weights = samples(m)
    all_train, dev_rows = read_rows(args.train), read_rows(args.dev)
    train_rows = [r for r in all_train if any(x is not None for x in targets(r))]
    if not train_rows or not any(x is not None for r in dev_rows for x in targets(r)):
        raise ValueError("Need observed outcomes in both train and development")
    train_keys = {(r["instruction"], tuple(r["candidates"])) for r in all_train}
    if any((r["instruction"],tuple(r["candidates"])) in train_keys for r in dev_rows):
        raise ValueError("Dev input occurs in training")
    train_data, dev_data = [encode(rows, tok, m.backbone.cfg.context) for rows in (train_rows,dev_rows)]
    head = [p for n,p in m.named_parameters() if not n.startswith("backbone.")]
    trunk = list(m.backbone.parameters())
    optimizer = torch.optim.AdamW([dict(params=trunk, lr=args.trunk_lr), dict(params=head, lr=args.head_lr)],
                                  fused=True, weight_decay=0.01)
    opt_ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    if len(opt_ids) != len(set(opt_ids)) or set(opt_ids) != {id(p) for p in m.parameters()}:
        raise ValueError("Optimizer parameter coverage")
    # run.json keeps parent (the original ancestor) beside the two explicit keys, which best.pt carries as well.
    setup = dict(parent=PARENT_SHA, original_ancestor_sha256=metadata["original_ancestor_sha256"],
                 immediate_parent_sha256=metadata["immediate_parent_sha256"],
                 parameters=sum(p.numel() for p in m.parameters()), dtype="float32",
                 autocast=False, tf32=False, optimizer="AdamW all parameters",
                 train_sha256=sha256(args.train), dev_sha256=sha256(args.dev), source_sha256=sha256(Path(__file__)),
                 train=len(train_rows), train_total=len(all_train), train_unknown_only_rows=len(all_train)-len(train_rows),
                 dev=len(dev_rows), dev_unknown_only_rows=sum(all(x is None for x in targets(r)) for r in dev_rows),
                 train_domains=dict(Counter(r.get("domain","unnamed") for r in train_rows)),
                 train_max_length=max(len(d[0]) for d in train_data), head_lr=args.head_lr, trunk_lr=args.trunk_lr,
                 batch_size=args.batch_size, epochs=args.epochs, seconds=args.seconds, seed=SEED)
    atomic_json(args.out / "run.json", setup)
    event("ready", **setup)
    baseline = evaluation(m, dev_rows, dev_data, args.batch_size, device, True)
    event("initial_dev", nll=baseline)
    best_loss, best, step = float("inf"), None, 0
    rng = random.Random(SEED)
    progress = time.monotonic()
    train_deadline = started + args.seconds - max(28, min(80, args.seconds * .12))
    for epoch in range(1, args.epochs+1):
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        chunks = []
        size = args.batch_size
        for j in range(0,len(order),16*size):
            bucket = sorted(order[j:j+16*size], key=lambda i:len(train_data[i][0]))
            chunks.extend(bucket[k:k+size] for k in range(0,len(bucket),size))
        rng.shuffle(chunks)
        start_step = step
        for ix in chunks:
            if time.monotonic() >= train_deadline:
                break
            m.train()
            optimizer.zero_grad(set_to_none=True)
            logits,y = batch(m, train_data, train_rows, ix, device, True)
            total, n = bce(logits,y)
            loss = total/n
            loss.backward()
            if step == 0:
                absent = [name for name,p in m.named_parameters() if p.grad is None]
                if absent:
                    raise RuntimeError(f"No gradient for {absent}")
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if step == 1 or time.monotonic()-progress > 20:
                event("progress", step=step, epoch=epoch, loss=loss.item())
                progress = time.monotonic()
            # Keep a dev-selected checkpoint from the first step on, so a slower device still yields one.
            # Held-out prompts and their labels never reach this command.
            if step == 1 or step % args.check_every == 0 or ix is chunks[-1] or time.monotonic() >= train_deadline:
                value = evaluation(m, dev_rows, dev_data, size, device, True)
                event("dev", step=step, epoch=epoch, nll=value)
                if value < best_loss:
                    best_loss = value
                    sample = samples(m)
                    deltas = {key: (sample[key]-source_weights[key]).abs().max().item() for key in sample}
                    receipt = save(args.out/"best.pt", dict(**metadata,step=step,model=m.state_dict()))
                    best = dict(**receipt,step=step,dev_nll=value,sampled_max_abs_parameter_deltas=deltas)
                    atomic_json(args.out/"best.json",best)
                    event("selected",step=step,dev_nll=value,sha256=receipt["sha256"])
        if step == start_step or time.monotonic() >= train_deadline:
            break
    if not best:
        raise RuntimeError("No measured optimizer update")
    result = dict(steps=step,initial_dev_nll=baseline,best=best,elapsed_s=time.monotonic()-started,
                  lowest_dev_includes_initial=False,end_utc=clock_utc())
    atomic_json(args.out/"result.json",result)
    event("completed",step=step,selected_step=best["step"],elapsed_s=result["elapsed_s"])
    signal.setitimer(signal.ITIMER_REAL,0)


def predict(args):
    import torch
    from decoder import json_text
    strict_fp32()
    device = torch.device(args.device)
    m, tok, _ = load_model(args.checkpoint,device)
    rows = read_rows(args.inputs)
    if any(set(row) & {"excluded","forbidden","p_absent"} for row in rows):
        raise ValueError("Blind prompt contains gold")
    data = encode(rows,tok,m.backbone.cfg.context)
    preds = evaluation(m,rows,data,args.batch_size,device,False)
    with args.out.open("x",encoding="utf-8") as f:
        for p in preds:
            f.write(json_text(p)+"\n")
    print(f"Blind predictions: {len(preds)}",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action",required=True)
    fit = subs.add_parser("train")
    for key in ("checkpoint","train","dev","out"):
        fit.add_argument("--"+key,type=Path,required=True)
    fit.add_argument("--batch-size",type=int,default=4)
    fit.add_argument("--epochs",type=int,default=3)
    fit.add_argument("--seconds",type=int,required=True)
    fit.add_argument("--check-every",type=int,default=40)
    fit.add_argument("--trunk-lr",type=float,default=0.00002)
    fit.add_argument("--head-lr",type=float,default=0.0005)
    inf = subs.add_parser("predict")
    for key in ("checkpoint","inputs","out"):
        inf.add_argument("--"+key,type=Path,required=True)
    inf.add_argument("--batch-size",type=int,default=4)
    inf.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    check = subs.add_parser("check")
    args=p.parse_args()
    if args.action == "check":
        smoke()
    elif args.action == "train":
        if not (1 <= args.batch_size <= 16 and 1 <= args.epochs <= 12 and args.seconds >= 60 and args.check_every >= 1):
            p.error("Invalid training limits")
        train(args)
    else:
        predict(args)


def smoke():
    import torch
    from decoder import Config, Decoder, Tokenizer
    strict_fp32()
    torch.manual_seed(SEED)
    t = Tokenizer([])
    m = architecture()(Decoder(Config(vocab=t.vocab,context=128,width=16,layers=1,heads=2,hidden=32)))
    row = dict(id="x",instruction="query",candidates=["a","b","c"],excluded=[1,1,0])
    data=encode([row],t,128)
    logits,y=batch(m,data,[row],[0],torch.device("cpu"),True)
    logits.retain_grad()
    loss,n=bce(logits,y)
    (loss/n).backward()
    if not (logits.grad[0,0]<0 and logits.grad[0,1]<0 and logits.grad[0,2]>0 and n.item()==3):
        raise RuntimeError("Independent absence gradients have wrong signs")
    z=torch.tensor([[0.5,-1.,3.]],requires_grad=True)
    l,n=bce(z,torch.tensor([[1.,-1.,0.]]))
    l.backward()
    if z.grad[0,1]!=0 or n.item()!=2:
        raise RuntimeError("Unknown observation entered the loss")
    empty,n=bce(z,torch.full_like(z,-1.))
    if n.item()!=0 or empty.item()!=0:
        raise RuntimeError("Entire unknown dev batch contributed to loss")
    for name,param in m.named_parameters():
        if param.grad is None or not param.grad.isfinite().all() or not param.grad.abs().max().item():
            raise RuntimeError("Missing or flat gradient: "+name)
    print("FP32 CPU check: independent absence logits, masked unknown, live backbone and heads",flush=True)


if __name__=="__main__":
    main()
