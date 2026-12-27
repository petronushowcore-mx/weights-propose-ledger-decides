"""Train a new dense decoder to select two numbered candidates for a Ledger instruction."""

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import signal
import time

import torch
from torch import nn
from torch.nn import functional as F

from decoder import ANSWER, BOS, EOS, PAD, Config, Decoder, Tokenizer, atomic_json, clock_utc, json_text, precision, sha256

DEFAULT_FIELDS = ("slot_a", "slot_b")
HEAD_WIDTH = 128


def records(path, fields=None):
    rows = []
    seen = set()
    required = {"id", "instruction", "candidates"}
    if fields:
        required.update(fields)
    for i, line in enumerate(path.read_bytes().splitlines(), 1):
        row = json.loads(line)
        if set(row) != required:
            raise ValueError(f"{path.name}:{i}: invalid columns")
        key, command, candidates = row["id"], row["instruction"], row["candidates"]
        if not isinstance(key, str) or not key or key in seen or not isinstance(command, str) or not command.strip():
            raise ValueError(f"{path.name}:{i}: invalid id or instruction")
        if not isinstance(candidates, list) or any(not isinstance(s, str) or not s.strip() for s in candidates):
            raise ValueError(f"{path.name}:{i}: invalid candidates")
        if fields and any(type(row[k]) != int or not 0 <= row[k] <= len(candidates) for k in fields):
            raise ValueError(f"{path.name}:{i}: label outside candidate list")
        rows.append(row)
        seen.add(key)
    if not rows:
        raise ValueError(f"Empty {path.name}")
    return rows


def encoded(rows, tok, context):
    data = []
    for row in rows:
        ids = [BOS, *tok.encode(row["instruction"]), ANSWER]
        ends = []
        for index, text in enumerate(row["candidates"], 1):
            ids.extend(tok.encode(str(index) + ". " + text))
            ids.append(EOS)
            ends.append(len(ids) - 1)
        ids.append(ANSWER)  # The query position sees the whole instruction and all candidates.
        if len(ids) > context:
            raise ValueError(f"Context too short for {row['id']}: {len(ids)} > {context}")
        data.append((ids, ends))
    return data


def batch_tensors(batch, device):
    width = max(len(ids) for ids, _ in batch)
    n = max(len(ends) for _, ends in batch)
    ids = torch.tensor([tokens + [PAD] * (width-len(tokens)) for tokens, _ in batch], device=device)
    query = torch.tensor([len(tokens)-1 for tokens, _ in batch], device=device)
    ends = torch.tensor([positions + [-1] * (n-len(positions)) for _, positions in batch],
                        dtype=torch.long, device=device)
    return ids, query, ends


class Selectors(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        width = backbone.cfg.width
        self.query = nn.Linear(width, 2 * HEAD_WIDTH)
        self.key = nn.Linear(width, HEAD_WIDTH, bias=False)
        self.missing = nn.Parameter(torch.empty(2, HEAD_WIDTH))
        nn.init.normal_(self.missing, std=0.1)

    def forward(self, ids, query_position, end_positions):
        net = self.backbone
        h = net.token(ids) + net.pos(torch.arange(ids.shape[1], device=ids.device))
        for block in net.blocks:
            h = block(h)
        h = net.norm(h)
        row = torch.arange(ids.shape[0], device=ids.device)
        q = self.query(h[row, query_position]).reshape(-1, 2, HEAD_WIDTH)
        k = self.key(h[row[:, None], end_positions.clamp_min(0)])
        scores = q @ k.transpose(1, 2)
        scores = scores.masked_fill(end_positions[:, None] < 0, float("-inf"))
        zero = (q * self.missing).sum(-1, keepdim=True)
        return torch.cat((zero, scores), dim=-1).float() / math.sqrt(HEAD_WIDTH)


def smoke():
    """CPU check for padding and for gradients going through both heads to the shared decoder."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        tok = Tokenizer([])
        cfg = Config(vocab=tok.vocab, context=512, width=32, layers=1, heads=4, hidden=64)
        model = Selectors(Decoder(cfg))
        rows = [dict(id="one", instruction="Say red", candidates=["red"]),
                dict(id="two", instruction="Blue or red", candidates=["Blue", "red"])]
        data = encoded(rows, tok, cfg.context)
        device = torch.device("cpu")
        logits = scores(model, data, [0, 1], device)
        if logits.shape != (2, 2, 3) or not torch.isneginf(logits[0, :, 2]).all():
            raise RuntimeError("Padding exposed a nonexistent candidate")
        if not torch.isfinite(logits[0, :, :2]).all() or not torch.isfinite(logits[1]).all():
            raise RuntimeError("Valid candidate or zero was masked")
        single = scores(model, data, [0], device)
        torch.testing.assert_close(single[0], logits[0, :, :2], atol=1e-5, rtol=1e-4)
        gold = torch.tensor([1, 0, 0, 2])
        F.cross_entropy(logits.flatten(0, 1), gold).backward()
        for weight in (model.missing, model.key.weight, model.query.weight, model.backbone.blocks[0].qkv.weight):
            if weight.grad is None or not weight.grad.isfinite().all() or weight.grad.abs().max().item() == 0:
                raise RuntimeError("Gradient did not reach zero slot, selectors or decoder")


def scores(model, data, indices, device):
    with precision(device):
        return model(*batch_tensors([data[i] for i in indices], device))


@torch.inference_mode()
def evaluate(model, rows, data, size, device, fields):
    model.eval()
    totals = [0, 0, 0]
    loss_sum = 0.0
    for start in range(0, len(rows), size):
        indices = range(start, min(start + size, len(rows)))
        truth = torch.tensor([[rows[i][k] for k in fields] for i in indices], device=device)
        logits = scores(model, data, indices, device)
        loss_sum += F.cross_entropy(logits.flatten(0, 1), truth.flatten(), reduction="sum").item()
        right = logits.argmax(-1) == truth
        counts = torch.cat((right.sum(0), right.all(-1).sum().reshape(1))).tolist()
        totals = [a+b for a,b in zip(totals, counts)]
    loss = loss_sum/(2 * len(rows))
    if not math.isfinite(loss):
        raise RuntimeError("Nonfinite development loss")
    return dict(records=len(rows), per_field=dict(zip(fields, totals[:2])), both=totals[2], loss=loss)


def save(path, payload):
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)
    return dict(file=path.name, bytes=path.stat().st_size, sha256=sha256(path))


def train(args):
    started = time.monotonic()
    def hard_stop(*_):
        raise TimeoutError("Pilot wall clock limit")
    signal.signal(signal.SIGALRM, hard_stop)
    signal.setitimer(signal.ITIMER_REAL, args.seconds)
    smoke()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required for training")
    args.out.mkdir(parents=True, exist_ok=False)
    def event(name, **kv):
        line = json_text(dict(event=name, utc=clock_utc(), **kv))
        with (args.out / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        print(line, flush=True)
    device = torch.device("cuda")
    fields = tuple(args.fields)
    train_rows, dev_rows = records(args.train, fields), records(args.dev, fields)
    train_inputs = {(r["instruction"], tuple(r["candidates"])) for r in train_rows}
    if any((r["instruction"], tuple(r["candidates"])) in train_inputs for r in dev_rows):
        raise ValueError("Exact development input appears in training")
    tok = Tokenizer.fit(text for row in train_rows for text in (row["instruction"], *row["candidates"]))
    cfg = Config(vocab=tok.vocab)
    torch.manual_seed(args.seed)
    with torch.device(device):
        backbone = Decoder(cfg)
        backbone.initialize()
        model = Selectors(backbone)
    training = encoded(train_rows, tok, cfg.context)
    dev = encoded(dev_rows, tok, cfg.context)
    head = [p for n,p in model.named_parameters() if not n.startswith("backbone.")]
    trunk = list(model.backbone.parameters())
    counts = dict(backbone=sum(p.numel() for p in trunk), head=sum(p.numel() for p in head),
                  all_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    if not 790_000_000 < counts["all_trainable"] < 830_000_000 or counts["backbone"]+counts["head"] != counts["all_trainable"]:
        raise RuntimeError("Unexpected trainable parameter count")
    common = dict(config=asdict(cfg), pieces=tok.pieces, fields=list(fields), source="random-initialization",
                  decoder_sha256=sha256(Path(__file__).with_name("decoder.py")))
    initial = save(args.out / "initial.pt", dict(**common, kind="initial", model=model.state_dict(), step=0))
    setup = dict(counts=counts, initial=initial, fields=list(fields), seed=args.seed, vocab=cfg.vocab,
                 initialization="fresh seed, training-only vocabulary; all weights trainable",
                 decoder_sha256=common["decoder_sha256"],
                 train_sha256=sha256(args.train), dev_sha256=sha256(args.dev), train_rows=len(training),
                 dev_rows=len(dev), steps_cap=args.epochs*math.ceil(len(training)/args.batch_size),
                 seconds=args.seconds, batch_size=args.batch_size, head_lr=args.head_lr, backbone_lr=args.backbone_lr,
                 script_sha256=sha256(Path(__file__)))
    atomic_json(args.out / "run.json", setup)
    event("ready", **setup)
    before = evaluate(model, dev_rows, dev, args.batch_size, device, fields)
    event("initial_dev", **before)
    optimizer = torch.optim.AdamW([dict(params=trunk, lr=args.backbone_lr), dict(params=head, lr=args.head_lr)],
                                  weight_decay=0.01, fused=True)
    rng = random.Random(args.seed)
    best = None
    step = 0
    seen = 0
    last_progress = started
    budget = started + args.seconds - max(24, min(90, args.seconds*0.15))
    reason = "epochs"
    for epoch in range(1, args.epochs+1):
        model.train()
        order = list(range(len(training)))
        rng.shuffle(order)
        bins = []
        for i in range(0,len(order),16*args.batch_size):
            bucket = sorted(order[i:i+16*args.batch_size], key=lambda j: len(training[j][0]))
            bins.extend(bucket[j:j+args.batch_size] for j in range(0,len(bucket),args.batch_size))
        rng.shuffle(bins)
        start_step = step
        for indices in bins:
            if time.monotonic() >= budget:
                reason = "time_budget"
                break
            optimizer.zero_grad(set_to_none=True)
            logits = scores(model, training, indices, device)
            truth = torch.tensor([[train_rows[i][k] for k in fields] for i in indices],device=device)
            loss = F.cross_entropy(logits.flatten(0,1), truth.flatten())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            seen += len(indices)
            if step == 1 or time.monotonic() - last_progress >= 20:
                event("progress", step=step, epoch=epoch, examples=seen, loss=loss.item())
                last_progress = time.monotonic()
        if step == start_step:
            break
        stats = evaluate(model, dev_rows, dev, args.batch_size, device, fields)
        event("dev", step=step, epoch=epoch, **stats)
        if best is None or stats["loss"] < best["dev"]["loss"]:
            receipt = save(args.out / "best.pt", dict(**common, kind="trained", model=model.state_dict(), step=step))
            best = dict(**receipt, step=step, epoch=epoch, dev=stats)
            atomic_json(args.out / "best.json", best)
            event("selected", **best)
        if reason == "time_budget":
            break
    if not best:
        raise RuntimeError("No trained checkpoint within budget")
    result = dict(steps=step, examples_seen=seen, initial_dev=before, best=best, termination=reason,
                  elapsed_s=time.monotonic()-started, end_utc=clock_utc())
    atomic_json(args.out / "result.json", result)
    event("completed", **result)
    signal.setitimer(signal.ITIMER_REAL, 0)


@torch.inference_mode()
def predict(args):
    device = torch.device(args.device)
    rows = records(args.inputs)
    blob = torch.load(args.checkpoint, weights_only=True, mmap=True, map_location="cpu")
    if blob["decoder_sha256"] != sha256(Path(__file__).with_name("decoder.py")):
        raise ValueError("Decoder implementation differs from the training snapshot")
    fields = blob["fields"]
    if blob["kind"] not in ("initial", "trained") or blob["source"] != "random-initialization":
        raise ValueError("Unknown selector checkpoint")
    with torch.device("meta"):
        model = Selectors(Decoder(Config(**blob["config"])))
    model.load_state_dict(blob["model"], assign=True)
    model.to(device)
    tok = Tokenizer(blob["pieces"])
    model.eval()
    data = encoded(rows, tok, model.backbone.cfg.context)
    with args.out.open("x", encoding="utf-8") as output:
        for i in range(0, len(rows), args.batch_size):
            indices = range(i, min(i+args.batch_size, len(rows)))
            predictions = scores(model, data, indices, device).argmax(-1).tolist()
            for idx, chosen in zip(indices, predictions):
                output.write(json_text(dict(id=rows[idx]["id"],**dict(zip(fields, chosen)))) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action", required=True)
    subs.add_parser("check", help="Run the tiny CPU check without accessing CUDA or checkpoints")
    fit = subs.add_parser("train")
    for name in ("train", "dev", "out"):
        fit.add_argument("--"+name, type=Path, required=True)
    fit.add_argument("--fields", nargs=2, default=DEFAULT_FIELDS)
    fit.add_argument("--seconds", type=int, required=True)
    fit.add_argument("--epochs", type=int, choices=(1,2,3), default=3)
    fit.add_argument("--head-lr", type=float, default=3e-4)
    fit.add_argument("--backbone-lr", type=float, default=1e-4)
    fit.add_argument("--seed", type=int, default=20261204)
    infer = subs.add_parser("predict")
    for name in ("checkpoint", "inputs", "out"):
        infer.add_argument("--"+name, type=Path, required=True)
    infer.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    for sub in (fit, infer):
        sub.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    if args.action == "check":
        smoke()
        print("CPU mechanics check passed")
        return
    if not 1 <= args.batch_size <= 16:
        p.error("Batch size outside 1..16")
    if args.action == "train":
        if len(set(args.fields)) != 2 or set(args.fields) & {"id", "instruction", "candidates"}:
            p.error("Two distinct output fields required")
        if not 60 <= args.seconds <= 900:
            p.error("Training wall clock must be 60..900s")
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
