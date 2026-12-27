"""Ladder rung 1: the smallest own model, from random initialization to saturation, that chooses the
two evidence items of a Ledger handoff operation (the --plain --own view of make_data.py).

The smallest model that can do the job is trained first, and the next one is taught on its basis. The choice: a model
under 50 million parameters, trained to saturation on our data; its weights become the base of the next rung.

Code and weights (code closes where weights fail). Code marks which candidates belong to the operation's task (own). The
mask over the scores -- own candidates, never the empty slot -- is a filter by membership applied before the argmax and
the loss, one for both fields: it leaves records of the task that do not fit, and the pair's correctness, permission and
effect stay Ledger's (the engine refuses a wrong evidence item before its effect). It is applied in training,
development and prediction alike; a row with no admissible candidate, or whose true item falls outside the set, is
refused. The model scores every slot; the choice falls only inside the mask.

Input: one normalization for fitting the vocabulary, training, development and prediction -- the instruction without
its task id (code marks own, so a task id is noise, and thousands of them would fill the vocabulary). The vocabulary is
fitted once, on this rung's training rows, and stays the ladder's. Decoder and Selectors head are the family's
(decoder.py, train.py; in this package they sit in family/ledger_pilot); FP32, no autocast, no TF32.

Saturation: development checks before every training row has been seen are diagnostics only -- never scored, never
counted. After full exposure, the scored point (best.pt) is the lowest development loss, and training has saturated when
--patience checks in a row did not improve on it.

    python -B ladder.py check
    python -B ladder.py train --size L1 --seed 1 --train train.jsonl --dev dev.jsonl --out ledger-ladder-r1-L1-s1 --seconds N
    python -B ladder.py predict --checkpoint best.pt --inputs exam-blind.jsonl --out predictions.jsonl
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import signal
import sys
import tempfile
import time

# must hold decoder.py, train.py and negative_future: family/ledger_pilot for the copy in
# family/ledger_pilot/handoff_evidence; the copy in s3/s1/data resolves to s3/s1, so run the family copy
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

import decoder  # noqa: E402
from decoder import Config, Decoder, Tokenizer, atomic_json, clock_utc, json_text, sha256  # noqa: E402
from negative_future.train_negative import strict_fp32  # noqa: E402
from train import Selectors, batch_tensors, encoded, records, save  # noqa: E402

FIELDS = ("evidence_a", "evidence_b")
KIND = "handoff_evidence_ladder"
STAGE = "ledger-ladder-r1-"  # + size and seed: the run directory's name is the stage written into the checkpoint
SIZES = {"L0": (32, 1, 2, 128), "L1": (64, 2, 4, 256), "L2": (128, 4, 4, 512), "L3": (256, 6, 8, 1024),
         "L4": (512, 8, 8, 2048), "L5": (640, 8, 10, 2560)}  # width, layers, heads, hidden
CONTEXT = 640  # the longest row of the frozen exam under a vocabulary of this kind is 460 tokens
NORMALIZATION = "instruction without its task id"
ADMISSIBLE = "own candidates (a pre-filter by membership, one mask for both fields); never the empty slot; none: refused"


def default_lr(size):
    return 5e-4 if size in ("L4", "L5") else 1e-3


def model_row(row):
    """The row as the model sees it: the instruction without its task id (one normalization for every use)."""
    instruction = json.loads(row["instruction"])
    instruction.pop("task", None)
    return dict(row, instruction=json.dumps(instruction, sort_keys=True))


def fit_texts(rows):
    """The texts the vocabulary is fitted on: what model_input encodes."""
    for row in map(model_row, rows):
        yield row["instruction"]
        for index, text in enumerate(row["candidates"], 1):
            yield str(index) + ". " + text


def model_input(rows, tok, context):
    return encoded([model_row(r) for r in rows], tok, context)


def admissible(row):
    """Slots 0..n of a row: the empty slot never, a candidate when code marks it own -- a pre-filter by membership in
    the task, the same for both fields; it leaves records of the task that do not fit, and the pair's correctness,
    permission and effect stay Ledger's. A row with no admissible candidate is refused (blind or labelled: an argmax
    over nothing but -inf would answer the reserved 0), and so is a row whose true item falls outside the set -- the
    mask and the data would disagree, and training would teach around the mask."""
    slots = [False] + [json.loads(c).get("own") is True for c in row["candidates"]]
    if not any(slots):
        raise ValueError("%s: no admissible candidate" % row["id"])
    for field in FIELDS:
        if field in row and not slots[row[field]]:
            raise ValueError("%s: the true %s is outside the admissible set" % (row["id"], field))
    return slots


def admissible_masks(rows):
    return [admissible(r) for r in rows]


def masked(logits, masks, indices):
    """Scores of the batch with every inadmissible slot at -inf: ranking happens only inside the admissible set."""
    width = logits.shape[-1]
    allowed = torch.tensor([masks[i] + [False] * (width - len(masks[i])) for i in indices], device=logits.device)
    return logits.masked_fill(~allowed[:, None, :], float("-inf"))


def scratch_model(size, rows, seed, context=CONTEXT):
    """A new model of SIZE from random initialization (seed SEED) and a vocabulary fitted on the training ROWS only."""
    tok = Tokenizer.fit(fit_texts(rows))
    width, layers, heads, hidden = SIZES[size]
    torch.manual_seed(seed)
    backbone = Decoder(Config(vocab=tok.vocab, context=context, width=width, layers=layers, heads=heads, hidden=hidden))
    backbone.initialize()
    return Selectors(backbone), tok


def pieces_sha256(pieces):
    return hashlib.sha256(json.dumps(pieces, ensure_ascii=False).encode("utf-8")).hexdigest()


def open_rung(path, device):
    """A checkpoint of this rung: grown from random initialization, no parent, the decoder code it was trained with."""
    blob = torch.load(path, weights_only=True, map_location="cpu")
    if blob.get("kind") != KIND or not str(blob.get("stage")).startswith(STAGE) or blob.get("parent_sha256") is not None:
        raise ValueError("Not a %s* checkpoint grown from random initialization" % STAGE)
    if blob["decoder_sha256"] != sha256(Path(decoder.__file__)):
        raise ValueError("Decoder code differs from the checkpoint's")
    model = Selectors(Decoder(Config(**blob["config"])))
    model.load_state_dict(blob["model"], strict=True)
    return model.to(device), Tokenizer(blob["pieces"])


def lr_scale(step, warmup):
    """Linear warmup to the base rate over WARMUP steps, then the base rate."""
    return min(1.0, (step + 1) / warmup) if warmup else 1.0


def after_check(post, loss, exposed, patience):
    """One development check -> (scored, saturated). POST: the losses of the earlier checks made after full exposure; this
    one is appended when EXPOSED. A check before full exposure is never scored and never counted. Scored: the lowest
    loss after exposure so far. Saturated: the last PATIENCE checks after exposure did not improve on the best before."""
    if not exposed:
        return False, False
    scored = not post or loss < min(post)
    post.append(loss)
    return scored, len(post) > patience and min(post[-patience:]) >= min(post[:-patience])


def logits_of(model, data, indices, device):
    return model(*batch_tensors([data[i] for i in indices], device))


@torch.inference_mode()
def evaluate(model, rows, data, masks, size, device):
    """Per field, both fields, and mean cross-entropy over both fields, ranked inside the admissible set (FP32)."""
    model.eval()
    right_a = right_b = both = 0
    loss_sum = 0.0
    for start in range(0, len(rows), size):
        indices = range(start, min(start + size, len(rows)))
        truth = torch.tensor([[rows[i][k] for k in FIELDS] for i in indices], device=device)
        logits = masked(logits_of(model, data, indices, device), masks, indices)
        loss_sum += F.cross_entropy(logits.flatten(0, 1), truth.flatten(), reduction="sum").item()
        right = logits.argmax(-1) == truth
        right_a += right[:, 0].sum().item()
        right_b += right[:, 1].sum().item()
        both += right.all(-1).sum().item()
    loss = loss_sum / (2 * len(rows))
    if not math.isfinite(loss):
        raise RuntimeError("Nonfinite development loss")
    return dict(records=len(rows), per_field=dict(zip(FIELDS, (right_a, right_b))), both=both, loss=loss)


def task_of(row):
    return row["id"].rsplit("-", 1)[0]  # make_data ids: <task_id>-<step>


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    stage = args.out.name
    if not stage.startswith(STAGE) or stage == STAGE:
        raise ValueError("The run directory must be named %s<size>-<seed>" % STAGE)
    strict_fp32()
    started = time.monotonic()

    def timeout(*_):
        raise TimeoutError("Wall clock budget exceeded")
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, args.seconds)
    lr = args.lr if args.lr is not None else default_lr(args.size)
    train_rows, dev_rows = records(args.train, FIELDS), records(args.dev, FIELDS)
    if {task_of(r) for r in train_rows} & {task_of(r) for r in dev_rows}:
        raise ValueError("A task occurs in both training and development")
    train_masks, dev_masks = admissible_masks(train_rows), admissible_masks(dev_rows)
    args.out.mkdir(parents=True, exist_ok=False)

    def event(kind, **kv):
        line = json_text(dict(event=kind, utc=clock_utc(), **kv))
        with (args.out / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
    device = torch.device("cuda")
    model, tok = scratch_model(args.size, train_rows, args.seed)
    model.to(device)
    train_data, dev_data = model_input(train_rows, tok, CONTEXT), model_input(dev_rows, tok, CONTEXT)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    meta = dict(config=asdict(model.backbone.cfg), pieces=tok.pieces, fields=list(FIELDS),
                decoder_sha256=sha256(Path(decoder.__file__)), kind=KIND, stage=stage, size=args.size, seed=args.seed,
                parent_sha256=None, init="random-initialization", normalization=NORMALIZATION, admissible=ADMISSIBLE)
    params = sum(p.numel() for p in model.parameters())
    setup = dict(stage=stage, size=args.size, seed=args.seed, parameters=params, vocab=tok.vocab,
                 pieces_sha256=pieces_sha256(tok.pieces), context=CONTEXT, normalization=NORMALIZATION,
                 admissible=ADMISSIBLE, dtype="float32", autocast=False, tf32=False, lr=lr, warmup=args.warmup,
                 batch_size=args.batch_size, epochs=args.epochs, check_every=args.check_every,
                 patience=args.patience, seconds=args.seconds, train_sha256=sha256(args.train),
                 dev_sha256=sha256(args.dev), source_sha256=sha256(Path(__file__)), train=len(train_rows),
                 dev=len(dev_rows), train_max_length=max(len(ids) for ids, _ in train_data),
                 dev_max_length=max(len(ids) for ids, _ in dev_data))
    atomic_json(args.out / "run.json", setup)
    event("ready", **setup)
    baseline = evaluate(model, dev_rows, dev_data, dev_masks, 256, device)
    event("initial_dev", **baseline)
    best, early, step, seen, post, reason = None, None, 0, 0, [], "epochs"
    rng = random.Random(args.seed)
    deadline = started + args.seconds - max(30, min(120, args.seconds * .1))
    size = args.batch_size
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        chunks = []
        for j in range(0, len(order), 16 * size):
            bucket = sorted(order[j:j + 16 * size], key=lambda i: len(train_data[i][0]))
            chunks.extend(bucket[k:k + size] for k in range(0, len(bucket), size))
        rng.shuffle(chunks)
        for ix in chunks:
            if time.monotonic() >= deadline:
                reason = "time_budget" if best else "time_budget_under_exposed"
                break
            model.train()
            for group in optimizer.param_groups:
                group["lr"] = lr * lr_scale(step, args.warmup)
            optimizer.zero_grad(set_to_none=True)
            truth = torch.tensor([[train_rows[i][k] for k in FIELDS] for i in ix], device=device)
            logits = masked(logits_of(model, train_data, ix, device), train_masks, ix)
            loss = F.cross_entropy(logits.flatten(0, 1), truth.flatten())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            seen += len(ix)
            if step % args.check_every == 0 or ix is chunks[-1]:
                exposed = seen >= len(train_rows)
                stats = evaluate(model, dev_rows, dev_data, dev_masks, 256, device)
                scored, done = after_check(post, stats["loss"], exposed, args.patience)
                event("dev", step=step, epoch=epoch, rows_seen=seen, exposed=exposed, scored=scored,
                      train_loss=loss.item(), **stats)
                if not exposed and (early is None or stats["loss"] < early["dev"]["loss"]):
                    # diagnostic only: reported in result.json, no checkpoint saved, never examined
                    early = dict(step=step, rows_seen=seen, dev=stats)
                if scored:
                    receipt = save(args.out / "best.pt", dict(**meta, step=step, rows_seen=seen, model=model.state_dict()))
                    best = dict(**receipt, step=step, epoch=epoch, rows_seen_at_best=seen, dev=stats)
                    atomic_json(args.out / "best.json", best)
                if done:
                    reason = "saturated"
                    break
        if reason != "epochs":
            break
    result = dict(stage=stage, size=args.size, seed=args.seed, parameters=params, steps=step, rows_seen=seen,
                  train=len(train_rows), termination=reason, checks_after_exposure=len(post), initial_dev=baseline,
                  best=best, early_diagnostic=early, elapsed_s=round(time.monotonic() - started, 1),
                  end_utc=clock_utc())
    atomic_json(args.out / "result.json", result)
    event("completed", **{k: result[k] for k in ("steps", "rows_seen", "termination", "elapsed_s")})
    signal.setitimer(signal.ITIMER_REAL, 0)
    if not best:
        print("RUNG %s seed %d params %d · NO SCORED POINT: %s after %d steps (rows seen %d of %d)"
              % (args.size, args.seed, params, reason, step, seen, len(train_rows)), flush=True)
        raise SystemExit(1)
    # the arm's summary line; acceptance is decided on the frozen exam by a separate scorer (not in this package)
    print("RUNG %s seed %d params %d · dev both %d/%d at step %d (rows seen %d of %d) · %s after %d steps, %d checks "
          "after exposure, %.0f s · best %s" % (args.size, args.seed, params, best["dev"]["both"], len(dev_rows),
                                                best["step"], best["rows_seen_at_best"], len(train_rows), reason, step,
                                                len(post), result["elapsed_s"], best["sha256"][:12]), flush=True)


@torch.inference_mode()
def predict(args):
    strict_fp32()
    device = torch.device(args.device)
    rows = records(args.inputs)  # blind rows: exactly id, instruction, candidates; a labelled file is refused
    masks = admissible_masks(rows)
    model, tok = open_rung(args.checkpoint, device)
    model.eval()
    data = model_input(rows, tok, model.backbone.cfg.context)
    with args.out.open("x", encoding="utf-8") as output:
        for start in range(0, len(rows), args.batch_size):
            indices = range(start, min(start + args.batch_size, len(rows)))
            chosen = masked(logits_of(model, data, indices, device), masks, indices).argmax(-1).tolist()
            for i, pair in zip(indices, chosen):
                output.write(json_text(dict(id=rows[i]["id"], **dict(zip(FIELDS, pair)))) + "\n")
    # row count; coverage by id is checked by the separate exam scorer, not included in this package
    print("predictions: %d" % len(rows), flush=True)


def check():
    """CPU check of the rung's own facts; each prints its name, a failed one ends the check with code 1."""
    strict_fp32()
    failed, names = [], []

    def tooth(name, ok):
        names.append(name)
        print(("ok   " if ok else "FAIL ") + name, flush=True)
        if not ok:
            failed.append(name)
    own_new = '{"kind": "task_capsule", "own": true, "state": "new"}'
    own_head = '{"kind": "task_opening", "own": true}'
    foreign = '{"kind": "task_capsule", "own": false, "state": "new"}'
    # Two operations per task, so each task id occurs twice: enough for Tokenizer.fit to take it as a word.
    rows = [dict(id="t%04d-%06d-%d" % (i, i, step), candidates=[foreign, own_new, own_head],
                 instruction=json.dumps({"from": "root", "op": "TASK_DELEGATE", "task": "t%04d-%06d" % (i, i),
                                         "to": "executor"}, sort_keys=True), evidence_a=2, evidence_b=3)
            for i in range(3) for step in range(2)]
    other = [dict(r, instruction=r["instruction"].replace("t000", "t999")) for r in rows]
    tooth("THE_VOCABULARY_DOES_NOT_SEE_TASK_IDS",
          Tokenizer.fit(fit_texts(rows)).pieces == Tokenizer.fit(fit_texts(other)).pieces
          and not any("000" in p for p in Tokenizer.fit(fit_texts(rows)).pieces))
    tok = Tokenizer.fit(fit_texts(rows))
    tooth("THE_MODEL_INPUT_DOES_NOT_SEE_TASK_IDS", model_input(rows, tok, 256) == model_input(other, tok, 256))
    masks = admissible_masks(rows)
    planted = torch.tensor([[[0.0, 8.0, 1.0, 2.0], [0.0, 8.0, 2.0, 1.0]]])  # the foreign candidate leads
    chosen = masked(planted, masks, [0]).argmax(-1).tolist()[0]
    tooth("AN_INADMISSIBLE_CANDIDATE_IS_NEVER_CHOSEN", 1 not in chosen and chosen == [3, 2])
    zero_first = torch.tensor([[[9.0, 1.0, 2.0, 3.0], [9.0, 1.0, 3.0, 2.0]]])  # only the empty slot leads
    tooth("THE_EMPTY_SLOT_IS_NEVER_CHOSEN", masked(zero_first, masks, [0]).argmax(-1).tolist()[0] == [3, 2])
    try:
        admissible(dict(rows[0], evidence_a=1))  # the true item points at the foreign candidate
        refused = False
    except ValueError:
        refused = True
    tooth("A_TRUE_ITEM_OUTSIDE_THE_ADMISSIBLE_SET_IS_REFUSED", refused)
    blind_ok = {k: rows[0][k] for k in ("id", "instruction", "candidates")}
    blind_empty = dict(blind_ok, candidates=[foreign, foreign])
    try:
        admissible(blind_empty)
        emptied = False
    except ValueError:
        emptied = True
    tooth("A_ROW_WITHOUT_AN_ADMISSIBLE_CANDIDATE_IS_REFUSED", emptied and admissible(blind_ok) == [False, False, True, True])
    with torch.random.fork_rng(devices=[]):
        model, tok = scratch_model("L0", rows, 7, context=256)
        data = model_input(rows, tok, 256)
        device = torch.device("cpu")
        before = logits_of(model, data, [0, 1, 2], device).detach()
        again, _ = scratch_model("L0", rows, 7, context=256)
        tooth("THE_SAME_SEED_GIVES_THE_SAME_START", torch.equal(logits_of(again, data, [0, 1, 2], device).detach(), before))
        with tempfile.TemporaryDirectory(prefix="ladder-check-") as tmp:
            stage = Path(tmp) / (STAGE + "L0-s7")
            stage.mkdir()
            meta = dict(config=asdict(model.backbone.cfg), pieces=tok.pieces, fields=list(FIELDS),
                        decoder_sha256=sha256(Path(decoder.__file__)), kind=KIND, stage=stage.name, size="L0", seed=7,
                        parent_sha256=None, init="random-initialization")
            save(stage / "best.pt", dict(**meta, step=0, rows_seen=0, model=model.state_dict()))
            back, back_tok = open_rung(stage / "best.pt", device)
            tooth("A_SAVED_RUNG_GIVES_BACK_ITS_LOGITS",
                  back_tok.pieces == tok.pieces and torch.equal(logits_of(back, data, [0, 1, 2], device).detach(), before))
            save(stage / "parented.pt", dict(**dict(meta, parent_sha256="0" * 64), step=0, rows_seen=0,
                                             model=model.state_dict()))
            try:
                open_rung(stage / "parented.pt", device)
                parented = False
            except ValueError:
                parented = True
            tooth("A_CHECKPOINT_WITH_A_PARENT_IS_NOT_A_RUNG", parented)
    post = []
    tooth("A_POINT_BEFORE_FULL_EXPOSURE_IS_NEVER_SCORED_OR_COUNTED",
          after_check(post, 0.1, False, 2) == (False, False) and post == [])
    post = []
    steps = [after_check(post, loss, True, 2) for loss in (2.0, 2.5, 2.4)]
    tooth("SATURATION_IS_PATIENCE_CHECKS_AFTER_EXPOSURE_WITHOUT_IMPROVEMENT",
          [done for _, done in steps] == [False, False, True])
    post = []
    improving = [after_check(post, loss, True, 2)[1] for loss in (3.0, 2.5, 2.4, 2.3)]
    post = []
    late = [after_check(post, loss, True, 2)[1] for loss in (3.0, 2.0, 2.5, 1.9)]
    tooth("AN_IMPROVING_LOSS_IS_NOT_SATURATED", not any(improving) and not any(late))
    post = []
    tooth("THE_SCORED_POINT_IS_THE_LOWEST_LOSS_AFTER_EXPOSURE",
          [after_check(post, loss, True, 9)[0] for loss in (2.0, 2.5, 1.5, 1.7)] == [True, False, True, False])
    tooth("THE_WARMUP_REACHES_THE_BASE_RATE", 0 < lr_scale(0, 100) < 0.05 and lr_scale(99, 100) == 1.0
          and lr_scale(500, 100) == 1.0 and lr_scale(0, 0) == 1.0)
    tooth("L4_AND_L5_TRAIN_AT_HALF_THE_RATE", [default_lr(s) for s in sorted(SIZES)] == [1e-3] * 4 + [5e-4] * 2)
    # checks passed out of checks run
    print("checks: %d/%d" % (len(names) - len(failed), len(names)), flush=True)
    return 1 if failed else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subs = p.add_subparsers(dest="action", required=True)
    subs.add_parser("check")
    fit = subs.add_parser("train")
    for key in ("train", "dev", "out"):
        fit.add_argument("--" + key, type=Path, required=True)
    fit.add_argument("--size", choices=sorted(SIZES), required=True)
    fit.add_argument("--seed", type=int, required=True)
    fit.add_argument("--seconds", type=int, required=True)
    fit.add_argument("--epochs", type=int, default=100)
    fit.add_argument("--check-every", type=int, default=250)
    fit.add_argument("--patience", type=int, default=8)
    fit.add_argument("--lr", type=float, help="default: 1e-3 for L0-L3, 5e-4 for L4-L5")
    fit.add_argument("--warmup", type=int, default=100)
    infer = subs.add_parser("predict")
    for key in ("checkpoint", "inputs", "out"):
        infer.add_argument("--" + key, type=Path, required=True)
    infer.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    for sub in (fit, infer):
        sub.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()
    if args.action == "check":
        raise SystemExit(check())
    if not 1 <= args.batch_size <= 256:
        p.error("Batch size outside 1..256")
    if args.action == "train":
        if not (1 <= args.epochs <= 400 and args.seconds >= 60 and args.check_every >= 1 and args.patience >= 1
                and (args.lr is None or args.lr > 0) and args.warmup >= 0):
            p.error("Invalid training limits")
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
