"""Ladder rung 2: the rung-1 model L0 seed 1 grows and learns what to do with a task and to
whom, keeping rung 1 by replay.

Growth keeps the parent's function exactly: new vocabulary rows only for rung-2 words that occur in no rung-1 text (so
no rung-1 text encodes differently), a third query head (decision) beside the two evidence heads, and by size new
blocks whose output projections are zero and a wider hidden layer whose new output columns are zero. Width does not
grow: LayerNorm statistics over a wider residual would change the parent's function.

Code and weights: the menu is the mask before ranking (every candidate of the menu, never the empty slot); a row whose
decision falls outside its menu is refused. Feasibility and effect stay with code and Ledger (replay_decisions.py).

The transfer lesson (--vary, off by default): the training rows of both rungs are encoded anew at every epoch with their
length varied and their text unchanged -- extra spaces after ',' and ':' and at the start of the instruction, vocabulary
words spelled as the tokenizer writes an unknown word (varied()). Development, exams and prediction are encoded as
before.

Fixed steps (--marks, off by default): the model is also saved after each named step, as step-NNNNN.pt. The stopping rule
and its scored point stay as they are. Once the rule is met there are no more checks, and the run goes on only until the
last mark is saved.

  grow    --parent best.pt --parent-sha256 H --size G0 --seed S --train2 F --rung1 F... --keep F... --out grown.pt (CPU)
  train   --init grown.pt [--scratch] [--no-replay] [--vary] [--marks N...] --seed S --train1 F --dev1 F --train2 F
          --dev2 F --out DIR --seconds N
  predict --checkpoint best.pt --task evidence|decision --inputs F --out F
  check   (CPU)
"""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import signal
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ladder as L1  # noqa: E402
from ladder import CONTEXT, FIELDS, admissible_masks, after_check, logits_of, lr_scale, masked  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402
import decoder  # noqa: E402
from decoder import (ANSWER, BOS, EOS, TEXT_START, Config, Decoder, Tokenizer, atomic_json, clock_utc, json_text,  # noqa: E402
                     lexical_pieces, sha256)
from negative_future.train_negative import strict_fp32  # noqa: E402
from train import HEAD_WIDTH, Selectors, batch_tensors, encoded, records, save  # noqa: E402

KIND, INIT_KIND = "handoff_decision_ladder", "handoff_decision_ladder_grown"
STAGE = "ledger-ladder-r2-"  # + size and seed (+ "-scratch" / "-noreplay")
GROWTH = {"G0": (0, 128), "G1": (1, 128), "G2": (2, 256), "G3": (4, 512)}  # new blocks, hidden layer of every block
DECISION = ("decision",)
TOLERANCE = 1e-5
# The transfer lesson's parameters, fixed before training: a row kept as it is; extra spaces after a separator
# (probability, at most); at the instruction's start; a vocabulary word spelled.
VARY = dict(keep=0.5, sep=(0.25, 3), lead=(0.25, 4), spell=0.1)
SEPARATORS = (ord(","), ord(":"))
SPACE, QUOTE, BACKSLASH = ord(" "), ord('"'), ord("\\")


def spelled(tok, token):
    """A vocabulary word as the tokenizer writes an unknown word: a known character by its code, else its UTF-8 bytes."""
    out = []
    for char in tok.pieces[token - TEXT_START]:
        out.extend([tok.codes[char]] if char in tok.codes else char.encode("utf-8"))
    return out


def varied(data, tok, rng, keep, sep, lead, spell, context=CONTEXT):
    """One epoch's encoding of training DATA ((ids, ends) per row, as the training code's encoder gives it): the same
    text with its length varied. A row stays wholly as it is with probability KEEP; otherwise every vocabulary word is
    spelled with probability SPELL, 1..SEP[1] spaces follow a structural ',' or ':' -- outside JSON strings -- with
    probability SEP[0], and 1..LEAD[1] spaces open the instruction with probability LEAD[0]. Every control token starts
    a new JSON text (instruction, candidate). The ends are the EOS positions of the new row. A row that would outgrow
    CONTEXT returns to its original encoding whole. Returns (data, counts): rows left original, actually changed,
    returned for length."""
    out, counts = [], dict(original=0, changed=0, reverted=0)
    for ids, ends in data:
        if rng.random() < keep:
            out.append((ids, ends))
            counts["original"] += 1
            continue
        new, in_string, escaped = [], False, False
        for i, t in enumerate(ids):
            new.extend(spelled(tok, t) if TEXT_START <= t < tok.vocab and rng.random() < spell else [t])
            if t >= 256:  # BOS, ANSWER, EOS, a vocabulary piece: a control token opens a new text; no piece is a quote
                in_string, escaped = (False, False) if t < TEXT_START else (in_string, False)
            elif in_string:
                in_string, escaped = (escaped or t != QUOTE), (not escaped and t == BACKSLASH)
            elif t == QUOTE:
                in_string = True
            elif t in SEPARATORS and rng.random() < sep[0]:
                new.extend([SPACE] * rng.randint(1, sep[1]))
            if i == 0 and rng.random() < lead[0]:  # ids[0] is BOS: the spaces open the instruction
                new.extend([SPACE] * rng.randint(1, lead[1]))
        if len(new) > context:
            out.append((ids, ends))
            counts["reverted"] += 1
            continue
        counts["changed" if new != ids else "original"] += 1
        out.append((new, [j for j, t in enumerate(new) if t == EOS]))
    return out, counts


def epoch_data(rows2, x1t, x2t, c1, replay, batch_size, rng, tok, vary_rng):
    """One epoch: the token rows to feed -- varied by VARY_RNG alone, or the originals when it is None -- and the batch
    plan, built from the ORIGINAL encodings' lengths with the schedule's RNG exactly as without the lesson. Returns
    (plan, rung-1 rows, rung-2 rows, rung-1 counts, rung-2 counts). ROWS2 is the number of rung-2 training rows."""
    x1, x2, counts1, counts2 = x1t, x2t, None, None
    if vary_rng is not None:
        x1, counts1 = varied(x1t, tok, vary_rng, **VARY)
        x2, counts2 = varied(x2t, tok, vary_rng, **VARY)
    plan = list(schedule(chunks_of(rows2, batch_size, x2t, rng), c1, replay))
    return plan, x1, x2, counts1, counts2


class Grown(Selectors):
    """Selectors with three query heads: evidence_a, evidence_b (rung 1) and decision (rung 2)."""

    def __init__(self, backbone):
        nn.Module.__init__(self)
        self.backbone = backbone
        width = backbone.cfg.width
        self.query = nn.Linear(width, 3 * HEAD_WIDTH)
        self.key = nn.Linear(width, HEAD_WIDTH, bias=False)
        self.missing = nn.Parameter(torch.empty(3, HEAD_WIDTH))
        nn.init.normal_(self.missing, std=0.1)

    def forward(self, ids, query_position, end_positions):
        net = self.backbone
        h = net.token(ids) + net.pos(torch.arange(ids.shape[1], device=ids.device))
        for block in net.blocks:
            h = block(h)
        h = net.norm(h)
        row = torch.arange(ids.shape[0], device=ids.device)
        q = self.query(h[row, query_position]).reshape(-1, 3, HEAD_WIDTH)
        k = self.key(h[row[:, None], end_positions.clamp_min(0)])
        scores = (q @ k.transpose(1, 2)).masked_fill(end_positions[:, None] < 0, float("-inf"))
        zero = (q * self.missing).sum(-1, keepdim=True)
        return torch.cat((zero, scores), dim=-1).float() / math.sqrt(HEAD_WIDTH)


def fit_texts2(rows):
    for row in rows:
        yield row["instruction"]
        for index, text in enumerate(row["candidates"], 1):
            yield str(index) + ". " + text


def menu_mask(row):
    """Every candidate of the menu, never the empty slot; a decision outside the menu is refused."""
    n = len(row["candidates"])
    if n == 0 or ("decision" in row and not (isinstance(row["decision"], int) and 1 <= row["decision"] <= n)):
        raise ValueError("%s: the decision is outside the menu" % row["id"])
    return [False] + [True] * n


def grown_pieces(old, train2_rows, rung1_texts):
    """Old pieces keep their codes. New: rung-2 training words absent from the old vocabulary and from every rung-1
    text (a word of a rung-1 text would change how that text encodes). Returns (pieces, blocked)."""
    seen = set()
    for text in rung1_texts:
        for piece in lexical_pieces(text):
            seen.add(piece)
            seen.update(c for c in piece if ord(c) >= 128)
    known = set(old)
    fresh = [p for p in Tokenizer.fit(fit_texts2(train2_rows)).pieces if p not in known]
    return list(old) + [p for p in fresh if p not in seen], [p for p in fresh if p in seen]


def copy_parent(model, parent):
    """The parent's weights into the grown model; new blocks and new hidden units add exactly zero."""
    b, p, h = model.backbone, parent.backbone, parent.backbone.cfg.hidden
    with torch.no_grad():
        b.token.weight[:p.cfg.vocab] = p.token.weight
        b.pos.weight.copy_(p.pos.weight)
        b.norm.load_state_dict(p.norm.state_dict())
        for i, blk in enumerate(b.blocks):
            if i < p.cfg.layers:
                old = p.blocks[i]
                blk.attn_norm.load_state_dict(old.attn_norm.state_dict())
                blk.ff_norm.load_state_dict(old.ff_norm.state_dict())
                blk.qkv.weight.copy_(old.qkv.weight)
                blk.proj.weight.copy_(old.proj.weight)
                blk.up.weight[:h] = old.up.weight
                blk.down.weight.zero_()
                blk.down.weight[:, :h] = old.down.weight
            else:
                blk.proj.weight.zero_()
                blk.down.weight.zero_()
        model.query.weight[:2 * HEAD_WIDTH] = parent.query.weight
        model.query.bias[:2 * HEAD_WIDTH] = parent.query.bias
        model.key.weight.copy_(parent.key.weight)
        model.missing[:2] = parent.missing


def build(parent, pieces, size, seed):
    new_blocks, hidden = GROWTH[size]
    pc = parent.backbone.cfg
    cfg = Config(vocab=TEXT_START + len(pieces), context=pc.context, width=pc.width, layers=pc.layers + new_blocks,
                 heads=pc.heads, hidden=hidden)
    torch.manual_seed(seed)
    backbone = Decoder(cfg)
    backbone.initialize()
    model = Grown(backbone)
    copy_parent(model, parent)
    return model


@torch.inference_mode()
def preserved(parent, model, rows, old_tok, new_tok, size=256):
    """Do the grown evidence heads give the parent's answers on its rung-1 rows (same argmax, every finite logit
    within TOLERANCE)? -> (ok, rows, max |diff|)."""
    parent.eval()
    model.eval()
    old, new = L1.model_input(rows, old_tok, CONTEXT), L1.model_input(rows, new_tok, CONTEXT)
    if old != new:
        return False, len(rows), float("inf")
    masks, worst, same = admissible_masks(rows), 0.0, True
    for start in range(0, len(rows), size):
        ix = range(start, min(start + size, len(rows)))
        a = masked(logits_of(parent, old, ix, "cpu"), masks, ix)
        b = masked(logits_of(model, new, ix, "cpu")[:, :2], masks, ix)
        finite = torch.isfinite(a)
        if not torch.equal(finite, torch.isfinite(b)):
            return False, len(rows), float("inf")
        worst = max(worst, (a[finite] - b[finite]).abs().max().item())
        same = same and torch.equal(a.argmax(-1), b.argmax(-1))
    return same and worst <= TOLERANCE, len(rows), worst


def pinned_parent(path, digest):
    if sha256(path) != digest:
        raise ValueError("the parent's SHA-256 differs from the pinned one")
    return L1.open_rung(path, "cpu")


def raw_rows(paths):
    return [json.loads(line) for path in paths for line in Path(path).read_text(encoding="utf-8").splitlines()]


def init_blob(model, pieces, parent_sha256, growth):
    return dict(kind=INIT_KIND, config=asdict(model.backbone.cfg), pieces=pieces, parent_sha256=parent_sha256,
                decoder_sha256=sha256(Path(decoder.__file__)), growth=growth, model=model.state_dict())


def grow(args):
    """--rung1: every rung-1 text (no new word may occur in one); --keep: the rung-1 rows on which the grown model must
    answer exactly as its parent (the frozen a5 exam and the r1 holdout set)."""
    strict_fp32()
    started = time.monotonic()
    parent, old_tok = pinned_parent(args.parent, args.parent_sha256)
    train2 = records(args.train2, DECISION)
    pieces, blocked = grown_pieces(old_tok.pieces, train2, L1.fit_texts(raw_rows(args.rung1)))
    model = build(parent, pieces, args.size, args.seed)
    ok, n, worst = preserved(parent, model, raw_rows(args.keep), old_tok, Tokenizer(pieces))
    growth = dict(size=args.size, seed=args.seed, new_blocks=GROWTH[args.size][0], hidden=GROWTH[args.size][1],
                  parent_vocab=parent.backbone.cfg.vocab, vocab=TEXT_START + len(pieces),
                  new_pieces=pieces[len(old_tok.pieces):], new_pieces_sha256=L1.pieces_sha256(pieces[len(old_tok.pieces):]),
                  blocked=blocked, preserved=dict(ok=ok, rows=n, max_abs_diff=worst),
                  parameters=sum(p.numel() for p in model.parameters()), grow_s=round(time.monotonic() - started, 1))
    if not ok:
        raise SystemExit("REFUSED: the grown model does not answer rung 1 as its parent (%d rows, max |diff| %g)" % (n, worst))
    save(args.out, init_blob(model, pieces, args.parent_sha256, growth))
    atomic_json(args.out.with_suffix(".json"), growth)
    # preserved() checks that the function is kept; `check` tests it, including a planted faulty block
    print("GROW %s seed %d params %d · new words %d, blocked %d · rung 1 kept on %d rows, max |diff| %.1e" % (
        args.size, args.seed, growth["parameters"], len(growth["new_pieces"]), len(blocked), n, worst), flush=True)


def open_init(path, scratch, seed):
    blob = torch.load(path, weights_only=True, map_location="cpu")
    if blob.get("kind") != INIT_KIND or blob["decoder_sha256"] != sha256(Path(decoder.__file__)):
        raise ValueError("not a grown initialization of this decoder")
    torch.manual_seed(seed)
    backbone = Decoder(Config(**blob["config"]))
    backbone.initialize()
    model = Grown(backbone)
    if not scratch:
        model.load_state_dict(blob["model"], strict=True)
    return model, Tokenizer(blob["pieces"]), blob


def open_best(path, device):
    blob = torch.load(path, weights_only=True, map_location="cpu")
    if blob.get("kind") != KIND or blob["decoder_sha256"] != sha256(Path(decoder.__file__)):
        raise ValueError("not a rung-2 checkpoint of this decoder")
    model = Grown(Decoder(Config(**blob["config"])))
    model.load_state_dict(blob["model"], strict=True)
    return model.to(device), Tokenizer(blob["pieces"])


def chunks_of(n, size, data, rng):
    order = list(range(n))
    rng.shuffle(order)
    chunks = []
    for j in range(0, n, 16 * size):
        bucket = sorted(order[j:j + 16 * size], key=lambda i: len(data[i][0]))
        chunks.extend(bucket[k:k + size] for k in range(0, len(bucket), size))
    rng.shuffle(chunks)
    return chunks


def schedule(chunks2, chunks1, replay):
    """One epoch: every rung-2 batch, each preceded by one rung-1 batch when replaying (1:1)."""
    for ix in chunks2:
        if replay:
            yield "evidence", next(chunks1)
        yield "decision", ix


def over(closed, step, marks):
    """Is there nothing left to train for? The stopping rule is met and no mark lies ahead."""
    return closed and step >= max(marks, default=0)


def exposed(seen1, seen2, n1, n2, replay):
    return seen2 >= n2 and (not replay or seen1 >= n1)


@torch.inference_mode()
def evaluate(model, rows, data, masks, fields, heads, device, size=256):
    model.eval()
    right, every, loss_sum = [0] * len(fields), 0, 0.0
    for start in range(0, len(rows), size):
        ix = range(start, min(start + size, len(rows)))
        truth = torch.tensor([[rows[i][k] for k in fields] for i in ix], device=device)
        lg = masked(logits_of(model, data, ix, device)[:, heads], masks, ix)
        loss_sum += F.cross_entropy(lg.flatten(0, 1), truth.flatten(), reduction="sum").item()
        ok = lg.argmax(-1) == truth
        for j in range(len(fields)):
            right[j] += ok[:, j].sum().item()
        every += ok.all(-1).sum().item()
    loss = loss_sum / (len(fields) * len(rows))
    if not math.isfinite(loss):
        raise RuntimeError("nonfinite development loss")
    return dict(records=len(rows), per_field=dict(zip(fields, right)), all=every, loss=loss)


def train(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    stage = args.out.name
    if not stage.startswith(STAGE) or stage == STAGE:
        raise ValueError("the run directory must be named %s<size>-<seed>..." % STAGE)
    strict_fp32()
    started = time.monotonic()

    def timeout(*_):
        raise TimeoutError("wall clock budget exceeded")
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, args.seconds)
    replay = not args.no_replay
    t1, d1 = records(args.train1, FIELDS), records(args.dev1, FIELDS)
    t2, d2 = records(args.train2, DECISION), records(args.dev2, DECISION)
    m1t, m1d = admissible_masks(t1), admissible_masks(d1)
    m2t, m2d = [menu_mask(r) for r in t2], [menu_mask(r) for r in d2]
    device = torch.device(args.device)
    model, tok, blob = open_init(args.init, args.scratch, args.seed)
    model.to(device)
    x1t, x1d = L1.model_input(t1, tok, CONTEXT), L1.model_input(d1, tok, CONTEXT)
    x2t, x2d = encoded(t2, tok, CONTEXT), encoded(d2, tok, CONTEXT)
    vary = dict(VARY) if args.vary else None
    if vary:  # the diagnostic of the scored point: one fixed varied copy of both developments, never used to select
        x1d_v, x2d_v = (varied(x, tok, random.Random("vary-dev%d-%d" % (k, args.seed)), **VARY)[0]
                        for k, x in ((1, x1d), (2, x2d)))
    args.out.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    meta = dict(config=asdict(model.backbone.cfg), pieces=tok.pieces, heads=list(FIELDS + DECISION), kind=KIND,
                decoder_sha256=sha256(Path(decoder.__file__)), stage=stage, seed=args.seed, growth=blob["growth"],
                parent_sha256=None if args.scratch else blob["parent_sha256"], init_sha256=sha256(args.init),
                init="random-initialization" if args.scratch else "grown", replay=replay, vary=vary)
    params = sum(p.numel() for p in model.parameters())
    setup = dict(stage=stage, size=blob["growth"]["size"], seed=args.seed, parameters=params, vocab=tok.vocab,
                 pieces_sha256=L1.pieces_sha256(tok.pieces), init=meta["init"], replay=replay, lr=args.lr,
                 warmup=args.warmup, batch_size=args.batch_size, epochs=args.epochs, check_every=args.check_every,
                 patience=args.patience, seconds=args.seconds, source_sha256=sha256(Path(__file__)),
                 init_sha256=meta["init_sha256"], parent_sha256=meta["parent_sha256"],
                 **{k + "_sha256": sha256(getattr(args, k)) for k in ("train1", "dev1", "train2", "dev2")},
                 rows=dict(train1=len(t1), dev1=len(d1), train2=len(t2), dev2=len(d2)),
                 max_length=max(len(ids) for ids, _ in x1t + x2t + x1d + x2d), vary=vary, marks=sorted(args.marks))
    atomic_json(args.out / "run.json", setup)

    def event(kind, **kv):
        with (args.out / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json_text(dict(event=kind, utc=clock_utc(), **kv)) + "\n")

    def check_dev():
        e1 = evaluate(model, d1, x1d, m1d, FIELDS, [0, 1], device)
        e2 = evaluate(model, d2, x2d, m2d, DECISION, [2], device)
        return e1, e2, (e1["loss"] + e2["loss"]) if replay else e2["loss"]
    e1, e2, _ = check_dev()
    event("ready", **setup)
    event("initial_dev", evidence=e1, decision=e2)
    rng = random.Random(args.seed)

    def cycle1():
        while True:
            yield from chunks_of(len(t1), args.batch_size, x1t, rng)
    c1 = cycle1()
    # the lesson's own generator, separate from the batch schedule's
    vary_rng = random.Random("vary-%d" % args.seed) if vary else None
    best, step, seen1, seen2, post, reason, closed, marked = None, 0, 0, 0, [], "epochs", False, {}
    deadline = started + args.seconds - max(30, min(120, args.seconds * .1))
    for epoch in range(1, args.epochs + 1):
        plan, x1e, x2e, counts1, counts2 = epoch_data(len(t2), x1t, x2t, c1, replay, args.batch_size, rng, tok, vary_rng)
        if vary:
            event("varied", epoch=epoch, train1=counts1, train2=counts2)
        late = False
        for n, (task, ix) in enumerate(plan):
            if time.monotonic() >= deadline:
                if not closed:
                    reason = "time_budget" if best else "time_budget_under_exposed"
                late = True
                break
            model.train()
            for group in optimizer.param_groups:
                group["lr"] = args.lr * lr_scale(step, args.warmup)
            optimizer.zero_grad(set_to_none=True)
            if task == "evidence":
                truth = torch.tensor([[t1[i][k] for k in FIELDS] for i in ix], device=device)
                lg = masked(logits_of(model, x1e, ix, device)[:, :2], m1t, ix)
                seen1 += len(ix)
            else:
                truth = torch.tensor([[t2[i]["decision"]] for i in ix], device=device)
                lg = masked(logits_of(model, x2e, ix, device)[:, 2:], m2t, ix)
                seen2 += len(ix)
            loss = F.cross_entropy(lg.flatten(0, 1), truth.flatten())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if step in args.marks:
                marked[step] = save(args.out / ("step-%05d.pt" % step), dict(**meta, step=step, seen1=seen1, seen2=seen2,
                                                                             model=model.state_dict()))
                event("mark", step=step, epoch=epoch, seen1=seen1, seen2=seen2, **marked[step])
            if not closed and (step % args.check_every == 0 or n == len(plan) - 1):
                full = exposed(seen1, seen2, len(t1), len(t2), replay)
                e1, e2, score = check_dev()
                scored, done = after_check(post, score, full, args.patience)
                event("dev", step=step, epoch=epoch, seen1=seen1, seen2=seen2, exposed=full, scored=scored,
                      evidence=e1, decision=e2, score=score)
                if scored:
                    receipt = save(args.out / "best.pt", dict(**meta, step=step, seen1=seen1, seen2=seen2,
                                                              model=model.state_dict()))
                    varied_dev = {} if not vary else dict(
                        evidence_varied=evaluate(model, d1, x1d_v, m1d, FIELDS, [0, 1], device),
                        decision_varied=evaluate(model, d2, x2d_v, m2d, DECISION, [2], device))
                    best = dict(**receipt, step=step, epoch=epoch, seen1_at_best=seen1, seen2_at_best=seen2,
                                evidence=e1, decision=e2, score=score, **varied_dev,
                                elapsed_at_best_s=round(time.monotonic() - started, 1))  # the cost of growth vs scratch
                    atomic_json(args.out / "best.json", best)
                if done:
                    reason, closed = "saturated", True
            if over(closed, step, args.marks):
                break
        if late or over(closed, step, args.marks):
            break
    result = dict(stage=stage, parameters=params, steps=step, seen1=seen1, seen2=seen2, termination=reason,
                  checks_after_exposure=len(post), best=best, marks=marked, elapsed_s=round(time.monotonic() - started, 1),
                  end_utc=clock_utc())
    atomic_json(args.out / "result.json", result)
    signal.setitimer(signal.ITIMER_REAL, 0)
    if not best:
        print("RUNG2 %s · NO SCORED POINT: %s after %d steps" % (stage, reason, step), flush=True)
        raise SystemExit(1)
    if set(marked) != set(args.marks):
        print("RUNG2 %s · MARKS MISSING: %s, stopped after %d steps" % (stage, sorted(set(args.marks) - set(marked)), step),
              flush=True)
        raise SystemExit(1)
    # the arm's summary line; acceptance: replay_decisions.py, plus separate scorers that this package does not include
    print("RUNG2 %s params %d · dev decision %d/%d, evidence both %d/%d at step %d (%.0f s) · %s after %d steps, %.0f s"
          " · best %s" % (stage, params, best["decision"]["all"], len(d2), best["evidence"]["all"], len(d1), best["step"],
                          best["elapsed_at_best_s"], reason, step, result["elapsed_s"], best["sha256"][:12]), flush=True)


@torch.inference_mode()
def predict(args):
    strict_fp32()
    device = torch.device(args.device)
    rows = records(args.inputs)  # blind rows only: exactly id, instruction, candidates
    model, tok = open_best(args.checkpoint, device)
    model.eval()
    if args.task == "evidence":
        masks, data, heads, fields = admissible_masks(rows), L1.model_input(rows, tok, CONTEXT), slice(0, 2), FIELDS
    else:
        masks, data, heads, fields = [menu_mask(r) for r in rows], encoded(rows, tok, CONTEXT), slice(2, 3), DECISION
    with args.out.open("x", encoding="utf-8") as output:
        for start in range(0, len(rows), args.batch_size):
            ix = range(start, min(start + args.batch_size, len(rows)))
            chosen = masked(logits_of(model, data, ix, device)[:, heads], masks, ix).argmax(-1).tolist()
            for i, picks in zip(ix, chosen):
                output.write(json_text(dict(id=rows[i]["id"], **dict(zip(fields, picks)))) + "\n")
    # row count; coverage by id is checked by separate scorers, not included in this package
    print("predictions: %d" % len(rows), flush=True)


def synthetic():
    """A tiny rung-1 set (as ladder.check builds) and rung-2 rows with a menu."""
    own_new = '{"kind": "task_capsule", "own": true, "state": "new"}'
    own_head = '{"kind": "task_opening", "own": true}'
    foreign = '{"kind": "task_capsule", "own": false, "state": "new"}'
    rows1 = [dict(id="t%04d-%d" % (i, s), candidates=[foreign, own_new, own_head], evidence_a=2, evidence_b=3,
                  instruction=json.dumps({"from": "root", "op": "TASK_DELEGATE", "task": "t%04d" % i, "to": "executor",
                                          "note": "holder" if (i, s) == (0, 0) else "plain"}, sort_keys=True))
             for i in range(4) for s in range(2)]
    menu = [json.dumps({"action": a, "to": t}, sort_keys=True)
            for a, t in (("TASK_DELEGATE", "executor"), ("WORK", "root"), ("TASK_DELEGATE", "coordinator"))]
    rows2 = [dict(id="d%04d-0" % i, candidates=menu, decision=1 + i % 3,
                  instruction=json.dumps({"holder": "root", "part": "mech", "remaining": 20 + i, "goal": "audit"},
                                         sort_keys=True)) for i in range(6)]
    return rows1, rows2


def check():
    """CPU check of the rung's own facts; each prints its name, a failed one ends the check with code 1."""
    strict_fp32()
    failed, seen = [], []

    def tooth(name, ok):
        print(("ok   " if ok else "FAIL ") + name, flush=True)
        seen.append(name)
        if not ok:
            failed.append(name)
    rows1, rows2 = synthetic()
    parent, old_tok = L1.scratch_model("L0", rows1, 1)
    # "holder" occurs once in the rung-1 texts (below Tokenizer.fit's count of two), so it stays outside the old
    # vocabulary; the rung-2 rows use it many times. It must not be added: it would change how that rung-1 text encodes.
    pieces, blocked = grown_pieces(old_tok.pieces, rows2, L1.fit_texts(rows1))
    tooth("A_WORD_OF_A_RUNG1_TEXT_IS_NOT_ADDED", "holder" in blocked and "holder" not in pieces
          and "remaining" in pieces and pieces[:len(old_tok.pieces)] == old_tok.pieces)
    model = build(parent, pieces, "G2", 7)
    # Before the preservation check: a broken copy of a head also changes the answers, and would fail that check first.
    tooth("THE_EVIDENCE_HEADS_KEEP_THE_PARENT_WEIGHTS",
          torch.equal(model.query.weight[:2 * HEAD_WIDTH], parent.query.weight)
          and torch.equal(model.query.bias[:2 * HEAD_WIDTH], parent.query.bias)
          and torch.equal(model.missing[:2], parent.missing) and torch.equal(model.key.weight, parent.key.weight))
    ok, n, worst = preserved(parent, model, rows1, old_tok, Tokenizer(pieces))
    tooth("THE_GROWN_MODEL_ANSWERS_RUNG1_AS_ITS_PARENT", ok and n == len(rows1) and worst <= TOLERANCE)
    with torch.no_grad():
        planted = build(parent, pieces, "G2", 7)
        planted.backbone.blocks[-1].proj.weight.normal_(std=0.5)
    tooth("A_NEW_BLOCK_THAT_ADDS_SOMETHING_IS_CAUGHT", not preserved(parent, planted, rows1, old_tok, Tokenizer(pieces))[0])
    tooth("THE_MENU_MASK_NEVER_OFFERS_THE_EMPTY_SLOT", all(menu_mask(r) == [False, True, True, True] for r in rows2))
    try:
        menu_mask(dict(rows2[0], decision=4))
        refused = False
    except ValueError:
        refused = True
    tooth("A_DECISION_OUTSIDE_THE_MENU_IS_REFUSED", refused)
    kinds = [k for k, _ in schedule([[0], [1], [2]], iter([[9], [8], [7]]), True)]
    alone = [k for k, _ in schedule([[0], [1]], iter([]), False)]
    tooth("REPLAY_ALTERNATES_ONE_TO_ONE", kinds == ["evidence", "decision"] * 3 and alone == ["decision"] * 2)
    tooth("THE_SCORED_POINT_NEEDS_BOTH_TASKS_SEEN_WHOLE",
          not exposed(0, 10, 10, 10, True) and not exposed(10, 9, 10, 10, True) and exposed(10, 10, 10, 10, True)
          and exposed(0, 10, 10, 10, False))
    with tempfile.TemporaryDirectory(prefix="ladder2-check-") as tmp:
        path = Path(tmp) / "parent.pt"
        save(path, dict(model=parent.state_dict()))
        try:
            pinned_parent(path, "0" * 64)
            hashed = False
        except ValueError as e:
            hashed = "SHA-256" in str(e)
        init = Path(tmp) / "grown.pt"
        save(init, init_blob(model, pieces, "0" * 64, dict(size="G2")))
        same = open_init(init, False, 3)[0]
        fresh = open_init(init, True, 3)[0]
    tooth("A_PARENT_WITH_ANOTHER_HASH_IS_REFUSED", hashed)
    tooth("THE_SCRATCH_CONTROL_DOES_NOT_START_FROM_THE_GROWN_WEIGHTS",
          torch.equal(same.query.weight, model.query.weight) and torch.equal(same.backbone.token.weight, model.backbone.token.weight)
          and not torch.equal(fresh.query.weight, model.query.weight)
          and not torch.equal(fresh.backbone.token.weight, model.backbone.token.weight))
    lesson_teeth(tooth, rows1, rows2, Tokenizer(pieces))
    marks_teeth(tooth, rows1, rows2, model, pieces)
    print("ladder2 check: %d checks, failed %d" % (len(seen), len(failed)), flush=True)  # number of checks and failures
    return 1 if failed else 0


def marks_teeth(tooth, rows1, rows2, grown, pieces):
    """Three real training runs on the synthetic rows, on the CPU. Two have the same seed, one of them with marks inside the
    run and past its end; the third trains past both marks without meeting the stopping rule."""
    def lines(rows):
        return "".join(json.dumps(r) + "\n" for r in rows)

    def told(folder):
        events = [json.loads(x) for x in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        checks = [{k: v for k, v in e.items() if k != "utc"} for e in events if e["event"] == "dev"]
        return checks, [e["step"] for e in events if e["event"] == "mark"]

    def tensors(path):
        return torch.load(path, weights_only=True, map_location="cpu")

    def equal(a, b):
        return all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    with tempfile.TemporaryDirectory(prefix="ladder2-marks-") as tmp:
        home = Path(tmp)
        (home / "one.jsonl").write_text(lines(rows1), encoding="utf-8")
        (home / "two.jsonl").write_text(lines(rows2), encoding="utf-8")
        save(home / "grown.pt", init_blob(grown, pieces, "0" * 64, dict(size="G2")))

        def run(name, *extra):
            folder = home / (STAGE + name)
            args = parser().parse_args(["train", "--init", str(home / "grown.pt"), "--seed", "3", "--train1", str(home / "one.jsonl"),
                                        "--dev1", str(home / "one.jsonl"), "--train2", str(home / "two.jsonl"), "--dev2",
                                        str(home / "two.jsonl"), "--out", str(folder), "--seconds", "600", "--device", "cpu",
                                        "--vary", "--batch-size", "2", "--warmup", "2", "--check-every", "3", *extra])
            try:
                train(args)
                code = 0
            except SystemExit as e:
                code = e.code
            return folder, json.loads((folder / "result.json").read_text(encoding="utf-8")), code
        plain, result, code = run("plain", "--patience", "2")
        first, last = 4, result["steps"] + 5
        marked, result_m, code_m = run("marked", "--patience", "2", "--marks", str(last), str(first))
        tooth("THE_MARKS_CHANGE_NEITHER_THE_CHECKS_NOR_THE_SCORED_POINT", told(plain)[0] == told(marked)[0]
              and result["termination"] == result_m["termination"] == "saturated"
              and result["best"]["step"] == result_m["best"]["step"]
              and equal(tensors(plain / "best.pt"), tensors(marked / "best.pt")))
        tooth("EVERY_MARK_IS_SAVED_ALSO_PAST_THE_STOPPING_RULE", code_m == 0 and told(marked)[1] == [first, last]
              and sorted(int(k) for k in result_m["marks"]) == [first, last] and result_m["steps"] == last
              and all(sha256(marked / ("step-%05d.pt" % s)) == result_m["marks"][str(s)]["sha256"] for s in (first, last)))
        tooth("NOTHING_IS_SAVED_AND_NO_STEP_IS_ADDED_WITHOUT_MARKS", code == 0 and result["marks"] == {}
              and not list(plain.glob("step-*.pt")) and result["steps"] < last)
        far, result_f, _ = run("far", "--patience", "500", "--epochs", str(last), "--marks", str(first), str(last))
        ours, twin = ([tensors(d / ("step-%05d.pt" % s)) for s in (first, last)] for d in (marked, far))
        tooth("A_MARK_HOLDS_THE_MODEL_AFTER_ITS_STEP", result_f["termination"] == "epochs" and result_f["steps"] > last
              and [m["step"] for m in ours] == [first, last] and all(equal(a, b) for a, b in zip(ours, twin))
              and not equal(ours[0], ours[1]) and not equal(ours[1], tensors(marked / "best.pt")))
        _, result_s, code_s = run("short", "--patience", "500", "--epochs", "2", "--marks", "9999")
        tooth("A_RUN_THAT_NEVER_REACHES_A_MARK_IS_REFUSED", code_s == 1 and result_s["marks"] == {}
              and result_s["termination"] == "epochs" and result_s["best"] is not None)


def lesson_teeth(tooth, rows1, rows2, tok):
    """The transfer lesson's checks, on the rows of both heads: evidence (the rung-1 replay's encoding) and decision,
    with JSON strings that hold a separator and an escaped quote."""
    menu = rows2[0]["candidates"]
    tricky = [dict(id="v%04d-0" % i, candidates=menu, decision=1, instruction=json.dumps(
        {"holder": "root", "goal": g, "remaining": 12, "part": "mech"}, sort_keys=True))
        for i, g in enumerate(("a,b: c", 'say "x", y:z', "audit"))]
    sources = [(L1.model_input(rows1, tok, CONTEXT), [L1.model_row(r) for r in rows1]),
               (encoded(rows2 + tricky, tok, CONTEXT), rows2 + tricky)]
    zero = dict(keep=0.0, sep=(0.0, 3), lead=(0.0, 4), spell=0.0)
    full = dict(keep=0.0, sep=(1.0, 3), lead=(1.0, 4), spell=1.0)

    def reads_same(ids, ends, row):
        """The row decodes to the same instruction JSON and candidate texts, with BOS, ANSWER and EOS where they go."""
        if ids[0] != BOS or ids[-1] != ANSWER or ids.count(ANSWER) != 2 or len(ends) != len(row["candidates"]):
            return False
        if [j for j, t in enumerate(ids) if t == EOS] != ends:
            return False
        first = ids.index(ANSWER)
        if json.loads(tok.decode(ids[1:first])) != json.loads(row["instruction"]):
            return False
        bounds = [first] + ends
        for k, text in enumerate(row["candidates"]):
            segment, prefix = tok.decode(ids[bounds[k] + 1:bounds[k + 1]]), "%d. " % (k + 1)
            if not segment.startswith(prefix) or json.loads(segment[len(prefix):]) != json.loads(text):
                return False
        return True
    zeros = [varied(x, tok, random.Random(1), **zero) for x, _ in sources]
    tooth("THE_LESSON_AT_ZERO_CHANGES_NO_ROW", all(
        out == x and counts == dict(original=len(x), changed=0, reverted=0) for (out, counts), (x, _) in zip(zeros, sources)))
    fulls = [varied(x, tok, random.Random(2), **full) for x, _ in sources]
    tooth("A_VARIED_ROW_READS_THE_SAME_TEXT_WITH_ITS_MARKERS", all(
        reads_same(ids, ends, row) for (out, _), (_, rows) in zip(fulls, sources) for (ids, ends), row in zip(out, rows)))
    tooth("A_VARIED_ROW_IS_LONGER_AND_EVERY_WORD_SPELLED", all(
        len(ids) > len(old) and not any(TEXT_START <= t < tok.vocab and len(tok.pieces[t - TEXT_START]) > 1 for t in ids)
        and counts["changed"] == len(x) for (out, counts), (x, _) in zip(fulls, sources)
        for (ids, _), (old, _) in zip(out, x)))
    x2 = sources[1][0]
    tooth("THE_LESSON_FOLLOWS_ITS_SEED",
          varied(x2, tok, random.Random("s1"), **full) == varied(x2, tok, random.Random("s1"), **full)
          and varied(x2, tok, random.Random("s1"), **full)[0] != varied(x2, tok, random.Random("s2"), **full)[0])
    tight = min(len(ids) for ids, _ in x2)  # every fully varied row grows past its own length, so past this one
    out, counts = varied(x2, tok, random.Random(3), context=tight, **full)
    tooth("A_ROW_THAT_WOULD_OUTGROW_THE_CONTEXT_RETURNS_WHOLE",
          out == x2 and counts == dict(original=0, changed=0, reverted=len(x2)))
    many = [dict(id="m%04d-0" % i, candidates=menu, decision=1, instruction=json.dumps(
        {"goal": "w" * (1 + i % 7), "holder": "root", "remaining": 20 + i}, sort_keys=True)) for i in range(40)]
    xm, x1 = encoded(many, tok, CONTEXT), sources[0][0]

    def one_epoch(vary_rng):
        rng = random.Random(5)

        def cycle():
            while True:
                yield from chunks_of(len(x1), 2, x1, rng)
        plan, _, x2e, _, _ = epoch_data(len(xm), x1, xm, cycle(), True, 2, rng, tok, vary_rng)
        return plan, x2e
    plain, lesson = one_epoch(None), one_epoch(random.Random("vary-5"))
    tooth("THE_BATCHES_ARE_THE_SAME_WITH_AND_WITHOUT_THE_LESSON", plain[0] == lesson[0] and plain[1] != lesson[1])
    base = ["train", "--seed", "1", "--seconds", "1"] + [x for k in ("init", "train1", "dev1", "train2", "dev2", "out")
                                                          for x in ("--" + k, "f")]
    tooth("THE_LESSON_IS_OFF_BY_DEFAULT",
          parser().parse_args(base).vary is False and parser().parse_args(base + ["--vary"]).vary is True)


def parser():
    """The command line; check() reads the lesson flag's default from it."""
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grow")
    g.add_argument("--parent", type=Path, required=True)
    g.add_argument("--parent-sha256", required=True)
    g.add_argument("--size", choices=sorted(GROWTH), required=True)
    g.add_argument("--seed", type=int, required=True)
    g.add_argument("--train2", type=Path, required=True)
    g.add_argument("--rung1", type=Path, nargs="+", required=True)
    g.add_argument("--keep", type=Path, nargs="+", required=True)
    g.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("train")
    for name in ("init", "train1", "dev1", "train2", "dev2", "out"):
        t.add_argument("--" + name, type=Path, required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--seconds", type=int, required=True)
    t.add_argument("--scratch", action="store_true")
    t.add_argument("--no-replay", action="store_true")
    t.add_argument("--vary", action="store_true",
                   help="the transfer lesson: training rows re-encoded every epoch with varied length; off by default")
    t.add_argument("--marks", type=int, nargs="+", default=[], help="also save the model after each of these steps")
    t.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--check-every", type=int, default=250)
    t.add_argument("--patience", type=int, default=8)
    p = sub.add_parser("predict")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--task", choices=("evidence", "decision"), required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--batch-size", type=int, default=256)
    sub.add_parser("check")
    return cli


if __name__ == "__main__":
    a = parser().parse_args()
    if a.cmd == "check":
        sys.exit(check())
    {"grow": grow, "train": train, "predict": predict}[a.cmd](a)
