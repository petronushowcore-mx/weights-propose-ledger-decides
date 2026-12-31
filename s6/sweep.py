"""The answers of many checkpoints of rung 2 on many sets of rows, one line of digits for each.

    python -B s4/sweep.py run --rows DIR --out FILE CHECKPOINT...
    python -B s4/sweep.py check                              the program's own checks, on the CPU

DIR holds blind rows, only id, instruction and candidates. The sets a5 and r1 belong to rung 1, every other file NAME.jsonl to
rung 2. A line of the output names the checkpoint, its checksum and step, the set with the checksum of its rows, the mode,
and the answers in the order of the rows, one digit for a decision and two for the pair of evidence items.

Modes. "plain" gives the model the row as it is written. The other three run on the sets values and fresh and put plain code
around the same weights.
  word        the goal, which the family's rules never read, is replaced by a goal of the training rows
  vote        the menu is sorted and the model answers every cyclic shift of it; the most frequent move wins, and of equally
              frequent moves the first in the sorted menu
  word-vote   both
The mode "orders" runs on the distinct states of values. The model answers every order of the menu, and the line holds one
group of digits for each state, the chosen moves as numbers in the sorted menu, in the order of itertools.permutations.
"""
# measured: exempt -- the program writes answers and counts nothing; the report counts them against the keys
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "family/ledger_pilot/handoff_evidence"))
RUNG1 = ("a5", "r1")
AROUND = ("values", "fresh")
KNOWN_GOAL = "audit"
GOAL = re.compile(r'"goal": "[a-z]+"')
BATCH = 256


def load(path):
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    if not rows or any(set(r) != {"id", "instruction", "candidates"} for r in rows):
        raise SystemExit("REFUSED: %s is not a file of blind rows" % path.name)
    return rows


def known_goal(row):
    text, n = GOAL.subn('"goal": "%s"' % KNOWN_GOAL, row["instruction"])
    if n != 1:
        raise ValueError("%s: no single goal field" % row["id"])
    return dict(row, instruction=text)


def shifts(menu):
    """The cyclic shifts of the sorted menu, each as numbers in the sorted menu."""
    return [tuple(range(k, len(menu))) + tuple(range(k)) for k in range(len(menu))]


def ordered(row, orders):
    """The row once for every order of its sorted menu."""
    menu = sorted(row["candidates"])
    return [dict(row, candidates=[menu[i] for i in order]) for order in orders]


def winner(votes):
    """The most frequent number; of equally frequent ones the lowest."""
    return min(set(votes), key=lambda v: (-votes.count(v), v))


def around(rows, answer, vote, word):
    """The answers of the code around the model, as positions in the written menu. ANSWER takes rows and gives positions."""
    data = [known_goal(r) for r in rows] if word else rows
    if not vote:
        return answer(data)
    orders = [shifts(r["candidates"]) for r in data]
    flat = iter(answer([x for r, o in zip(data, orders) for x in ordered(r, o)]))
    out = []
    for r, o in zip(data, orders):
        chosen = winner([order[next(flat) - 1] for order in o])
        out.append(r["candidates"].index(sorted(r["candidates"])[chosen]) + 1)
    return out


def every_order(rows, answer):
    """One group of digits per distinct state, the chosen move in every order of the menu."""
    states = {}
    for r in rows:
        states.setdefault((r["instruction"], tuple(sorted(r["candidates"]))), r)
    first = list(states.values())
    orders = [list(itertools.permutations(range(len(r["candidates"])))) for r in first]
    flat = iter(answer([x for r, o in zip(first, orders) for x in ordered(r, o)]))
    return ["".join(str(order[next(flat) - 1] + 1) for order in o) for o in orders]


class Batches:
    """The rows as tensors, made once for each tokenizer and used by every checkpoint that has it."""

    def __init__(self, device):
        self.device, self.kept = device, {}

    def of(self, rows, tok, task, name):
        import ladder as L1
        import ladder2 as L2
        import torch
        key = (name, task, hash(tuple(tok.pieces)))
        if key not in self.kept:
            if task == "evidence":
                masks, data = L1.admissible_masks(rows), L1.model_input(rows, tok, L1.CONTEXT)
            else:
                masks, data = [L2.menu_mask(r) for r in rows], L2.encoded(rows, tok, L1.CONTEXT)
            by_length = sorted(range(len(rows)), key=lambda i: len(data[i][0]))
            made = []
            for k in range(0, len(rows), BATCH):
                ix = by_length[k:k + BATCH]
                tensors = L2.batch_tensors([data[i] for i in ix], self.device)
                width = tensors[2].shape[1] + 1
                allowed = torch.tensor([masks[i] + [False] * (width - len(masks[i])) for i in ix], device=self.device)
                made.append((ix, tensors, allowed))
            self.kept[key] = made
        return self.kept[key]


def answers_of(model, tok, batches, task, name):
    """-> a function from rows to answers, positions for a decision and pairs for the evidence items. NAME is the set and the
    mode; under one name the function has to be given the same rows for every checkpoint, and it is called once."""
    import torch

    def ask(rows):
        out = [None] * len(rows)
        heads = slice(0, 2) if task == "evidence" else slice(2, 3)
        with torch.inference_mode():
            for ix, tensors, allowed in batches.of(rows, tok, task, name):
                scores = model(*tensors)[:, heads].masked_fill(~allowed[:, None, :], float("-inf"))
                for i, picks in zip(ix, scores.argmax(-1).tolist()):
                    out[i] = picks if task == "evidence" else picks[0]
        return out
    return ask


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    import torch
    import ladder2 as L2
    L2.strict_fp32()
    device = torch.device(args.device)
    sets = {p.stem: (load(p), digest(p)) for p in sorted(args.rows.glob("*.jsonl"))}
    batches = Batches(device)
    if not sets:
        raise SystemExit("REFUSED: no rows in %s" % args.rows)
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        for path in args.checkpoints:
            model, tok = L2.open_best(path, device)
            model.eval()
            step = torch.load(path, weights_only=True, map_location="cpu").get("step")
            for name, (rows, sha) in sets.items():
                def asked(mode):
                    return answers_of(model, tok, batches, "evidence" if name in RUNG1 else "decision", name + " " + mode)
                jobs = [("plain", lambda: asked("plain")(rows))]
                if name in AROUND:
                    jobs += [("word", lambda: around(rows, asked("word"), False, True)),
                             ("vote", lambda: around(rows, asked("vote"), True, False)),
                             ("word-vote", lambda: around(rows, asked("word-vote"), True, True))]
                if name == "values" and args.orders:
                    jobs.append(("orders", lambda: every_order(rows, asked("orders"))))
                for mode, job in jobs:
                    got = job()
                    text = " ".join(got) if mode == "orders" else "".join(
                        "".join(map(str, g)) if isinstance(g, list) else str(g) for g in got)
                    out.write(json.dumps({"checkpoint": "/".join(path.parts[-2:]), "sha256": digest(path), "step": step, "set": name,
                                          "rows_sha256": sha, "mode": mode, "answers": text}, sort_keys=True) + "\n")
            out.flush()
            print("%s done" % "/".join(path.parts[-2:]), flush=True)
    print("sweep: %d checkpoints on %d sets, answers sha256 %s" % (len(args.checkpoints), len(sets), digest(args.out)))
    return 0


def check():
    failed = []

    def tooth(name, ok):
        print(("ok   " if ok else "FAIL ") + name, flush=True)
        if not ok:
            failed.append(name)
    row = {"id": "a", "instruction": '{"goal": "wrap", "remaining": 5}', "candidates": ["c", "a", "b"]}
    five = {"id": "b", "instruction": '{"goal": "audit"}', "candidates": ["e", "d", "c", "b", "a"]}

    def always(letter):
        return lambda rows: [r["candidates"].index(letter) + 1 for r in rows]

    def first(rows):
        return [1 for _ in rows]
    votes = [[0, 1, 1], [2, 0, 1], [1, 1, 0, 0, 3]]
    tooth("THE_MOST_FREQUENT_MOVE_WINS_AND_OF_EQUALS_THE_FIRST", [winner(v) for v in votes] == [1, 0, 0])
    tooth("A_VOTE_KEEPS_AN_ANSWER_THAT_DOES_NOT_DEPEND_ON_THE_ORDER",
          around([row, five], always("b"), True, False) == [3, 4] and around([row], always("c"), True, False) == [1])
    tooth("A_MODEL_THAT_ALWAYS_TAKES_THE_FIRST_PLACE_GETS_THE_FIRST_OF_THE_SORTED_MENU",
          around([row, five], first, True, False) == [2, 5])
    seen = []

    def spy(rows):
        seen.extend(rows)
        return [1 for _ in rows]
    around([row, five], spy, True, True)
    tooth("EVERY_SHIFT_IS_ASKED_ONCE_WITH_THE_KNOWN_GOAL", len(seen) == 8
          and all('"goal": "audit"' in r["instruction"] for r in seen)
          and [r["candidates"] for r in seen[:3]] == [["a", "b", "c"], ["b", "c", "a"], ["c", "a", "b"]])
    seen.clear()
    around([row], spy, False, False)
    tooth("THE_PLAIN_ROW_REACHES_THE_MODEL_AS_WRITTEN", seen == [row])
    twice = every_order([row, dict(row, id="c", candidates=["a", "b", "c"]), five], always("a"))
    place = every_order([row], first)
    tooth("EVERY_ORDER_OF_A_DISTINCT_STATE_IS_ASKED_ONCE", twice == ["1" * 6, "1" * 120] and place == ["112233"])
    try:
        known_goal({"id": "x", "instruction": '{"remaining": 5}'})
        refused = False
    except ValueError:
        refused = True
    tooth("A_ROW_WITHOUT_A_GOAL_IS_REFUSED", refused)
    print("sweep check: 7 checks, failed %d" % len(failed))
    return 1 if failed else 0


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--rows", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--orders", action="store_true")
    r.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    r.add_argument("checkpoints", type=Path, nargs="+")
    sub.add_parser("check")
    args = cli.parse_args()
    return check() if args.cmd == "check" else run(args)


if __name__ == "__main__":
    sys.exit(main())
