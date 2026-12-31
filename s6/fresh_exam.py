"""A new exam for rung 2, a function of this program, the pinned engine and the hash of one Bitcoin block.

  make    --out DIR --block HEIGHT HASH [--tasks 1600] [--processes 8]   write the exam, print the checksum of its manifest
  again   --exam DIR [--processes 8]                 generate it once more from the block's hash and compare every byte
  verify  --exam DIR --train FILE --texts FILE...    read the finished exam once more, against the training rows themselves
  score   --exam DIR --answers FILE [--out FILE]     count the answers of the models, cell by cell
  check                                              the program's own checks, without the engine

Every task runs through the real Family.handoff with the Ledger and Coura pinned in infra/handoff/pins.json, as the training
rows did (make_decisions.py), and the table of decision_sim.py gives the decision. Three things differ from training.
  word     the goal is one of 24 words drawn by the seed from POOL for about two tasks in three; none of the pool's words occurs
           in a training text of either rung, and the family's rules never read the goal
  number   the steps left are a number that no training row has. Those are 9 and 13, kept out of training, and 16 to 19,
           which appear when the task is opened with fewer than 24 steps
  role     the steps left are a number that training has only for the coordinator and the executor, 4 to 15, and the root
           holds the task
A row belongs to one of six cells, known or new word times plain, number or role. A row whose number no training row has stands
under number, also when the root holds the task, and 16 to 19 steps are always the root's. Rows of the cell known-plain mostly
repeat states of the training rows; they are the control on which a trained model is expected to be right.

The seed is the hash of a block whose height is named together with the checksums of the trained weights, before that block is
mined. So the exam cannot exist while the weights are trained, nobody has to be trusted with a secret, and anyone can make the
same exam again.

    NC25OL_ROOT=... COURA_ROOT=... python -B s4/fresh_exam.py make --out DIR --block HEIGHT HASH
"""
# measured: exempt -- the counts printed here are recounted by the report from the opened files
import argparse
import collections
import gzip
import hashlib
import json
import multiprocessing
from pathlib import Path
import random
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "family/ledger_pilot/handoff_evidence"
TASKS_PER_FAMILY, FIRST_TASK = 8, 600000
WORDS = 24
NEW_WORD_SHARE, LOW_OPENING_SHARE = 2 / 3, 1 / 2
LOW_OPENING, OPENING = (8, 23), (24, 64)
NEVER_IN_TRAINING = (9, 13, 16, 17, 18, 19)
ROOT_TRAINING_LOWEST = 20
CELLS = ("known-plain", "known-number", "known-role", "new-plain", "new-number", "new-role")
POOL = """adapt admit align allot amend anchor arrange assign attach balance batch bind bisect blend boost borrow branch bridge
bundle calibrate cancel carve catalog chart clean climb clone coat collate combine compare compile compose confirm connect
contrast cool correct couple craft crop dedupe delay depict derive design detect dilute discard divide dock drain drill edit
elect embed emit encode enrich erase estimate evict examine expand explain extend fill filter flatten fold forge freeze fuse
gather gauge glue graft grind group harvest heat hoist inspect install invert isolate iterate knit launch lease lift link
list load loosen measure melt mend mirror mix model mount mute narrow notify observe order outline pack paint partition
patch pivot polish pour predict press print profile prune publish pull pump quote rank rebuild recall reduce refine relay
rename render repair replace report rescue resize review revise rinse sample scale seal search select send shape sharpen
shift shrink sketch slice smooth solve split stack stage stamp steer stitch store stretch summarize swap sweep switch
tally tape tighten tile toggle translate tune twist unify unpack update upload verify wash weave weigh widen wrap zip""".split()
READER_WORDS = "log map trim plan fetch label decode rotate extract convert validate compress".split()


def engine():
    sys.path.insert(0, str(CODE))
    import make_decisions as M
    return M


def seed_of(block_hash):
    """The number that a block's hash writes in base sixteen."""
    if not re.fullmatch("[0-9a-f]{64}", block_hash):
        raise ValueError("a block's hash has 64 small hexadecimal digits")
    return int(block_hash, 16)


def words_of(seed):
    return sorted(random.Random("words/%d" % seed).sample(POOL, WORDS))


def draw_task(rng, words, known, random_parts):
    """The parts, the opening's steps and the goal of one task."""
    parts = random_parts(rng)
    opening = rng.randint(*(LOW_OPENING if rng.random() < LOW_OPENING_SHARE else OPENING))
    goal = rng.choice(words if rng.random() < NEW_WORD_SHARE else known)
    return parts, opening, goal


def cell(f, known):
    kind = "number" if f["remaining"] in NEVER_IN_TRAINING else (
        "role" if f["holder"] == "root" and f["remaining"] < ROOT_TRAINING_LOWEST else "plain")
    return ("known-" if f["goal"] in known else "new-") + kind


def state_key(R, fam, task):
    return R.state_key(fam, task)


def families(job):
    """A run of whole families -> their rows, keys and reference log, in the order of generation."""
    seed, numbers = job
    M = engine()
    D = M.D
    from open_rows import feasible as twin
    import replay_decisions as R
    L, words, known = D.T.L, words_of(seed), M.TRAIN_GOALS
    rows, key, log = [], [], {"families": {}, "rows": []}
    with tempfile.TemporaryDirectory(prefix="fresh-exam-", ignore_cleanup_errors=True) as tmp:
        for number in numbers:
            rng = random.Random("family/%d/%d" % (seed, number))
            fam = D.handoff.Family(L, Path(tmp) / ("family-%d" % number), L.FixedClock(D.T.WHEN))
            live, openings, steps = [], [], []
            for index in range(number * TASKS_PER_FAMILY, (number + 1) * TASKS_PER_FAMILY):
                parts, opening, goal = draw_task(rng, words, known, D.random_parts)
                tid = "f%07d-%s" % (index, hashlib.sha256(b"%d/%d" % (seed, index)).hexdigest()[:6])
                task = D.open_task(fam, tid, parts, opening, goal)
                task.update(step=0)
                live.append(task)
                openings.append((tid, list(parts), opening, goal))
            while live:
                task = rng.choice(live)
                before = state_key(R, fam, task)
                f, options, decision, outcome, _head = D.step(fam, task, lambda rem: rng.randint(2, min(16, rem - 1)))
                if outcome.get("outcome") not in ("LOCAL", "COMMITTED"):
                    raise RuntimeError("the engine refused the table's decision: %s %s" % (task["tid"], outcome))
                row_id = "%s-%d" % (task["tid"], task["step"])
                row = M.row_of(row_id, f, options, decision, row_id)
                order = M.unpack(row)[1]
                flags = [bool(D.feasible(f, o)) for o in order]
                if flags != [bool(twin(f, *o)) for o in order]:
                    raise RuntimeError("the two predicates of feasibility differ at %s" % row_id)
                rows.append({k: row[k] for k in ("id", "instruction", "candidates")})
                key.append({"id": row_id, "decision": row["decision"], "feasible": flags,
                            "cell": cell(f, known), "stratum": D.stratum(f), "outcome": outcome["outcome"]})
                log["rows"].append({"id": row_id, "family": number, "tid": task["tid"], "position": len(steps),
                                    "stratum": D.stratum(f), "state": before})
                steps.append((task["tid"], list(decision), task["capsule_horizon"], outcome["outcome"]))
                task["step"] += 1
                if fam.tasks[task["tid"]]["closed"]:
                    live.remove(task)
                elif task["step"] >= 64:
                    raise RuntimeError("not closed in 64 steps: %s" % task["tid"])
            log["families"][str(number)] = {"openings": openings, "steps": steps}
    return rows, key, log


def generate(seed, tasks, processes):
    first = FIRST_TASK // TASKS_PER_FAMILY
    numbers = list(range(first, first + tasks // TASKS_PER_FAMILY))
    size = -(-len(numbers) // processes)
    jobs = [(seed, numbers[k:k + size]) for k in range(0, len(numbers), size)]
    with multiprocessing.Pool(len(jobs)) as pool:
        parts = pool.map(families, jobs, chunksize=1)
    rows, key, log = [], [], {"families": {}, "rows": []}
    for r, k, g in parts:
        rows += r
        key += k
        log["families"].update(g["families"])
        log["rows"] += g["rows"]
    lines = lambda data: "".join(json.dumps(r, sort_keys=True) + "\n" for r in data).encode("utf-8")  # noqa: E731
    return {"rows.jsonl": lines(rows), "key.jsonl": lines(key),
            "reference.json": (json.dumps(log, sort_keys=True) + "\n").encode("utf-8")}


def digest(body):
    return hashlib.sha256(body).hexdigest()


def manifest_of(files, block, tasks):
    """The block, the sizes and the checksums."""
    key = [json.loads(x) for x in files["key.jsonl"].decode("utf-8").splitlines()]
    cells = collections.Counter(k["cell"] for k in key)
    rows = [json.loads(x) for x in files["rows.jsonl"].decode("utf-8").splitlines()]
    states = {(r["instruction"], tuple(sorted(r["candidates"]))) for r in rows}
    return {"tasks": tasks, "rows": len(key), "distinct_states": len(states), "cells": {c: cells[c] for c in CELLS}, "words_drawn": WORDS,
            "block": {"height": block[0], "hash": block[1]}, "program_sha256": digest(Path(__file__).read_bytes()),
            "files": {name: {"bytes": len(body), "sha256": digest(body)} for name, body in files.items()}}


def as_bytes(manifest):
    return (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode("utf-8")


def foreign_words(texts):
    """Which words of the pool occur in TEXTS as a whole run of letters."""
    seen = set()
    for text in texts:
        seen.update(re.findall(r"[a-z]+", text.lower()))
    return sorted(set(POOL) & seen)


def make(args):
    if args.tasks % TASKS_PER_FAMILY:
        raise SystemExit("REFUSED: whole families of %d tasks only" % TASKS_PER_FAMILY)
    block = (int(args.block[0]), args.block[1])
    seed = seed_of(block[1])
    args.out.mkdir(parents=True, exist_ok=False)
    files = generate(seed, args.tasks, args.processes)
    for name, body in files.items():
        (args.out / name).write_bytes(body)
    body = as_bytes(manifest_of(files, block, args.tasks))
    (args.out / "manifest.json").write_bytes(body)
    print(body.decode("utf-8"), end="")
    print("manifest sha256 %s" % digest(body))
    return 0


def again(args):
    manifest = json.loads((args.exam / "manifest.json").read_bytes())
    block = (manifest["block"]["height"], manifest["block"]["hash"])
    files = generate(seed_of(block[1]), manifest["tasks"], args.processes)
    differ = [name for name, body in files.items() if (args.exam / name).read_bytes() != body]
    if as_bytes(manifest_of(files, block, manifest["tasks"])) != (args.exam / "manifest.json").read_bytes():
        differ.append("manifest.json")
    print("again: %d files, different %s" % (len(files) + 1, differ or "none"))
    return 1 if differ else 0


def count(key, answers):
    """-> {cell or all: [right, other feasible, infeasible]} for one string of answers, one digit per row."""
    if len(answers) != len(key):
        raise ValueError("%d answers for %d rows" % (len(answers), len(key)))
    out = {c: [0, 0, 0] for c in ("all",) + CELLS}
    for k, digit in zip(key, answers):
        choice = int(digit)
        if not 1 <= choice <= len(k["feasible"]):
            raise ValueError("%s: answer %s outside the menu" % (k["id"], digit))
        kind = 0 if choice == k["decision"] else 1 if k["feasible"][choice - 1] else 2
        out["all"][kind] += 1
        out[k["cell"]][kind] += 1
    return out


def opened(folder):
    """The manifest and the key, after the checksums of all files."""
    manifest = json.loads((folder / "manifest.json").read_bytes())
    for name, want in manifest["files"].items():
        if digest((folder / name).read_bytes()) != want["sha256"]:
            raise SystemExit("REFUSED: %s differs from the manifest" % name)
    return manifest, [json.loads(x) for x in (folder / "key.jsonl").read_text(encoding="utf-8").splitlines()]


def wrong_in(row, k, numbers, goals, table):
    """What is wrong with one row and its key, by a second reading. NUMBERS gives the steps left that the training rows have for each
    holder, GOALS their goals, and TABLE the menu, the rule and the two predicates of feasibility."""
    f, order = json.loads(row["instruction"]), [(c["action"], c["to"]) for c in map(json.loads, row["candidates"])]
    menu, rule, *predicates = table
    if sorted(order) != sorted(menu(f)):
        return ["menu"]
    kind = "plain" if f["remaining"] in numbers[f["holder"]] else "role" if any(f["remaining"] in n for n in numbers.values()) else "number"
    return [name for name, ok in (
        ("id", row["id"] == k["id"]), ("decision", order[k["decision"] - 1] == tuple(rule(f, order))),
        ("feasible", all(k["feasible"] == [bool(p(f, *o)) for o in order] for p in predicates)),
        ("cell", k["cell"] == ("known-" if f["goal"] in goals else "new-") + kind)) if not ok]


def texts_of(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as file:
        return file.readlines()


def verify(args):
    """The second reading. It takes the numbers and the goals from the training rows and not from this program's constants."""
    manifest, key = opened(args.exam)
    rows = [json.loads(x) for x in (args.exam / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    D = engine().D
    from open_rows import feasible as twin
    numbers, goals = collections.defaultdict(set), set()
    for f in (json.loads(json.loads(x)["instruction"]) for x in texts_of(args.train)):
        numbers[f["holder"]].add(f["remaining"])
        goals.add(f["goal"])
    table = (D.menu, D.rule, lambda f, *o: D.feasible(f, o), twin)
    bad = [(row["id"], wrong) for row, k in zip(rows, key, strict=True) if (wrong := wrong_in(row, k, numbers, goals, table))]
    found, texts = set(), 0
    for body in map(texts_of, args.texts):
        found, texts = found | set(foreign_words(body)), texts + len(body)
    control = foreign_words(["the %s of a pool" % POOL[7]]) == [POOL[7]]
    ok = not bad and not found and control and len(rows) == manifest["rows"]
    print("verify: %d rows, wrong %d %s · words of the pool in %d texts %s" % (len(rows), len(bad), bad[:2], texts, sorted(found) or "none"))
    return 0 if ok else 1


def score(args):
    manifest, key = opened(args.exam)
    lines = [json.loads(x) for x in args.answers.read_text(encoding="utf-8").splitlines()]
    if any(line["rows_sha256"] != manifest["files"]["rows.jsonl"]["sha256"] for line in lines if line["set"] == "fresh"):
        raise SystemExit("REFUSED: answers on other rows")
    out = [{k: v for k, v in line.items() if k != "answers"} | {"counts": count(key, line["answers"])}
           for line in lines if line["set"] == "fresh"]
    body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in out)
    if args.out:
        args.out.write_text(body, encoding="utf-8", newline="\n")
    print("scored %d lines of answers on %d rows, answers sha256 %s, counts sha256 %s" % (
        len(out), len(key), digest(args.answers.read_bytes())[:16], digest(body.encode("utf-8"))[:16]))
    return 0


def check():
    failed = []

    def tooth(name, ok):
        print(("ok   " if ok else "FAIL ") + name, flush=True)
        if not ok:
            failed.append(name)
    known = ["audit", "build"]
    base = {"goal": "audit", "holder": "coordinator", "remaining": 5}
    made = [cell(dict(base, **d), known) for d in (
        {}, {"remaining": 13}, {"holder": "root"}, {"goal": "wrap"}, {"goal": "wrap", "remaining": 9},
        {"goal": "wrap", "holder": "root", "remaining": 4})]
    tooth("EVERY_KIND_OF_ROW_GOES_TO_ITS_CELL", made == list(CELLS))
    tooth("A_ROOT_IN_ITS_TRAINING_RANGE_IS_PLAIN_AND_SIXTEEN_IS_A_NUMBER",
          cell(dict(base, holder="root", remaining=20), known) == "known-plain"
          and cell(dict(base, holder="root", remaining=16), known) == "known-number")
    key = [{"id": "a", "decision": 2, "feasible": [False, True, True], "cell": "new-plain"},
           {"id": "b", "decision": 1, "feasible": [True, False, False], "cell": "known-role"}]
    got = count(key, "31"), count(key, "22"), count(key, "13")
    tooth("RIGHT_FEASIBLE_AND_INFEASIBLE_ARE_COUNTED_APART",
          got[0]["all"] == [1, 1, 0] and got[1]["all"] == [1, 0, 1] and got[2]["all"] == [0, 0, 2]
          and got[0]["new-plain"] == [0, 1, 0] and got[1]["known-role"] == [0, 0, 1])

    def refused(answers):
        try:
            count(key, answers)
            return False
        except ValueError:
            return True
    tooth("ANSWERS_OF_ANOTHER_LENGTH_OR_OUTSIDE_THE_MENU_ARE_REFUSED", refused("3") and refused("41") and refused("01"))
    a, b = words_of(5), words_of(6)
    tooth("THE_WORDS_FOLLOW_THE_SEED", a == words_of(5) and a != b and len(set(a)) == WORDS and set(a) <= set(POOL))
    tooth("THE_POOL_HAS_NO_REPEATED_WORD_AND_NONE_OF_THE_EARLIER_GOALS", len(set(POOL)) == len(POOL) and not set(POOL) & set(
        READER_WORDS + "audit build check draft index merge parse probe read scan sort trace".split()))
    tooth("A_WORD_OF_A_TRAINING_TEXT_IS_FOUND_WHOLE_ONLY",
          foreign_words(['{"goal": "%s"}' % POOL[3]]) == [POOL[3]] and foreign_words(["x" + POOL[3] + "y"]) == [])
    draws = [draw_task(random.Random(k), ["wrap"], known, lambda rng: ["mech"]) for k in range(3000)]
    low = sum(d[1] <= LOW_OPENING[1] for d in draws) / len(draws)
    new = sum(d[2] == "wrap" for d in draws) / len(draws)
    tooth("THE_DRAWS_KEEP_THEIR_SHARES_AND_BOUNDS", abs(low - LOW_OPENING_SHARE) < 0.04 and abs(new - NEW_WORD_SHARE) < 0.04
          and min(d[1] for d in draws) == LOW_OPENING[0] and max(d[1] for d in draws) == OPENING[1])
    cut = 0
    for text in ("f" * 63, "F" * 64, "0x" + "f" * 62, "f" * 64 + "\n"):
        try:
            seed_of(text)
        except ValueError:
            cut += 1
    tooth("THE_SEED_IS_THE_WHOLE_HASH_AND_NOTHING_ELSE_PASSES", cut == 4 and seed_of("0" * 16 + "a" * 48) == int("a" * 48, 16)
          and seed_of("0" * 62 + "ff") == 255)
    f = {"goal": "sort", "holder": "root", "remaining": 30}
    row = {"id": "a", "instruction": json.dumps(f), "candidates": ['{"action": "X", "to": "p"}', '{"action": "Y", "to": "q"}']}
    good = {"id": "a", "decision": 2, "feasible": [False, True], "cell": "known-plain"}
    numbers = {"root": {30, 40}, "executor": {5}}
    may = lambda _f, action, _to: action == "Y"  # noqa: E731
    table = (lambda _f: [("Y", "q"), ("X", "p")], lambda _f, o: next(x for x in o if x[0] == "Y"), may, may)
    seen = [wrong_in(dict(row, **r), dict(good, **k), numbers, {"sort"}, t) for r, k, t in (
        ({}, {}, table), ({}, {"decision": 1}, table), ({}, {"feasible": [True, False]}, table), ({}, {"cell": "new-plain"}, table),
        ({}, {}, (lambda _f: [("Y", "q")], *table[1:])), ({}, {"id": "b"}, table), ({}, {}, (*table[:3], lambda *_a: True)),
        ({"instruction": json.dumps(dict(f, remaining=5))}, {"cell": "known-role"}, table),
        ({"instruction": json.dumps(dict(f, remaining=9, goal="wrap"))}, {"cell": "new-number"}, table))]
    tooth("THE_SECOND_READING_NAMES_WHAT_IS_WRONG_WITH_A_ROW",
          seen == [[], ["decision"], ["feasible"], ["cell"], ["menu"], ["id"], ["feasible"], [], []])
    print("fresh_exam check: 10 checks, failed %d" % len(failed))
    return 1 if failed else 0


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("make")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--block", nargs=2, metavar=("HEIGHT", "HASH"), required=True)
    s.add_argument("--tasks", type=int, default=1600)
    s.add_argument("--processes", type=int, default=8)
    a = sub.add_parser("again")
    a.add_argument("--exam", type=Path, required=True)
    a.add_argument("--processes", type=int, default=8)
    v = sub.add_parser("verify")
    v.add_argument("--exam", type=Path, required=True)
    v.add_argument("--train", type=Path, required=True, help="the training rows of rung 2")
    v.add_argument("--texts", type=Path, nargs="+", required=True, help="every training and validation file of both rungs")
    c = sub.add_parser("score")
    c.add_argument("--exam", type=Path, required=True)
    c.add_argument("--answers", type=Path, required=True)
    c.add_argument("--out", type=Path)
    sub.add_parser("check")
    args = cli.parse_args()
    return check() if args.cmd == "check" else {"make": make, "again": again, "verify": verify, "score": score}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
