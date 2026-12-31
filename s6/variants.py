"""The open rows with one thing changed in how they are written. The keys stay the same, since the family's rules read neither the
goal nor the order of the fields.

    python -B variants.py make OPEN_SETS OUT      two folders with rows and keys, known and reversed
    python -B variants.py check

known      the rows of values with every goal replaced by one goal of the training rows, one set for each of the eleven goals, and
           the set values itself, which holds the first of them and is asked in every order of its menu
reversed   the rows of a5 and r1 with the fields of every candidate written in the reverse order. The order of the instruction's
           own fields never reaches the model of rung 1, because the family's code sorts them. The rows of the holdout and of
           values twice, once with the fields of every move reversed (-moves) and once with those of the facts (-facts)
"""
import json
from pathlib import Path
import shutil
import sys

GOALS = ("audit", "build", "check", "draft", "index", "merge", "parse", "probe", "read", "scan", "sort")


def with_goal(row, goal):
    facts = json.loads(row["instruction"])
    if "goal" not in facts:
        raise ValueError("%s has no goal" % row["id"])
    return dict(row, instruction=json.dumps(dict(facts, goal=goal)))


def reversed_fields(row):
    return dict(row, candidates=[json.dumps(dict(reversed(json.loads(c).items()))) for c in row["candidates"]])


def reversed_facts(row):
    return dict(row, instruction=json.dumps(dict(reversed(json.loads(row["instruction"]).items()))))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8", newline="\n")


def read(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def make(sets, out):
    jobs = [("values", "known", "values-" + g, lambda r, g=g: with_goal(r, g)) for g in GOALS]
    jobs += [("values", "known", "values", lambda r: with_goal(r, GOALS[0]))]
    jobs += [(name, "reversed", name, reversed_fields) for name in ("a5", "r1")]
    jobs += [(name, "reversed", name + end, change) for name in ("holdout", "values")
             for end, change in (("-moves", reversed_fields), ("-facts", reversed_facts))]
    for name, home, target, change in jobs:
        write(out / home / "rows" / (target + ".jsonl"), [change(r) for r in read(sets / "rows" / (name + ".jsonl"))])
        (out / home / "keys").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(sets / "keys" / (name + ".jsonl"), out / home / "keys" / (target + ".jsonl"))
    print("%d sets written" % len(jobs))
    return 0


def check():
    row = {"id": "x", "candidates": ['{"kind": "receipt", "own": true}', '{"own": false}'], "instruction": '{"depth": 0, "goal": "trace", "part": "mech"}'}
    ok = (with_goal(row, "audit") == dict(row, instruction='{"depth": 0, "goal": "audit", "part": "mech"}')
          and reversed_fields(row)["candidates"] == ['{"own": true, "kind": "receipt"}', '{"own": false}'] and reversed_fields(reversed_fields(row)) == row
          and reversed_facts(row) == dict(row, instruction='{"part": "mech", "goal": "trace", "depth": 0}'))
    try:
        with_goal(dict(row, instruction='{"depth": 0}'), "audit")
        ok = False
    except ValueError:
        pass
    print("variants check:", "ok" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(check() if sys.argv[1:] == ["check"] else make(Path(sys.argv[2]), Path(sys.argv[3])))
