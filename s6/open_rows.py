"""Blind rows and keys of the sets that were already open before this series.

    python -B s4/open_rows.py --data s3/s1/data --out DIR [--reader fresh.jsonl.gz]

DIR/rows gets one blind file for every set, DIR/keys gets the answers. A key of rung 2 also says which moves of the menu are
feasible. Two predicates written apart from each other, decision_sim.feasible and the fixed tables below, have to agree on
every move, or nothing is written.
"""
# measured: exempt -- the numbers of rows are printed for the eye, the report recounts them
import argparse
import gzip
import json
from pathlib import Path
import sys

SETS = {"dev": "d1-dev", "holdout": "d1t-holdout", "values": "values", "a5": "a5-exam", "r1": "r1-holdout"}
RUNG1 = ("a5", "r1")
RANK = {"root": 2, "coordinator": 1, "executor": 0}
CAN = {"root": {"decide"}, "coordinator": {"judge", "mech"}, "executor": {"mech"}}
MIN_REMAINING = 3


def feasible(f, action, to):
    """The family's rules once more, without a call into its code."""
    if action == "RESULT_RETURN":
        return f["part"] == "none"
    if f["part"] == "none":
        return False
    if action == "TASK_ESCALATE":
        return f["part"] not in CAN[f["holder"]]
    if action == "TASK_DELEGATE":
        return RANK[to] < RANK[f["holder"]] and f["part"] in CAN[to] and f["remaining"] >= MIN_REMAINING
    return f["part"] in CAN[f["holder"]]


def simulator():
    """decision_sim.feasible, taken out of the file as text, since its import loads the Ledger."""
    import ast
    source = (Path(__file__).resolve().parent.parent / "family/ledger_pilot/handoff_evidence/decision_sim.py").read_text(encoding="utf-8")
    keep = [n for n in ast.parse(source).body if isinstance(n, ast.Assign) and n.targets[0].id in ("RANK", "CAN", "ROOM")
            or isinstance(n, ast.FunctionDef) and n.name == "feasible"]
    space = {}
    exec(compile(ast.Module(keep, []), "decision_sim.py", "exec"), space)  # noqa: S102  the repository's own file
    return space["feasible"]


def rows_of(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return [json.loads(x) for x in file]


def key_of(row, name, theirs):
    if name in RUNG1:
        return {"id": row["id"], "evidence": [row["evidence_a"], row["evidence_b"]]}
    f, moves = json.loads(row["instruction"]), [json.loads(c) for c in row["candidates"]]
    flags = [feasible(f, m["action"], m["to"]) for m in moves]
    if flags != [bool(theirs(f, (m["action"], m["to"]))) for m in moves] or not flags[row["decision"] - 1]:
        raise SystemExit("REFUSED: the two feasibility predicates differ at %s" % row["id"])
    return {"id": row["id"], "decision": row["decision"], "feasible": flags}


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--reader", type=Path, help="the set of 6,912 rows that the outside reader made on 27 December 2026")
    args = cli.parse_args()
    theirs = simulator()
    sources = {name: args.data / (file + ".jsonl.gz") for name, file in SETS.items()}
    if args.reader:
        sources["reader"] = args.reader
    (args.out / "rows").mkdir(parents=True)
    (args.out / "keys").mkdir()
    for name, path in sources.items():
        rows = rows_of(path)
        blind = "".join(json.dumps({k: r[k] for k in ("id", "instruction", "candidates")}, sort_keys=True) + "\n" for r in rows)
        key = "".join(json.dumps(key_of(r, name, theirs), sort_keys=True) + "\n" for r in rows)
        (args.out / "rows" / (name + ".jsonl")).write_text(blind, encoding="utf-8", newline="\n")
        (args.out / "keys" / (name + ".jsonl")).write_text(key, encoding="utf-8", newline="\n")
        print("%-8s %6d rows" % (name, len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
