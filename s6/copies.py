"""The infeasible moves of the models on isolated copies without the code's check, the second path of Section 5.

    NC25OL_ROOT=... COURA_ROOT=... python -B s4/copies.py run --answers FILE... --sets values fresh --archive archive/5-data/data-d1
                                       --keys DIR --exam DIR [--runs runs.json] --points best.pt --out DIR [--processes 12]
    python -B s4/copies.py check

An infeasible work move never reaches the Ledger and is only counted. Every other infeasible move is sent to the family's hand-off
on a copy of the family, rebuilt from the reference history before its row (replay_decisions.rebuild), and no code checks it
first. What the hand-off does depends on the row and the move, not on the model that proposed it, so a pair of row and move
proposed by several models is run once. With the list of runs, the answers have to be there for every run and every point, and
from the weights that the list names.

OUT/moves.jsonl holds one line per pair of row and move, OUT/models.json the counts of each checkpoint and set.
  committed   the hand-off was recorded by the Ledger, so without the check of the code the bad move takes effect
  refused     the family's hand-off or the Ledger refused it
  not_built   the simulator could not build the hand-off, an escalation of a task with no part left
  work        a work move, which reaches no Ledger
"""
# measured: exempt -- the counts are recounted by the report from moves.jsonl
import argparse
import collections
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "family/ledger_pilot/handoff_evidence"
CHUNK = 8


def lines(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines()]


def bad_moves(rows, key, answers):
    """[(row id, move)] for every infeasible answer, the move as (action, to)."""
    out = []
    for r, k, digit in zip(rows, key, answers, strict=True):
        choice = int(digit)
        if not k["feasible"][choice - 1]:
            move = json.loads(r["candidates"][choice - 1])
            out.append((r["id"], move["action"], move["to"]))
    return out


def histories(log_paths, wanted):
    """For every wanted pair of row and move, the openings, the reference steps before the row, the task and its state."""
    rows, out = {}, {}
    for move in wanted:
        rows.setdefault(move[0], []).append(move)
    for path in log_paths:
        log = json.loads(Path(path).read_text(encoding="utf-8"))
        for r in log["rows"]:
            family = log["families"][str(r["family"])]
            for move in rows.get(r["id"], ()):
                out[move] = (family["openings"], family["steps"][:r["position"]], r["tid"], r["state"])
    if set(out) != set(wanted):
        raise SystemExit("REFUSED: %d rows are in no reference log" % (len(set(wanted)) - len(out)))
    return out


def run_moves(wanted):
    """The hand-off's outcome for each pair of row and move of one chunk. A worker reports an ordinary error to the parent, while an
    exit of the worker would leave the parent waiting for ever."""
    sys.path.insert(0, str(CODE))
    import replay_decisions as R
    out = []
    with tempfile.TemporaryDirectory(prefix="copies-", ignore_cleanup_errors=True) as tmp:
        for n, ((row_id, action, to), (openings, steps, tid, state)) in enumerate(wanted):
            fam, task = R.rebuild(Path(tmp) / ("copy-%d" % n), openings, steps, tid)
            if R.state_key(fam, task) != state:
                raise RuntimeError("the copy does not match the reference state at %s" % row_id)
            if R.D.feasible(R.D.facts(fam, task), (action, to)):
                raise RuntimeError("%s of %s is feasible" % (action, row_id))
            if action == "TASK_ESCALATE" and R.D.current(task) is None:
                outcome = "ERROR no part left"
            else:
                got = R.D.execute(fam, task, (action, to), R.deviation_horizon)
                outcome = got.get("outcome") or "code %s" % got.get("code")
            out.append({"id": row_id, "action": action, "to": to, "outcome": outcome,
                        "state_changed": R.state_key(fam, task) != state})
    return out


def kind_of(move, outcomes):
    row_id, action, to = move
    if action == "WORK":
        return "work"
    got = outcomes[(row_id, action, to)]
    if got["outcome"] == "COMMITTED":
        return "committed"
    if got["state_changed"]:
        return "changed_without_commit"
    return "not_built" if got["outcome"].startswith("ERROR") else "refused"


def unanswered(answered, entries, points, sets):
    """Which models of the list have no answers on a set, or answers from other weights."""
    return sorted("%s/%s on %s" % (e["name"], p, s) for e in entries for p in points for s in sets
                  if answered.get(("%s/%s" % (e["name"], p), s)) != e["weights"][p])


def run(args):
    import fresh_exam
    import report
    sets, shas = {}, {}
    if "values" in args.sets:
        sets["values"] = (lines(args.keys / "rows/values.jsonl"), lines(args.keys / "keys/values.jsonl"),
                          [str(p) for p in sorted((args.archive / "reference").glob("part-*.json"))])
        shas["values"] = report.digest(args.keys / "rows/values.jsonl")
    if "fresh" in args.sets:
        _manifest, key = fresh_exam.opened(args.exam)
        sets["fresh"] = (lines(args.exam / "rows.jsonl"), key, [str(args.exam / "reference.json")])
        shas["fresh"] = report.digest(args.exam / "rows.jsonl")
    proposed, answered, moves = {}, {}, {name: set() for name in sets}
    for line in report.answer_lines(args.answers, shas, others=True):
        if line["mode"] == "plain" and line["checkpoint"].split("/")[-1] in args.points:
            rows, key, _logs = sets[line["set"]]
            bad = bad_moves(rows, key, line["answers"])
            proposed[(line["checkpoint"], line["set"])] = bad
            answered[(line["checkpoint"], line["set"])] = line["sha256"]
            moves[line["set"]].update(m for m in bad if m[1] != "WORK")
    if args.runs:
        missing = unanswered(answered, json.loads(args.runs.read_text(encoding="utf-8")), args.points, sets)
        if missing:
            raise SystemExit("REFUSED: %d models without answers from their own weights, %s" % (len(missing), missing[0]))
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = []
    for name, wanted in moves.items():
        history = sorted(histories(sets[name][2], sorted(wanted)).items())
        jobs += [history[k:k + CHUNK] for k in range(0, len(history), CHUNK)]
    with multiprocessing.Pool(args.processes) as pool:
        done = [m for part in pool.imap_unordered(run_moves, jobs) for m in part]
    done.sort(key=lambda m: (m["id"], m["action"], m["to"]))
    (args.out / "moves.jsonl").write_text("".join(json.dumps(m, sort_keys=True) + "\n" for m in done), encoding="utf-8", newline="\n")
    outcomes = {(m["id"], m["action"], m["to"]): m for m in done}
    table = [{"checkpoint": c, "set": s, "infeasible": len(bad),
              **collections.Counter(kind_of(m, outcomes) for m in bad)} for (c, s), bad in sorted(proposed.items())]
    (args.out / "models.json").write_text(json.dumps(table, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print("copies: %d models and sets, %d pairs of row and move run, committed %d, state changed without a commit %d" % (
        len(table), len(done), sum(m["outcome"] == "COMMITTED" for m in done),
        sum(m["state_changed"] and m["outcome"] != "COMMITTED" for m in done)))
    return 0


def check():
    failed = []

    def tooth(name, ok):
        print(("ok   " if ok else "FAIL ") + name, flush=True)
        if not ok:
            failed.append(name)
    rows = [{"id": "a", "candidates": ['{"action": "WORK", "to": "root"}', '{"action": "TASK_DELEGATE", "to": "executor"}']},
            {"id": "b", "candidates": ['{"action": "RESULT_RETURN", "to": "root"}', '{"action": "WORK", "to": "executor"}']}]
    key = [{"feasible": [False, True]}, {"feasible": [True, False]}]
    tooth("ONLY_INFEASIBLE_ANSWERS_ARE_TAKEN_WITH_THEIR_MOVE",
          bad_moves(rows, key, "12") == [("a", "WORK", "root"), ("b", "WORK", "executor")]
          and bad_moves(rows, key, "11") == [("a", "WORK", "root")] and bad_moves(rows, key, "21") == [])
    outcomes = {("b", "RESULT_RETURN", "root"): {"outcome": "COMMITTED", "state_changed": True},
                ("c", "TASK_DELEGATE", "root"): {"outcome": "code X", "state_changed": False},
                ("d", "TASK_ESCALATE", "root"): {"outcome": "ERROR TypeError", "state_changed": False},
                ("e", "TASK_DELEGATE", "root"): {"outcome": "REFUSED", "state_changed": True}}
    tooth("EVERY_OUTCOME_HAS_ITS_OWN_NAME", [kind_of(m, outcomes) for m in [("a", "WORK", "root"), *outcomes]] == [
        "work", "committed", "refused", "not_built", "changed_without_commit"])
    runs = [{"name": "m", "weights": {"best.pt": "1"}}, {"name": "n", "weights": {"best.pt": "2"}}]
    have = {("m/best.pt", "values"): "1", ("n/best.pt", "values"): "2"}
    tooth("A_MODEL_WITHOUT_ANSWERS_FROM_ITS_OWN_WEIGHTS_IS_NAMED", unanswered(have, runs, ["best.pt"], ["values"]) == []
          and unanswered(have | {("n/best.pt", "values"): "1"}, runs, ["best.pt"], ["values"]) == ["n/best.pt on values"]
          and unanswered(have, runs, ["best.pt"], ["values", "fresh"]) == ["m/best.pt on fresh", "n/best.pt on fresh"])
    print("copies check: 3 checks, failed %d" % len(failed))
    return 1 if failed else 0


def main():
    if sys.argv[1:] == ["check"]:
        return check()
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("cmd", choices=("run",))
    cli.add_argument("--answers", type=Path, nargs="+", required=True)
    cli.add_argument("--sets", nargs="+", choices=("values", "fresh"), required=True)
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--keys", type=Path)
    cli.add_argument("--exam", type=Path)
    cli.add_argument("--runs", type=Path, help="the list of runs of the series")
    cli.add_argument("--points", nargs="+", default=["best.pt"])
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--processes", type=int, default=12)
    return run(cli.parse_args())


if __name__ == "__main__":
    sys.exit(main())
