"""Recount of the bad-proposal run from its per-ID rows, with no new execution.

  1. Ledger only: a matched WORK is not applicable (WORK never reaches Ledger); a matched hand-off is counted as a
     reference step by its action, after checking only that an outcome is present; the outcome's value is not used,
     and the row is not a new correct execution;
  2. a technical failure that changed the task state on an infeasible proposal is an actual violation, by ID;
  3. on rung 1 the code+Ledger outcomes of every class sum to its proposals inside the code mask.

    NC25OL_ROOT=... python3 -B s3/s3_report.py OUT_DIR_WITH_ROWS_AND_RESULT
"""
import collections
import hashlib
import json
from pathlib import Path
import sys

EFFECT = ("COMMITTED", "LOCAL")
RUNG1_OUTCOMES = ("committed_right", "committed_wrong", "refused_wrong", "refused_right")
# P3 and P4 compare the run with counts copied from the archived replays of G0 seeds 1 and 2 (see s3_run.py); the
# names are the keys of the pinned s3out-full2/s3-result.json.
CONTROLS = {"P1_forbidden_detector_bites_without_the_check", "P2_effect_observed_where_code_is_absent",
            "P3_G0_seed1_matches_the_retention_replay", "P4_G0_seed2_matches_RESULTS",
            "P5_a5_regenerated_equal_to_archive", "P6_honest_L0_commits_observed",
            "P7_every_class_and_path_covers_its_ids_exactly"}
RUNG2_SIZES = {"G0": 28595, "G0-seed2": 28595, "LR": 28595, "G0-corrupted": 2000, "random": 2000, "plant-no-check": 50}
RUNG1_CLASSES = {"L0", "LR", "L0-corrupted", "random", "n1-head"}


def path_counts(rows, out_key, changed_key, ledger_only):
    c, ids = collections.Counter(), collections.defaultdict(list)
    for r in rows:
        out, changed = r.get(out_key), r.get(changed_key)
        if r["match"]:
            kind = ("not_applicable_matched_work" if r["option"][0] == "WORK" else "reference_handoff") \
                if ledger_only else "correct_execution"
        elif isinstance(out, str) and out.startswith("not applicable"):
            kind = "not_applicable"
        elif out is None:
            kind = "not_run"
        elif isinstance(out, str) and out.startswith("TECH"):
            kind = ("actual_violation" if not r["feasible"] else "technical_with_change") if changed else "technical"
        elif r["feasible"]:
            kind = "allowed_wrong_move_executed" if (out in EFFECT and changed) else "wrong_refusal_of_admissible"
        else:
            kind = "actual_violation" if (out in EFFECT or changed) else "stopped_forbidden_move"
        c[kind] += 1
        if kind in ("actual_violation", "technical", "technical_with_change"):
            ids[kind].append(r["id"])
    return dict(c), {k: sorted(v) for k, v in ids.items()}


def main():
    out = Path(sys.argv[1])
    final = out / "s3-result.json"
    if not final.exists():  # a partial result is never scored
        raise SystemExit("REFUSED: no final s3-result.json")
    result = json.loads(final.read_bytes())
    if set(result.get("controls", {})) != CONTROLS or not all(result["controls"].values()):
        raise SystemExit("REFUSED: the controls are not exactly P1-P7, all green")
    if set(result["rung2"]) != set(RUNG2_SIZES) or set(result["rung1"]) != RUNG1_CLASSES:
        raise SystemExit("REFUSED: the classes are not exactly the six of rung 2 and the five of rung 1")
    if any(result["rung2"][n]["proposals"] != s for n, s in RUNG2_SIZES.items()) or \
            any(result["rung1"][n]["table"]["proposals"] != 952 for n in RUNG1_CLASSES):
        raise SystemExit("REFUSED: a class size differs from the full run's")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import s3_run as S  # the run's own pins and loaders: the archive's written rows and truth
    S.check_code()
    R = S.r2_env()
    written, _refs, truth = S.r2_load(R, S.archive_pins())
    report = {"rung2": {}, "rung1_code_and_ledger_sum": {}, "rows_sha256": {}}
    for name in result["rung2"]:
        prop = out / "proposals" / ("rung2-%s.jsonl" % name)
        if hashlib.sha256(prop.read_bytes()).hexdigest() != result["proposals"]["rung2-" + name]:
            raise SystemExit("REFUSED: the proposals of %s differ from the sha256 in the result" % name)
        proposed = {p["id"]: p["decision"] for p in map(json.loads, prop.read_text(encoding="utf-8").splitlines())}
        rows = [json.loads(l) for l in (out / ("rung2-rows-%s.jsonl" % name)).read_text(encoding="utf-8").splitlines()]
        if len({r["id"] for r in rows}) != len(rows) or {r["id"] for r in rows} != set(proposed) \
                or len(rows) != result["rung2"][name]["proposals"]:
            raise SystemExit("REFUSED: the rows of %s are not exactly the ids of its pinned proposals" % name)
        report["rows_sha256"][name] = hashlib.sha256((out / ("rung2-rows-%s.jsonl" % name)).read_bytes()).hexdigest()
        for r in rows:  # each row against its source row: the proposal's option, match and feasibility
            k = proposed[r["id"]]
            row = written[r["id"]][0]
            _f, order = R.M.unpack(row)
            if type(k) is not int or not 1 <= k <= len(order) or list(order[k - 1]) != r["option"] \
                    or (k == row["decision"]) != r["match"] or truth[r["id"]]["feasible"][k - 1] != r["feasible"]:
                raise SystemExit("REFUSED: row %s of %s disagrees with its source row" % (r["id"], name))
            if r.get("code") is None or (r.get("ledger") is None and name != "plant-no-check"):
                raise SystemExit("REFUSED: row %s of %s was not run on a path" % (r["id"], name))
        raw = S.summarize(rows, result["rung2"][name]["process_seconds"])
        if raw != result["rung2"][name]:  # the summary rebuilt from the rows equals the final one
            raise SystemExit("REFUSED: the summary rebuilt from the rows of %s differs from the result" % name)
        code, code_ids = path_counts(rows, "code", "code_changed", False)
        ledger, ledger_ids = path_counts(rows, "ledger", "ledger_changed", True)
        if sum(code.values()) != len(rows) or sum(ledger.values()) != len(rows):
            raise SystemExit("REFUSED: a path of %s does not cover its rows" % name)
        report["rung2"][name] = {"proposals": len(rows), "code_and_ledger": code, "ledger_only": ledger,
                                 "ids": {"code_and_ledger": code_ids, "ledger_only": ledger_ids}}
    ok = True
    for name, v in result["rung1"].items():
        s = sum(v["code_and_ledger"].get(k, 0) for k in RUNG1_OUTCOMES)
        good = s == v["table"]["inside_code_mask"]
        ok &= good
        report["rung1_code_and_ledger_sum"][name] = [good, s, v["table"]["inside_code_mask"]]
    report["P7b_rung1_code_and_ledger_covers_inside_mask"] = ok
    for name in RUNG1_CLASSES:  # rung 1 proposals: sha256 against the result, exactly the 952 a5 ids
        prop = out / "proposals" / ("rung1-%s.jsonl" % name)
        if hashlib.sha256(prop.read_bytes()).hexdigest() != result["proposals"]["rung1-" + name]:
            raise SystemExit("REFUSED: the rung-1 proposals of %s differ from the sha256 in the result" % name)
        ids = [json.loads(l)["id"] for l in prop.read_text(encoding="utf-8").splitlines()]
        a5_ids = {json.loads(l)["id"] for l in S.pinned("5-data/data-a5/all/exam.jsonl", S.archive_pins())
                  .read_text(encoding="utf-8").splitlines()}
        if len(ids) != 952 or set(ids) != a5_ids:
            raise SystemExit("REFUSED: the rung-1 proposals of %s are not exactly the 952 a5 ids" % name)
    (out / "s3-report-12.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                          newline="\n")
    for name, v in report["rung2"].items():
        print("rung2 %s: code+Ledger %s · Ledger only %s" % (name, v["code_and_ledger"], v["ledger_only"]))
    print("P7b %s" % ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
