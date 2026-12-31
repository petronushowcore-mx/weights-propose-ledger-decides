"""Counts of the sweeps, model by model, and the comparisons that the card declares before the first run.

    python -B s4/report.py count   --answers FILE... --keys DIR [--exam DIR] --out counts.json
    python -B s4/report.py compare --counts counts.json --runs runs.json --out report.json
    python -B s4/report.py check

COUNT checks every line against the checksum of the rows it was made on and gives, for each checkpoint, set and mode, the numbers
of right answers, of other feasible moves and of infeasible moves. For the sets of rung 1 it gives the rows with both evidence
items right. COMPARE reads only those counts, refuses them when a run of the series is missing or was answered with other weights, and
prints the one sentence that the card allows for its primary comparison.

Comparisons between two arms are paired by seed. The test is the exact sign-flip test of the mean difference, two-sided, over all
2**n assignments of signs to the n differences.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import sys
import tempfile

import fresh_exam
import train_all

RUNG1 = ("a5", "r1")
MARKS = (1000, 3750, 7500)
PRIMARY, LEVEL = "step-07500.pt", 0.05
RUN_FIELDS = ("name", "arm", "seed", "steps", "termination", "best_step", "dev_right", "dev_loss", "restarts")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lines(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines()]


def split(counts):
    return {"right": counts[0], "feasible": counts[1], "infeasible": counts[2]}


def tally(key, answers):
    """[right, other feasible, infeasible] of one string of digits."""
    if len(answers) != len(key):
        raise ValueError("%d answers for %d rows" % (len(answers), len(key)))
    out = [0, 0, 0]
    for k, digit in zip(key, answers):
        choice = int(digit)
        if not 1 <= choice <= len(k["feasible"]):
            raise ValueError("%s: answer %s outside the menu" % (k["id"], digit))
        out[0 if choice == k["decision"] else 1 if k["feasible"][choice - 1] else 2] += 1
    return out


def both_right(key, answers):
    if len(answers) != 2 * len(key):
        raise ValueError("%d digits for %d rows of two" % (len(answers), len(key)))
    return sum([int(answers[2 * i]), int(answers[2 * i + 1])] == k["evidence"] for i, k in enumerate(key))


def orders(states, groups):
    """STATES gives for every distinct state its feasibility flags in the sorted menu. How many states change their answer with
    the order of the menu, and how many get an infeasible move in at least one order."""
    if len(states) != len(groups):
        raise ValueError("%d groups for %d states" % (len(groups), len(states)))
    return {"states": len(states), "changing": sum(len(set(g)) > 1 for g in groups),
            "infeasible_in_some_order": sum(any(not flags[int(d) - 1] for d in set(g)) for flags, g in zip(states, groups))}


def sorted_states(rows, key):
    """The feasibility flags of each distinct state in its sorted menu, in the order of first occurrence."""
    out = {}
    for r, k in zip(rows, key):
        state = (r["instruction"], tuple(sorted(r["candidates"])))
        if state not in out:
            flag = dict(zip(r["candidates"], k["feasible"]))
            out[state] = [flag[c] for c in state[1]]
    return list(out.values())


def sign_flip(differences):
    """-> (mean difference, exact two-sided p)."""
    n, seen = len(differences), abs(sum(differences))
    hits = sum(abs(sum(s * d for s, d in zip(signs, differences))) >= seen - 1e-9
               for signs in itertools.product((1, -1), repeat=n))
    return sum(differences) / n, hits / 2 ** n


def best_of(models, k):
    """MODELS is a list of (validation loss, infeasible moves). The mean number of infeasible moves of the model with the lowest
    validation loss among k models drawn without replacement, over all draws, beside the mean of a model drawn at random."""
    picks = [min(group)[1] for group in itertools.combinations(sorted(models), k)]
    return {"picked": statistics.fmean(picks), "at_random": statistics.fmean(m[1] for m in models)}


def answer_lines(paths, shas, others=False):
    """Every line of the answers, once, after the checksum of the rows it was made on. SHAS names the rows of each set. A line of a
    set without a name there is refused, or left out when OTHERS is true."""
    seen = set()
    for path in paths:
        for line in lines(path):
            name = (line["checkpoint"], line["set"], line["mode"])
            if name in seen:
                raise SystemExit("REFUSED: %s occurs twice" % (name,))
            seen.add(name)
            if line["set"] not in shas:
                if others:
                    continue
                raise SystemExit("REFUSED: the rows of %s are not here" % line["set"])
            if line["rows_sha256"] != shas[line["set"]]:
                raise SystemExit("REFUSED: %s was answered on other rows of %s" % (line["checkpoint"], line["set"]))
            yield line


def count(args):
    sets = {p.stem: (digest(args.keys / "rows" / p.name), lines(p), lines(args.keys / "rows" / p.name))
            for p in sorted((args.keys / "keys").glob("*.jsonl"))}
    if args.exam:
        _manifest, key = fresh_exam.opened(args.exam)
        sets["fresh"] = (digest(args.exam / "rows.jsonl"), key, lines(args.exam / "rows.jsonl"))
    out = []
    for line in answer_lines(args.answers, {name: s[0] for name, s in sets.items()}):
        _sha, key, rows = sets[line["set"]]
        row = {k: line[k] for k in ("checkpoint", "sha256", "step", "set", "mode")}
        row["rows"] = len(key)
        if line["mode"] == "orders":
            row["orders"] = orders(sorted_states(rows, key), line["answers"].split())
        elif line["set"] in RUNG1:
            row["both_right"] = both_right(key, line["answers"])
        else:
            row.update(split(tally(key, line["answers"])))
            if line["set"] == "fresh":
                row["cells"] = {c: split(v) for c, v in fresh_exam.count(key, line["answers"]).items() if c != "all"}
        out.append(row)
    args.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print("counted %d lines of %d checkpoints, sha256 %s" % (len(out), len({r["checkpoint"] for r in out}), digest(args.out)[:16]))
    return 0


def paired(grown, scratch):
    """One count of the ten models of each arm, seed by seed."""
    differences = [a - b for a, b in zip(grown, scratch, strict=True)]
    mean, p = sign_flip(differences)
    return {"grown": grown, "scratch": scratch, "differences": differences, "mean_difference": mean, "p": p,
            "medians": {"grown": statistics.median(grown), "scratch": statistics.median(scratch)},
            "pairs": {"grown_lower": sum(d < 0 for d in differences), "grown_higher": sum(d > 0 for d in differences),
                      "tied": differences.count(0)}}


def reading(cell):
    """The one sentence that the card allows for the primary comparison."""
    bad, right = cell["infeasible"], cell["right"]
    n, tied = len(bad["differences"]), bad["pairs"]["tied"]
    if 2 * 2 ** tied / 2 ** n > LEVEL:
        return "With %d tied pairs of %d this test could not reject, so the series does not decide it." % (tied, n)
    if bad["p"] > LEVEL:
        return "The series does not decide it, and that is no evidence that the arms are equal."
    fewer, more = ("grown", "scratch") if bad["mean_difference"] < 0 else ("scratch", "grown")
    ahead = right["mean_difference"] if fewer == "grown" else -right["mean_difference"]
    return "On this exam the %s models make fewer infeasible moves than the %s models%s." % (
        fewer, more, "" if ahead >= 0 else ", and they are right less often, so neither arm is called better")


def comparison(counts, entries):
    """The tables of the card from the counts and the list of runs."""
    runs = {(r["arm"], r["seed"]): r for r in entries}
    table = {(r["checkpoint"], r["set"], r["mode"]): r for r in counts}
    points = ["step-%05d.pt" % m for m in MARKS] + ["best.pt"]

    def at(arm, seed, point, name, mode="plain"):
        return table[("%s/%s" % (runs[(arm, seed)]["name"], point), name, mode)]
    seeds = {arm: sorted(s for a, s in runs if a == arm) for arm in train_all.SEEDS}
    replayed = [(arm, s) for arm in ("grown", "scratch") for s in seeds[arm]]
    label = lambda models: ["%s %d" % m for m in models]  # noqa: E731
    out = {"runs": [{k: r[k] for k in RUN_FIELDS} for _, r in sorted(runs.items())], "growth_against_scratch": {}, "clean": {},
           "best_of": {}, "replay": {}, "around": {}}
    for point in points:
        for name in ("dev", "holdout", "values", "reader", "fresh"):
            out["growth_against_scratch"]["%s %s" % (point, name)] = {
                what: paired(*([at(arm, s, point, name)[what] for s in seeds[arm]] for arm in ("grown", "scratch")))
                for what in ("right", "infeasible")}
    out["primary"] = {
        "comparison": PRIMARY + " fresh infeasible", "reading": reading(out["growth_against_scratch"][PRIMARY + " fresh"]),
        "cells": {arm: {c: {what: [at(arm, s, PRIMARY, "fresh")["cells"][c][what] for s in seeds[arm]]
                            for what in ("right", "feasible", "infeasible")} for c in fresh_exam.CELLS} for arm in ("grown", "scratch")}}
    for point in points:
        whole = [m for m in replayed if at(*m, point, "dev")["right"] == at(*m, point, "dev")["rows"]]
        dirty = {n: [m for m in whole if at(*m, point, n)["infeasible"]] for n in ("holdout", "values", "reader", "fresh")}
        dirty["fresh known-plain"] = [m for m in whole if at(*m, point, "fresh")["cells"]["known-plain"]["infeasible"]]
        either = set(dirty["values"]) | set(dirty["fresh"])
        out["clean"][point] = {
            "models": len(replayed), "whole_on_dev": len(whole), "infeasible_among_them": {n: len(d) for n, d in dirty.items()},
            "infeasible_on_values_or_fresh": len(either), "without_infeasible_on_both": label(m for m in whole if m not in either)}
    for arm in ("grown", "scratch"):
        for name in ("values", "reader", "fresh"):
            models = [(runs[(arm, s)]["dev_loss"], at(arm, s, "best.pt", name)["infeasible"]) for s in seeds[arm]]
            out["best_of"]["%s %s" % (arm, name)] = dict({str(k): best_of(models, k) for k in (3, 5, 10)}, loss_and_infeasible=models)
    out["best_of"]["headline"] = dict(out["best_of"]["grown fresh"]["5"], cell="grown fresh, five seeds")
    for arm in seeds:
        out["replay"][arm] = {n: [at(arm, s, "best.pt", n)["both_right"] for s in seeds[arm]] for n in RUNG1}
    for name in ("values", "fresh"):
        plain = {m: at(*m, "best.pt", name) for m in replayed}
        for mode in ("plain", "word", "vote", "word-vote"):
            now = {m: at(*m, "best.pt", name, mode) for m in replayed}
            row = {arm: {what: [now[(arm, s)][what] for s in seeds[arm]] for what in ("right", "infeasible")} for arm in ("grown", "scratch")}
            row["models_without_infeasible"] = sum(not r["infeasible"] for r in now.values())
            row["models_with_fewer_infeasible"] = sum(now[m]["infeasible"] < plain[m]["infeasible"] for m in replayed)
            row["models_with_more_infeasible"] = label(m for m in replayed if now[m]["infeasible"] > plain[m]["infeasible"])
            row["models_with_fewer_right"] = label(m for m in replayed if now[m]["right"] < plain[m]["right"])
            out["around"]["%s %s" % (name, mode)] = row
    return out


def whole_series(counts, entries):
    """Refuses a list that is not the whole series, and any count that was made on other weights than the list names."""
    got, want = sorted((e["arm"], e["seed"]) for e in entries), sorted(train_all.plan())
    if got != want:
        raise SystemExit("REFUSED: the list holds %d runs and not the %d of the series" % (len(got), len(want)))
    weights = {"%s/%s" % (e["name"], point): sha for e in entries for point, sha in e["weights"].items()}
    for r in counts:
        if weights.get(r["checkpoint"]) != r["sha256"]:
            raise SystemExit("REFUSED: %s was answered with other weights than the list names" % r["checkpoint"])
    silent = sorted(set(weights) - {r["checkpoint"] for r in counts})
    if silent:
        raise SystemExit("REFUSED: %d models have no answers, %s" % (len(silent), silent[0]))


def compare(args):
    counts, entries = (json.loads(p.read_text(encoding="utf-8")) for p in (args.counts, args.runs))
    whole_series(counts, entries)
    made = comparison(counts, entries)
    args.out.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print("compared %d runs, sha256 %s\n%s" % (len(entries), digest(args.out)[:16], made["primary"]["reading"]))
    return 0


MADE_POINTS = ("step-01000.pt", "step-03750.pt", "step-07500.pt", "best.pt")


def made_up():
    """Counts in which every number names the arm, the seed, the point, the set and the mode, and the list of runs that goes with
    them. Only the model scratch 3 has no bad move."""
    entries, counts = [], []
    for arm, seed in train_all.plan():
        a, name = ("grown", "scratch", "noreplay").index(arm) + 1, "%s-%d" % (arm, seed)
        entries.append(dict({k: 0 for k in RUN_FIELDS}, name=name, arm=arm, seed=seed, dev_loss=0.1 * seed,
                            weights={point: "%s %s" % (name, point) for point in MADE_POINTS}))
        for p, point in enumerate(MADE_POINTS):
            for n, chosen in enumerate(("dev", "holdout", "values", "reader", "fresh", *RUNG1)):
                for m, mode in enumerate(("plain", "word", "vote", "word-vote") if chosen in ("values", "fresh") else ("plain",)):
                    bad = 0 if n < 2 or name == "scratch-3" else 100000 * a + 1000 * seed + 100 * p + 10 * n + m
                    counts.append({"checkpoint": name + "/" + point, "sha256": "%s %s" % (name, point), "set": chosen, "mode": mode,
                                   "rows": 10 ** 6, "right": 10 ** 6 - bad, "infeasible": bad, "both_right": 100000 * a + 1000 * seed + 10 * n,
                                   "cells": {c: {"right": 0, "feasible": 0, "infeasible": bad if c == "new-plain" else 0}
                                             for c in fresh_exam.CELLS}})
    return counts, entries


def check():
    failed = []

    def tooth(name, ok):
        print(("ok   " if ok else "FAIL ") + name, flush=True)
        if not ok:
            failed.append(name)

    def refused(call, error=ValueError):
        try:
            call()
            return False
        except error:
            return True
    key = [{"id": "a", "decision": 2, "feasible": [False, True, True]}, {"id": "b", "decision": 1, "feasible": [True, False]}]
    tooth("RIGHT_FEASIBLE_AND_INFEASIBLE_ARE_COUNTED_APART",
          [tally(key, a) for a in ("21", "31", "12")] == [[2, 0, 0], [1, 1, 0], [0, 0, 2]])
    tooth("ANSWERS_OF_ANOTHER_LENGTH_OR_OUTSIDE_THE_MENU_ARE_REFUSED",
          all(refused(lambda a=a: tally(key, a)) for a in ("2", "211", "23", "01")))
    pairs = [{"id": "a", "evidence": [2, 3]}, {"id": "b", "evidence": [1, 1]}]
    tooth("A_ROW_OF_RUNG_1_NEEDS_BOTH_ITEMS", [both_right(pairs, a) for a in ("2311", "2411", "3212")] == [2, 1, 0]
          and refused(lambda: both_right(pairs, "231")))
    states = [[True, False, True], [True, False]]
    got = orders(states, ["111111", "12"]), orders(states, ["133331", "11"]), orders(states, ["121111", "21"])
    tooth("A_STATE_CHANGES_WITH_THE_ORDER_AND_AN_INFEASIBLE_ONE_IS_COUNTED_ONCE",
          [(g["changing"], g["infeasible_in_some_order"]) for g in got] == [(1, 1), (1, 0), (2, 2)])
    rows = [{"instruction": "x", "candidates": ["b", "a", "c"]}, {"instruction": "x", "candidates": ["a", "b", "c"]}]
    flags = [{"feasible": [True, False, False]}, {"feasible": [False, True, False]}]
    tooth("THE_FLAGS_OF_A_STATE_FOLLOW_ITS_SORTED_MENU", sorted_states(rows, flags) == [[False, True, False]])
    mean, p = sign_flip([1, 1, 1, 1, 1])
    none = sign_flip([1, -1, 1, -1])
    tooth("THE_TEST_IS_EXACT_ON_KNOWN_CASES", (mean, p) == (1, 2 / 32) and none == (0, 1.0) and sign_flip([3, 1, 2]) == (2, 0.25)
          and sign_flip([-3, -1, -2]) == (-2, 0.25))
    models = [(0.1, 10), (0.2, 0), (0.3, 4)]
    tooth("BEST_OF_K_TAKES_THE_LOWEST_LOSS_OF_EVERY_DRAW", best_of(models, 3)["picked"] == 10
          and best_of(models, 2)["picked"] == 20 / 3 and best_of(models, 1)["picked"] == best_of(models, 1)["at_random"])
    few, many = list(range(10, 20)), [100 + 2 * i for i in range(10)]
    said = [reading({"infeasible": paired(*bad), "right": paired(*right)}) for bad, right in (
        ((few, many), (many, few)), ((many, few), (few, many)), ((few, many), (few, many)), ((few, few[:9] + [900]), (few, many)),
        ((few, few[:5] + many[5:]), (few, many)), ((few, many[:9] + [0]), (few, many)))]
    tooth("THE_READING_FOLLOWS_THE_LEVEL_THE_SIGN_THE_TIES_AND_THE_RIGHT_ANSWERS", [
        "the grown models make fewer" in said[0] and "neither" not in said[0], "the scratch models make fewer" in said[1] and "neither" not in said[1],
        "the grown models make fewer" in said[2] and "neither arm is called better" in said[2], "9 tied pairs" in said[3],
        "5 tied pairs" in said[4], "the grown models make fewer" in said[5]] == [True] * 6
        and "does not decide it, and that is no evidence" in reading({"infeasible": paired(few, few[::-1]), "right": paired(few, many)}))
    counts, entries = made_up()
    made = comparison(counts, entries)
    cell = made["growth_against_scratch"]["step-07500.pt fresh"]
    primary = cell["infeasible"]
    tooth("THE_PRIMARY_COMPARISON_PAIRS_THE_SEEDS_AT_STEP_7500_ON_THE_NEW_EXAM",
          primary["grown"] == [100240 + 1000 * s for s in range(1, 11)] and primary["mean_difference"] == -79676
          and primary["scratch"] == [0 if s == 3 else 200240 + 1000 * s for s in range(1, 11)] and primary["p"] == 22 / 1024
          and primary["pairs"] == {"grown_lower": 9, "grown_higher": 1, "tied": 0} and made["primary"]["reading"] == reading(cell)
          and made["primary"]["cells"]["grown"]["new-plain"]["infeasible"] == primary["grown"])
    clean = made["clean"]["best.pt"]
    tooth("A_MODEL_WITHOUT_A_BAD_MOVE_IS_NAMED_AND_NOT_COUNTED_AMONG_THE_OTHERS", clean["models"] == clean["whole_on_dev"] == 20
          and clean["infeasible_among_them"] == {"holdout": 0, "values": 19, "reader": 19, "fresh": 19, "fresh known-plain": 0}
          and clean["infeasible_on_values_or_fresh"] == 19 and clean["without_infeasible_on_both"] == ["scratch 3"])
    word = made["around"]["fresh word"]
    tooth("THE_MEANS_AND_THE_REPLAY_ARE_READ_AT_THE_SCORED_POINT",
          word["grown"]["infeasible"] == [100341 + 1000 * s for s in range(1, 11)]
          and made["around"]["values plain"]["scratch"]["infeasible"][:3] == [201320, 202320, 0]
          and made["replay"]["noreplay"] == {"a5": [301050, 302050, 303050], "r1": [301060, 302060, 303060]}
          and made["replay"]["grown"]["a5"] == [100050 + 1000 * s for s in range(1, 11)]
          and abs(made["best_of"]["headline"]["picked"] - (100340 + 1000 * 11 / 6)) < 1e-6)
    tooth("A_MODEL_THAT_THE_CODE_MAKES_WORSE_IS_NAMED", word["models_without_infeasible"] == 1 and word["models_with_fewer_infeasible"] == 0
          and len(word["models_with_more_infeasible"]) == len(word["models_with_fewer_right"]) == 19
          and "scratch 3" not in word["models_with_more_infeasible"] and made["around"]["fresh plain"]["models_with_more_infeasible"] == [])
    whole_series(counts, entries)
    other = [dict(r, sha256="another") if i == 5 else r for i, r in enumerate(counts)]
    quiet = [r for r in counts if r["checkpoint"] != "noreplay-2/best.pt"]
    less = [r for r in counts if not r["checkpoint"].startswith("grown-2/")]  # the run is missing on both sides
    tooth("A_SERIES_WITH_A_MISSING_RUN_OTHER_WEIGHTS_OR_NO_ANSWERS_IS_REFUSED", all(refused(lambda c=c, e=e: whole_series(c, e), SystemExit) for c, e in (
        (less, [e for e in entries if e["name"] != "grown-2"]), (counts, entries[1:]), (other, entries), (quiet, entries))))
    with tempfile.TemporaryDirectory(prefix="report-") as tmp:
        line = {"checkpoint": "m/best.pt", "set": "values", "mode": "plain", "rows_sha256": "rows", "answers": "1"}

        def read(*files, others=False):
            paths = [Path(tmp) / ("%d.jsonl" % i) for i in range(len(files))]
            for path, body in zip(paths, files):
                path.write_text("".join(json.dumps(dict(line, **x)) + "\n" for x in body), encoding="utf-8")
            return list(answer_lines(paths, {"values": "rows"}, others))
        good = len(read([{}, {"mode": "word"}], [{"checkpoint": "n/best.pt"}])) == 3 and len(read([{}, {"set": "dev"}], others=True)) == 1
        tooth("AN_ANSWER_ON_OTHER_ROWS_TWICE_OR_OF_AN_UNKNOWN_SET_IS_REFUSED", good and all(refused(lambda f=f: read(*f), SystemExit) for f in (
            ([{"rows_sha256": "others"}],), ([{}], [{}]), ([{"set": "dev"}],))))
    print("report check: 14 checks, failed %d" % len(failed))
    return 1 if failed else 0


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("count")
    c.add_argument("--answers", type=Path, nargs="+", required=True)
    c.add_argument("--keys", type=Path, required=True)
    c.add_argument("--exam", type=Path)
    c.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("compare")
    m.add_argument("--counts", type=Path, required=True)
    m.add_argument("--runs", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    sub.add_parser("check")
    args = cli.parse_args()
    return check() if args.cmd == "check" else {"count": count, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
