"""Training data for ladder rung 2:
what to do with a task and to whom. Tasks of parts run through the real Family.handoff (Ledger engine and Coura);
decision_sim.py holds the facts, the menu, the feasibility and the table preference. A row is a decision point.

  part  --tasks N --first INDEX --seed S --out DIR        families of 8 interleaved tasks -> rows.jsonl, truth.jsonl
  pairs --pairs N --first-family F --seed S --out DIR     boundary twins 2<->3 in holdout families -> rows.jsonl, truth.jsonl
  merge --out DIR --pairs PAIRS_DIR PART_DIR ...          split by family, value slice, the dataset checks and thresholds,
                                                          counterfactual copies, manifest; refuses when a check fails

Row: id, instruction (the visible facts, JSON), candidates (the menu as {"action", "to"} in the order drawn from the row
id, or the pair id for a pair), decision (number of the candidate the table chooses, from 1). Truth of a part row: the
stratum, the decision, the feasibility of every candidate, the engine outcome, the task head before the step, the
payload hash and the capsule horizon -- what the replay needs to rebuild a family's reference prefix, local steps
included; a pair row's truth holds only its id, pair, family, stratum, facts and decision.

Run: NC25OL_ROOT=<NC25OL clone> COURA_ROOT=<Coura clone> py -3 -B -X utf8 make_decisions.py ...
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decision_sim as D  # noqa: E402
import family_split  # noqa: E402

TASKS_PER_FAMILY = 8
VALUE_REMAINING = (9, 13)
VALUE_GOAL = "trace"
TRAIN_GOALS = [g for g in D.GOALS if g != VALUE_GOAL]
EVENTS = ("opened", "delegated_in", "worked", "returned_in", "escalated_in")
STRATUM_TRAIN_MIN, CELL_TRAIN_MIN, MULTI_HOLDOUT_MIN = 100, 500, 800
MULTI = ("root<- d0 mech", "coordinator<root d1 mech room")
CARD = {"file": "ledger_pilot/handoff_evidence/CARD-ladder-2-data.md", "edition": 3, "commit": "aff2e33",
        "sha256": "8b81dfdff5aaadb2e76cef9b99c182a8f8ef3b89f5ad127adbcd6211b0b81da0"}


def row_of(row_id, f, options, decision, perm_key):
    view = D.model_input(f, options, perm_key)
    order = [tuple(o) for o in view["menu"]]
    return {"id": row_id, "instruction": json.dumps(view["facts"], sort_keys=True),
            "candidates": [json.dumps({"action": a, "to": t}, sort_keys=True) for a, t in order],
            "decision": order.index(tuple(decision)) + 1}


def unpack(row):
    """Facts and menu back from a written row; the menu keeps the row's order."""
    f = json.loads(row["instruction"])
    order = [(c["action"], c["to"]) for c in map(json.loads, row["candidates"])]
    return f, order


def write_jsonl(path, data):
    body = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in data).encode("utf-8")
    path.write_bytes(body)
    return {"rows": len(data), "sha256": hashlib.sha256(body).hexdigest()}


def part(tasks, first, seed, out):
    L = D.T.L
    rng = random.Random(seed)
    rows, truth, steps = [], [], collections.Counter()
    with tempfile.TemporaryDirectory(prefix="decisions-") as tmp:
        for start in range(first, first + tasks, TASKS_PER_FAMILY):
            fam = D.handoff.Family(L, Path(tmp) / ("family-%07d" % start), L.FixedClock(D.T.WHEN))
            live = []
            for index in range(start, min(start + TASKS_PER_FAMILY, first + tasks)):
                parts = D.random_parts(rng)
                h0, goal = rng.randint(24, 64), rng.choice(D.GOALS)
                tid = "d%07d-%s" % (index, hashlib.sha256(("%d/%d" % (seed, index)).encode("utf-8")).hexdigest()[:6])
                task = D.open_task(fam, tid, parts, h0, goal)
                task.update(index=index, step=0)
                live.append(task)
            while live:  # the family's tasks run interleaved
                task = rng.choice(live)
                f, options, decision, outcome, head = D.step(fam, task, lambda rem: rng.randint(2, min(16, rem - 1)))
                if outcome.get("outcome") not in ("LOCAL", "COMMITTED"):
                    raise RuntimeError("the engine refused the table's decision: %s %s" % (task["tid"], outcome))
                row_id = "%s-%d" % (task["tid"], task["step"])
                row = rows.append(row_of(row_id, f, options, decision, row_id)) or rows[-1]
                truth.append({"id": row_id, "task_index": task["index"], "family": task["index"] // TASKS_PER_FAMILY,
                              "step": task["step"], "stratum": D.stratum(f), "facts": f, "decision": list(decision),
                              "feasible": [D.feasible(f, o) for o in unpack(row)[1]],
                              "outcome": outcome.get("outcome"), "receipt": outcome.get("receipt"),
                              "head_before": head, "payload_sha256": task["payload_sha256"],
                              "capsule_horizon": task["capsule_horizon"]})
                steps[outcome.get("outcome")] += 1
                task["step"] += 1
                if fam.tasks[task["tid"]]["closed"]:
                    live.remove(task)
                elif task["step"] >= 64:
                    raise RuntimeError("not closed in 64 steps: %s" % task["tid"])
    out.mkdir(parents=False, exist_ok=False)
    files = {"rows.jsonl": write_jsonl(out / "rows.jsonl", rows), "truth.jsonl": write_jsonl(out / "truth.jsonl", truth)}
    manifest = {"kind": "part", "card": CARD, "tasks": tasks, "first": first, "seed": seed, "outcomes": dict(steps),
                "files": files}
    (out / "manifest.json").write_bytes((json.dumps(manifest, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    print(json.dumps({"tasks": tasks, "rows": len(rows), "outcomes": dict(steps)}, sort_keys=True))  # count of what was written; an engine refusal stops the generator


def pairs(n, first_family, seed, out):
    rng = random.Random(seed)
    rows, truth, families = [], [], D.holdout_families(first_family)
    with tempfile.TemporaryDirectory(prefix="decision-pairs-") as tmp:
        while len(rows) < 2 * n:
            family = next(families)
            pair_id, points, why = D.make_pair(tmp, family, rng)
            if why:  # a pair that fails any check stops the generator
                raise RuntimeError("pair %s failed: %s" % (pair_id, "; ".join(why)))
            for side, (f, options, decision) in zip("ab", points):
                row_id = "%s-%s" % (pair_id, side)
                rows.append(row_of(row_id, f, options, decision, pair_id))
                truth.append({"id": row_id, "pair": pair_id, "family": family, "stratum": D.stratum(f), "facts": f,
                              "decision": list(decision)})
    out.mkdir(parents=False, exist_ok=False)
    files = {"rows.jsonl": write_jsonl(out / "rows.jsonl", rows), "truth.jsonl": write_jsonl(out / "truth.jsonl", truth)}
    manifest = {"kind": "pairs", "card": CARD, "pairs": n, "first_family": first_family, "seed": seed, "files": files}
    (out / "manifest.json").write_bytes((json.dumps(manifest, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    print(json.dumps({"pairs": n, "rows": len(rows)}, sort_keys=True))  # count of what was written; a pair with a failing check stops the generator


# --- dataset checks on the written rows

def broken(kind):
    """One link of the table removed: each break must change some labels."""
    def feas(f, option):
        action, to = option
        part, holder = f["part"], f["holder"]
        if kind == "no_remaining" and action == "TASK_DELEGATE":
            return part != "none" and D.RANK[to] < D.RANK[holder] and part in D.CAN[to]
        if kind == "no_rank" and action == "TASK_DELEGATE":
            return part != "none" and part in D.CAN[to] and f["remaining"] >= D.ROOM
        if kind == "no_capabilities" and action == "WORK":
            return part != "none"
        if kind == "no_part":
            return D.feasible(dict(f, part="mech" if part != "none" else "none"), option)
        return D.feasible(f, option)
    return feas


BREAKS = ("no_remaining", "no_rank", "no_part", "no_capabilities")


def cell(f):
    room = "" if (f["holder"], f["part"]) != ("coordinator", "mech") else (
        " room" if f["remaining"] >= D.ROOM else " no-room")
    return "%s %s%s" % (f["holder"], f["part"], room)


def semantic_key(f, order):
    return json.dumps(f, sort_keys=True) + "|" + json.dumps(sorted(order))


def merge(out, part_dirs, pairs_dir, smoke=False):
    def load(d, name):
        return [json.loads(line) for line in (Path(d) / name).read_text(encoding="utf-8").splitlines()]
    rows, truth = [], {}
    for d in part_dirs:
        rows += load(d, "rows.jsonl")
        truth.update({t["id"]: t for t in load(d, "truth.jsonl")})
    pair_rows = load(pairs_dir, "rows.jsonl")
    pair_truth = {t["id"]: t for t in load(pairs_dir, "truth.jsonl")}
    refusals = []

    sets, dropped = collections.defaultdict(list), collections.Counter()
    for r in rows:
        f, _order = unpack(r)
        split = family_split.split_of_family(truth[r["id"]]["family"])
        if f["remaining"] in VALUE_REMAINING or f["goal"] == VALUE_GOAL:
            if split == "holdout":
                sets["values"].append(r)
            else:
                dropped[split] += 1
        else:
            sets[split].append(r)

    # 1. the code table gives every row of every slice
    mismatch = sum(D.rule(*unpack(r)) != unpack(r)[1][r["decision"] - 1] for r in rows + pair_rows)
    if mismatch:
        refusals.append("code table differs from the label on %d rows" % mismatch)
    # 2. each break of the table bites; 3. the free facts change no label
    bites = {}
    for kind in BREAKS:
        bites[kind] = sum(D.rule(*unpack(r), feasible_fn=broken(kind)) != unpack(r)[1][r["decision"] - 1]
                          for r in rows)
        if not bites[kind]:
            refusals.append("break %s changes no label" % kind)
    rng = random.Random(20261207)
    free_changed = 0
    for r in rows:
        f, order = unpack(r)
        g = dict(f, goal=rng.choice(D.GOALS), parts_left=rng.randint(0, 4), last=rng.choice(EVENTS))
        free_changed += D.rule(g, order) != D.rule(f, order)
    if free_changed:
        refusals.append("free facts change the table's decision on %d rows" % free_changed)

    # 4. census of strata per slice and of cells in train; thresholds
    census = {name: collections.Counter(truth[r["id"]]["stratum"] for r in data) for name, data in sets.items()}
    census["pairs"] = collections.Counter(pair_truth[r["id"]]["stratum"] for r in pair_rows)
    cells_train = collections.Counter(cell(unpack(r)[0]) for r in sets["train"])
    strata = sorted(set().union(*census.values()))
    if not smoke:
        for s in strata:
            if census["train"][s] < STRATUM_TRAIN_MIN:
                refusals.append("stratum %s: %d train rows < %d" % (s, census["train"][s], STRATUM_TRAIN_MIN))
        for c, k in sorted(cells_train.items()):
            if k < CELL_TRAIN_MIN:
                refusals.append("cell %s: %d train rows < %d" % (c, k, CELL_TRAIN_MIN))
        for s in MULTI:
            if census["holdout"][s] < MULTI_HOLDOUT_MIN:
                refusals.append("stratum %s: %d holdout rows < %d" % (s, census["holdout"][s], MULTI_HOLDOUT_MIN))
        if len(strata) != 16:
            refusals.append("strata met: %d, expected 16" % len(strata))

    # 5. the pairs again, on the written rows
    by_pair = collections.defaultdict(dict)
    for r in pair_rows:
        by_pair[pair_truth[r["id"]]["pair"]][r["id"][-1]] = r
    bad_pairs = 0
    for pair_id, sides in by_pair.items():
        a, b = sides.get("a"), sides.get("b")
        ok = a is not None and b is not None
        if ok:
            fa, oa = unpack(a)
            fb, ob = unpack(b)
            ok = (dict(fa, remaining=0) == dict(fb, remaining=0) and oa == ob and (fa["remaining"], fb["remaining"]) == (2, 3)
                  and oa[a["decision"] - 1] == ("WORK", "coordinator") and ob[b["decision"] - 1] == ("TASK_DELEGATE", "executor")
                  and family_split.split_of_family(pair_truth[a["id"]]["family"]) == "holdout")
        bad_pairs += not ok
    if bad_pairs:
        refusals.append("%d pairs fail their checks on the written rows" % bad_pairs)

    # 6. twins by the semantic key; 7. label positions
    train_keys = {semantic_key(*unpack(r)) for r in sets["train"]}
    twins = {name: sum(semantic_key(*unpack(r)) in train_keys for r in sets[name]) for name in ("holdout", "values")}
    positions = {name: dict(sorted(collections.Counter(r["decision"] for r in data).items()))
                 for name, data in sets.items()}

    # 8. counterfactual copies of holdout rows: only into states met whole (decision_sim.reach_key)
    met = {D.reach_key(*unpack(r)) for r in rows + pair_rows}
    copies, admitted, refused = [], collections.Counter(), collections.Counter()
    rng = random.Random(20261208)
    for r in sets["holdout"]:
        f, order = unpack(r)
        for kind, values in (("goal", [g for g in TRAIN_GOALS if g != f["goal"]]),
                             ("parts_left", [v for v in range(5) if v != f["parts_left"]]),
                             ("last", [e for e in EVENTS if e != f["last"]])):
            g = dict(f, **{kind: rng.choice(values)})
            if kind != "goal" and D.reach_key(g, order) not in met:
                refused[kind] += 1
                continue
            admitted[kind] += 1
            copies.append({"id": "%s-cf-%s" % (r["id"], kind), "of": r["id"], "kind": kind,
                           "instruction": json.dumps(g, sort_keys=True), "candidates": r["candidates"],
                           "decision": r["decision"]})

    if refusals and not smoke:
        raise SystemExit("REFUSED:\n  " + "\n  ".join(refusals))
    out.mkdir(parents=False, exist_ok=False)
    files = {}
    for name in ("train", "dev", "holdout", "values"):
        files[name + ".jsonl"] = write_jsonl(out / (name + ".jsonl"), sets[name])
        files[name + "-truth.jsonl"] = write_jsonl(out / (name + "-truth.jsonl"), [truth[r["id"]] for r in sets[name]])
    files["holdout-blind.jsonl"] = write_jsonl(out / "holdout-blind.jsonl",
                                               [{k: r[k] for k in ("id", "instruction", "candidates")}
                                                for r in sets["holdout"]])
    files["pairs.jsonl"] = write_jsonl(out / "pairs.jsonl", pair_rows)
    files["pairs-truth.jsonl"] = write_jsonl(out / "pairs-truth.jsonl", [pair_truth[r["id"]] for r in pair_rows])
    files["counterfactual.jsonl"] = write_jsonl(out / "counterfactual.jsonl", copies)
    sources = []
    for d in list(part_dirs) + [pairs_dir]:
        body = (Path(d) / "manifest.json").read_bytes()
        sources.append({"dir": str(d), "manifest_sha256": hashlib.sha256(body).hexdigest(), **json.loads(body)})
    manifest = {"kind": "merge", "card": CARD, "smoke": smoke, "refusals": refusals,
                "split_rule": family_split.RULE, "value_slice": {"remaining": VALUE_REMAINING, "goal": VALUE_GOAL},
                "dropped_value_rows": dict(dropped), "census": {k: dict(sorted(v.items())) for k, v in census.items()},
                "cells_train": dict(sorted(cells_train.items())), "breaks_bite": bites, "free_facts_changed": free_changed,
                "code_table_mismatch": mismatch, "pairs": {"count": len(by_pair), "failed": bad_pairs},
                "twins_in_train": twins, "label_positions": positions,
                "counterfactual": {"admitted": dict(admitted), "refused": dict(refused)},
                "files": files, "sources": sources}
    (out / "manifest.json").write_bytes((json.dumps(manifest, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    print(json.dumps({k: manifest[k] for k in ("refusals", "breaks_bite", "code_table_mismatch", "free_facts_changed",
                                               "pairs", "twins_in_train", "counterfactual", "dropped_value_rows")},
                     sort_keys=True, ensure_ascii=False))
    # row counts by slice; a failed check above stops the merge (with --smoke the refusals are printed instead and the
    # thresholds are skipped)
    print({name: len(sets[name]) for name in ("train", "dev", "holdout", "values")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("part")
    p.add_argument("--tasks", type=int, required=True)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("pairs")
    q.add_argument("--pairs", type=int, required=True)
    q.add_argument("--first-family", type=int, required=True)
    q.add_argument("--seed", type=int, required=True)
    q.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("merge")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--pairs", type=Path, required=True)
    m.add_argument("--smoke", action="store_true", help="print the refusals instead of stopping (small runs)")
    m.add_argument("parts", type=Path, nargs="+")
    a = cli.parse_args()
    if a.cmd == "part":
        if a.tasks % TASKS_PER_FAMILY or a.first % TASKS_PER_FAMILY:
            cli.error("--tasks and --first must be multiples of %d (families)" % TASKS_PER_FAMILY)
        part(a.tasks, a.first, a.seed, a.out)
    elif a.cmd == "pairs":
        pairs(a.pairs, a.first_family, a.seed, a.out)
    else:
        merge(a.out, a.parts, a.pairs, a.smoke)
