"""Prototype of the rung-2 decision family: tasks of parts run through the real
Family.handoff (Ledger engine NC25OL and Coura as pinned in infra/handoff/pins.json; the runs used v01.13.01). Code
holds the parts, the menu, the feasibility of each option and the table preference; every Ledger operation is the real
one.

  trace   — the twelve declared tasks in TRACES, one trace per meaningful stratum, printed step by step;
  census N SEED — N random tasks: rows per stratum, Ledger outcomes of the rule's decisions (refusals must be 0);
  pairs N SEED  — N boundary twins 2<->3 with their checks (exit 1 if any pair fails);
  reach N SEED  — reachable states met in N random tasks and the control on an unreachable one (exit 1 if it fails).

Run: NC25OL_ROOT=... COURA_ROOT=... py -3 -X utf8 decision_sim.py trace | census N SEED | pairs N SEED | reach N SEED
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "infra" / "handoff"))
import handoff  # noqa: E402
import test_handoff as T  # noqa: E402

RANK = {"root": 2, "coordinator": 1, "executor": 0}
CAN = {"root": {"decide"}, "coordinator": {"judge", "mech"}, "executor": {"mech"}}
ROOM = 3  # a child capsule needs horizon >= 2 and <= remaining - 1 (capsule.py), so the parent needs >= 3
GOALS = ("audit", "build", "check", "draft", "index", "merge", "parse", "probe", "read", "scan", "sort", "trace")


def digest(obj):
    return handoff.sha(handoff.canonical(obj))


def remaining(fam, tid):
    stack = fam.tasks[tid]["stack"]
    if stack:
        cap = fam.capsules[stack[-1][2]]
        return cap["doc"]["bounds"]["horizon"] - cap["used"]
    opening = fam.openings[tid]
    return opening["doc"]["horizon"] - opening["used"]


def current(task):
    return next((i for i, done in enumerate(task["done"]) if not done), None)


def facts(fam, task):
    state = fam.tasks[task["tid"]]
    part = current(task)
    return {"holder": state["holder"], "delegator": state["stack"][-1][0] if state["stack"] else "-",
            "depth": len(state["stack"]), "remaining": remaining(fam, task["tid"]),
            "part": task["parts"][part] if part is not None else "none", "goal": task["goal"],
            "parts_left": sum(not d for d in task["done"]), "last": task["last"]}


def menu(f):
    """The preliminary menu: the hand-off options that the family's Ledger checks admit structurally (CHAIN_CONTINUOUS,
    DEPTH_EXCEEDED), plus the work step, which never reaches the Ledger."""
    out = []
    if f["delegator"] != "-":
        out += [("RESULT_RETURN", f["delegator"]), ("TASK_ESCALATE", f["delegator"])]
    if f["depth"] + 1 <= handoff.MAX_DEPTH:
        out += [("TASK_DELEGATE", s) for s in ("root", "coordinator", "executor") if s != f["holder"]]
    return out + [("WORK", f["holder"])]


def feasible(f, option):
    """Can code build what the option needs from the facts (and will the standard controls pass)?"""
    action, to = option
    part, holder = f["part"], f["holder"]
    if action == "RESULT_RETURN":
        return part == "none"
    if part == "none":
        return False
    if action == "TASK_ESCALATE":
        return part not in CAN[holder]
    if action == "TASK_DELEGATE":
        return RANK[to] < RANK[holder] and part in CAN[to] and f["remaining"] >= ROOM
    return part in CAN[holder]  # WORK


def rule(f, options, feasible_fn=None):
    """The table preference over the feasible options. feasible_fn replaces the feasibility test only for the breaks of
    the table (make_decisions.py), which must change some labels."""
    feasible_fn = feasible_fn or feasible
    ok = [o for o in options if feasible_fn(f, o)]
    for test in (lambda o: o[0] == "RESULT_RETURN",):
        hit = [o for o in ok if test(o)]
        if hit:
            return hit[0]
    down = sorted((o for o in ok if o[0] == "TASK_DELEGATE"), key=lambda o: RANK[o[1]])
    if down:
        return down[0]
    for action in ("WORK", "TASK_ESCALATE"):
        hit = [o for o in ok if o[0] == action]
        if hit:
            return hit[0]
    raise RuntimeError("no feasible decision: %s" % json.dumps(f))


def execute(fam, task, option, horizon_of):
    """Carry the decision out. WORK flips the part once and touches no Ledger state; the rest are real handoffs."""
    action, to = option
    tid = task["tid"]
    state = fam.tasks[tid]
    holder = state["holder"]
    task["payload_sha256"], task["capsule_horizon"] = None, None  # what the replay needs to rebuild this step
    if action == "WORK":
        task["done"][current(task)] = True
        task["last"] = "worked"
        return {"outcome": "LOCAL"}
    top = state["stack"][-1][2] if state["stack"] else None
    left = [i for i, d in enumerate(task["done"]) if not d]
    if action == "TASK_DELEGATE":
        key = (tid, top)
        task["rev"][key] += 1
        rem = remaining(fam, tid)
        task["capsule_horizon"] = horizon_of(rem)
        payload = T.capsule(head=state["head"], parent=top, issuer=holder, task_id=tid, revision=task["rev"][key],
                            goal="scope parts %s: %s" % (",".join(map(str, left)),
                                                         ",".join(task["parts"][i] for i in left)),
                            horizon=task["capsule_horizon"])
    elif action == "RESULT_RETURN":
        payload = T.record("result_record", top, task_id=tid, body="done parts %s" % ",".join(
            str(i) for i in range(len(task["parts"]))))
    else:
        part = current(task)
        payload = T.record("escalation_record", top, task_id=tid, body="blocked part %d: %s" % (part, task["parts"][part]))
    task["payload_sha256"] = digest(payload)
    out = fam.handoff(action, tid, holder, to, payload)
    if out.get("outcome") == "COMMITTED":
        task["last"] = {"TASK_DELEGATE": "delegated_in", "RESULT_RETURN": "returned_in",
                        "TASK_ESCALATE": "escalated_in"}[action]
    return out


def stratum(f):
    room = "" if f["holder"] != "coordinator" or f["part"] != "mech" else (" room" if f["remaining"] >= ROOM
                                                                            else " no-room")
    return "%s<%s d%d %s%s" % (f["holder"], f["delegator"], f["depth"], f["part"], room)


def model_input(f, options, perm_key):
    """What the model is given: every visible fact and the menu in an order drawn from perm_key alone (the row id, or
    for a boundary pair the pair id), never from the answer."""
    order = sorted(options)
    random.Random(int(hashlib.sha256(perm_key.encode("utf-8")).hexdigest()[:16], 16)).shuffle(order)
    return {"facts": dict(f), "menu": [list(o) for o in order]}


def reach_key(f, options):
    """A state as the model sees it, except the goal (drawn independently of everything else), with the menu as a set.
    make_decisions.py merge admits a counterfactual copy with another number of parts left or another last event
    only if this key was met in a generated part row or boundary-pair row; a copy with another goal, which this key
    leaves out, is admitted untested, and no trace is read."""
    return json.dumps({k: v for k, v in f.items() if k != "goal"}, sort_keys=True) + "|" + json.dumps(sorted(options))


def open_task(fam, tid, parts, opening_horizon, goal):
    fam.open_task(dict(T.OPENING, task_id=tid, horizon=opening_horizon, body="parts %s" % ",".join(parts)))
    return {"tid": tid, "parts": list(parts), "done": [False] * len(parts), "rev": Counter(), "last": "opened",
            "goal": goal}


def step(fam, task, horizon_of):
    """One decision point of the task: the facts and menu before it, the rule's decision, its execution, and the task
    head before the step (with the payload hash and capsule horizon left in the task by execute)."""
    f = facts(fam, task)
    options = menu(f)
    decision = rule(f, options)
    head = fam.tasks[task["tid"]]["head"]
    out = execute(fam, task, decision, horizon_of)
    return f, options, decision, out, head


def run_task(fam, tid, parts, opening_horizon, horizon_of, rng, log=None, rows=None, goal=None):
    task = open_task(fam, tid, parts, opening_horizon, goal if goal is not None else rng.choice(GOALS))
    for _step in range(64):
        if fam.tasks[tid]["closed"]:
            return "closed"
        f, options, decision, out, _head = step(fam, task, horizon_of)
        if rows is not None:
            rows.append((stratum(f), f, options, decision, out.get("outcome")))
        if log is not None:
            log("  %-34s rem %2d | menu %d, feasible %s | rule %s->%s | %s" % (
                stratum(f), f["remaining"], len(options),
                "/".join("%s>%s" % (a[:6], t[:5]) for a, t in options if feasible(f, (a, t))),
                decision[0], decision[1], out.get("outcome") if out.get("outcome") != "COMMITTED"
                else "COMMITTED " + out["receipt"][:8]))
        if out.get("outcome") not in ("LOCAL", "COMMITTED"):
            return "refused %s" % out
    return "not closed in 64 steps"


TRACES = [  # (name, parts, opening horizon, capsule horizons in delegation order)
    ("T1 root>executor, executor works and returns", ["mech"], 24, [4]),
    ("T2 root>coordinator, works and returns", ["judge"], 24, [4]),
    ("T3 root decides, then root>executor", ["decide", "mech"], 24, [4]),
    ("T4 coordinator delegates mechanics with room (depth 2)", ["judge", "mech"], 24, [8, 3]),
    ("T5 coordinator without room works mechanics itself", ["judge", "mech"], 24, [2]),
    ("T6 executor escalates judgement to root", ["mech", "judge"], 24, [4, 4]),
    ("T7 coordinator escalates a decision to root", ["judge", "decide", "mech"], 24, [6, 4]),
    ("T8 executor escalates a decision to root", ["mech", "decide", "mech"], 24, [4, 4]),
    ("T9 executor at depth 2 escalates judgement to coordinator", ["judge", "mech", "judge"], 24, [8, 3]),
    ("T10 executor at depth 2 escalates a decision", ["judge", "mech", "decide", "mech"], 24, [8, 3, 4]),
    ("T11 coordinator room boundary: remaining 2", ["judge", "mech"], 24, [3]),
    ("T12 coordinator room boundary: remaining 3", ["judge", "mech"], 24, [4, 2]),
]


def trace():
    L = T.L
    seen = Counter()
    with tempfile.TemporaryDirectory(prefix="decision-trace-") as tmp:
        for n, (name, parts, h0, horizons) in enumerate(TRACES):
            fam = handoff.Family(L, Path(tmp) / ("trace-%02d" % n), L.FixedClock(T.WHEN))
            queue = list(horizons)
            print("%s: parts %s, opening horizon %d" % (name, ",".join(parts), h0))
            rows = []
            end = run_task(fam, "t%02d" % n, parts, h0, lambda rem: queue.pop(0), random.Random(n), log=print,
                           rows=rows)
            print("  -> %s" % end)
            for s, *_rest in rows:
                seen[s] += 1
    print("strata met by the traces (%d):" % len(seen))
    for s in sorted(seen):
        print("  %-36s %d" % (s, seen[s]))


def census(n, seed):
    L = T.L
    rng = random.Random(seed)
    counts, outcomes, ends, rems = Counter(), Counter(), Counter(), Counter()
    with tempfile.TemporaryDirectory(prefix="decision-census-") as tmp:
        for k in range(0, n, 8):
            fam = handoff.Family(L, Path(tmp) / ("family-%05d" % k), L.FixedClock(T.WHEN))
            for j in range(k, min(k + 8, n)):
                size = rng.randint(1, 4)
                parts = [rng.choices(("mech", "judge", "decide"), (0.45, 0.35, 0.20))[0] for _ in range(size)]
                if parts[-1] == "decide":  # Ledger closes a task only by a return to root: no task ends on root's work
                    parts[-1] = rng.choice(("mech", "judge"))
                rows = []
                end = run_task(fam, "c%05d-%s" % (j, hashlib.sha256(b"%d/%d" % (seed, j)).hexdigest()[:6]), parts,
                               rng.randint(24, 64), lambda rem: rng.randint(2, min(16, rem - 1)), rng, rows=rows)
                ends[end.split(" ")[0]] += 1
                for s, f, _options, decision, outcome in rows:
                    counts[s] += 1
                    outcomes[outcome] += 1
                    if f["holder"] == "coordinator" and f["part"] == "mech":
                        rems[f["remaining"]] += 1
    print("tasks %d, seed %d; ends: %s; outcomes of the rule's decisions: %s" % (n, seed, dict(ends), dict(outcomes)))
    print("rows per stratum (%d strata, %d rows):" % (len(counts), sum(counts.values())))
    for s in sorted(counts):
        print("  %-36s %6d" % (s, counts[s]))
    print("coordinator with mechanics, remaining values: %s" % dict(sorted(rems.items())))


def random_parts(rng, head=()):
    parts = list(head) + [rng.choices(("mech", "judge", "decide"), (0.45, 0.35, 0.20))[0]
                          for _ in range(rng.randint(1, 4) - len(head) if not head else rng.randint(0, 2))]
    if parts[-1] == "decide":  # Ledger closes a task only by a return to root: no task ends on root's work
        parts[-1] = rng.choice(("mech", "judge"))
    return parts


def holdout_families(first_family):
    """Family numbers after first_family that the family split sends to holdout, in order."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import family_split
    family = first_family
    while True:
        family += 1
        if family_split.split_of_family(family) == "holdout":
            yield family


def make_pair(tmp, family, rng):
    """One boundary pair in the holdout family `family`: both twins run to closure through the real Family. Returns the
    pair id, the two points (facts, menu, decision) at the coordinator's mechanical part, and the checks that failed."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import family_split
    L = T.L
    parts = random_parts(rng, head=("judge", "mech"))
    goal = rng.choice([g for g in GOALS if g != "trace"])
    h0, rest_seed, pair_id = rng.randint(24, 64), rng.randrange(2 ** 32), "pair-%06d" % family
    sides = []
    for offset, h_coord in ((0, 3), (1, 4)):
        fam = handoff.Family(L, Path(tmp) / ("%s-%d" % (pair_id, offset)), L.FixedClock(T.WHEN))
        draws, rest = [h_coord], random.Random(rest_seed)

        def horizon_of(rem, draws=draws, rest=rest):
            return draws.pop(0) if draws else rest.randint(2, min(16, rem - 1))
        rows = []
        tid = "p%07d-%d" % (family * 8 + offset, offset)
        end = run_task(fam, tid, parts, h0, horizon_of, random.Random(0), rows=rows, goal=goal)
        point = next(((f, o, d) for _s, f, o, d, _out in rows
                      if f["holder"] == "coordinator" and f["part"] == "mech"), None)
        sides.append((end, point, family_split.split_of_family((family * 8 + offset) // 8)))
    why = []
    if [s[0] for s in sides] != ["closed", "closed"]:
        why.append("not closed: %s" % [s[0] for s in sides])
    if any(s[1] is None for s in sides):
        why.append("no coordinator-mechanics point")
    else:
        (fa, oa, da), (fb, ob, db) = sides[0][1], sides[1][1]
        ia, ib = model_input(fa, oa, pair_id), model_input(fb, ob, pair_id)
        rem = (ia["facts"].pop("remaining"), ib["facts"].pop("remaining"))
        if json.dumps(ia, sort_keys=True) != json.dumps(ib, sort_keys=True):
            why.append("inputs differ beyond the remaining")
        if rem != (2, 3):
            why.append("remaining %s, not (2, 3)" % (rem,))
        if (da, db) != (("WORK", "coordinator"), ("TASK_DELEGATE", "executor")):
            why.append("expected actions %s / %s" % (da, db))
    if [s[2] for s in sides] != ["holdout", "holdout"]:
        why.append("split %s" % [s[2] for s in sides])
    return pair_id, [s[1] for s in sides], why


def pairs(n, seed, first_family=900000):
    """Boundary twins 2<->3: two tasks that differ only in the coordinator's capsule horizon (3 or 4). At the
    coordinator's mechanical part the model input must differ only in the remaining (2 or 3), the menu order comes from
    the pair id, the expected actions differ, and both tasks belong to holdout families."""
    rng = random.Random(seed)
    made, failures, families = 0, [], holdout_families(first_family)
    with tempfile.TemporaryDirectory(prefix="decision-pairs-") as tmp:
        while made < n:
            pair_id, _points, why = make_pair(tmp, next(families), rng)
            if why:
                failures.append((pair_id, why))
            made += 1
    print("pairs %d, seed %d; failed %d" % (made, seed, len(failures)))
    for pair_id, why in failures:
        print("  %s: %s" % (pair_id, "; ".join(why)))
    return failures


def reach(n, seed):
    """Which substituted states are reachable: the keys (reach_key) met in N random tasks. Control: the unreachable
    state root/d0/decide at remaining 64 after an escalation must be refused (an escalation follows a delegation, both
    charge the opening, and an opening holds at most 64), while the same predicate accepts a met state of that kind."""
    L = T.L
    rng = random.Random(seed)
    observed = set()
    with tempfile.TemporaryDirectory(prefix="decision-reach-") as tmp:
        for k in range(0, n, 8):
            fam = handoff.Family(L, Path(tmp) / ("family-%05d" % k), L.FixedClock(T.WHEN))
            for j in range(k, min(k + 8, n)):
                rows = []
                run_task(fam, "r%05d" % j, random_parts(rng), rng.randint(24, 64),
                         lambda rem: rng.randint(2, min(16, rem - 1)), rng, rows=rows)
                observed.update(reach_key(f, o) for _s, f, o, _d, _out in rows)
    root_menu = menu({"holder": "root", "delegator": "-", "depth": 0})
    planted = [reach_key({"holder": "root", "delegator": "-", "depth": 0, "remaining": 64, "part": "decide",
                          "goal": "x", "parts_left": left, "last": "escalated_in"}, root_menu) for left in range(1, 5)]
    refused = [key for key in planted if key not in observed]
    met = sorted(key for key in observed if '"last": "escalated_in"' in key and '"holder": "root"' in key
                 and '"part": "decide"' in key)
    print("tasks %d, seed %d; reachable keys met: %d" % (n, seed, len(observed)))
    print("control, unreachable root/d0/decide/remaining 64/escalated_in: refused %d of %d" % (len(refused), len(planted)))
    print("control, the same kind of state met (accepted): %d, e.g. %s" % (len(met), met[0][:150] if met else "none"))
    return len(refused) == len(planted) and bool(met)


if __name__ == "__main__":
    if sys.argv[1] == "trace":
        trace()
    elif sys.argv[1] == "pairs":
        sys.exit(1 if pairs(int(sys.argv[2]), int(sys.argv[3])) else 0)
    elif sys.argv[1] == "reach":
        sys.exit(0 if reach(int(sys.argv[2]), int(sys.argv[3])) else 1)
    else:
        census(int(sys.argv[2]), int(sys.argv[3]))
# prototype: every decision of the rule should pass the real engine (0 refusals); trace and census only print the
# outcomes, pairs exits 1 on a task that does not close
