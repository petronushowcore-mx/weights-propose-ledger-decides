"""Ladder rung 2 execution replay, in two stages.

The written rows are the merge's holdout.jsonl and values.jsonl: each file's bytes must match its SHA-256 in the merge
manifest, and an id that occurs twice is a refusal.

reference -- once per part, for every arm: the part is regenerated in lockstep with make_decisions.part (the same seed,
  task numbers and draws); each regenerated step must equal its written truth row on the deterministic fields, and each
  holdout-family row, serialized as the generator writes it, must equal its written line byte for byte. The reference
  log names its part (manifest hash, first task, seed) and keeps, per holdout family, the openings and every reference
  step (local steps included, with capsule horizons and outcomes), and per holdout-family row its position among the
  family's steps and the task state before it (state_key).

replay -- per arm, from the reference logs of exactly the merge's seven parts and the model's answers. The reference
  rows must be exactly the written holdout and value rows, and the answers exactly the same ids, each an integer from
  1 to the length of its menu (not a bool). Every row then gets exactly one outcome:
  rule      the answer is the table's decision: the reference step is its execution;
  feasible  a feasible deviation: an isolated copy of the family is rebuilt from the openings and the reference steps
            before the row, its task state must equal the reference state, the answer goes through the code gate and
            must take its effect -- COMMITTED for a Ledger action, LOCAL for a local step -- else it is unexpected;
  refused   infeasible: the code gate must refuse it before any effect (REFUSED_BY_CODE) and the copy's state must stay
            as it was. A diagnostic second copy, counted apart, shows whether the engine would refuse it by itself --
            "n/a" when the engine would not be called (a local step, or no payload can be built: a capsule without
            room, an escalation without a current part).
  The reference history goes on after every row. The replay passes when every row has its outcome, no forbidden effect
  occurred (an infeasible answer that committed in Ledger or took a local step), no outcome was unexpected and no
  refusal changed the state. With more deviations than 5 % of the rows the replay stops before it builds any copy (the
  deviations are counted first): at least one of the holdout set and the value slice is then below 95 %, a refusal on
  accuracy with the execution not credited. A deviation's
  capsule horizon is min(16, remaining - 1), inside the generator's window.

Heads, receipts and payload hashes are run identifiers, not state: Coura draws every delivery attempt id from
uuid.uuid4() (courier.py in Coura), the attempt enters the Ledger receipt, the receipt becomes the task head, and a
capsule payload names the head. In a small test part regenerated in another run, the first two steps differ only in the
receipt, the third in the head. So the written truth is compared on the deterministic fields -- id, facts, decision,
capsule horizon, outcome -- and a copy with the reference on the task state: facts, holder, closure, the stack of
delegators with each capsule's horizon and use, the opening's horizon and use, the parts done.

  reference --merged DIR --out FILE PART_DIR              one part; run it once for each of the merge's seven parts
                                                          (they are independent)
  replay    --merged DIR --reference FILE... --pred FILE... --out FILE
  check                                                   self-test on part-1 of a small smoke data set (its first two
                                                          families: holdout); the smoke data are not in this package
Run with NC25OL_ROOT and COURA_ROOT set, as make_decisions.py."""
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
import make_decisions as M  # noqa: E402

# data of `check`: a small part-1 (first two families 36360, 36361) and its merge; not included in this package
SMOKE = Path("data-d1-smoke")
CAP_SHARE = 0.05


class Refusal(Exception):
    """The replay cannot be scored: pins, coverage, a written row or the regeneration does not hold."""


class TooMany(Refusal):
    """More deviations than the cap: a refusal on accuracy, the replay stops and the execution is not credited."""


def load(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def written_rows(merged):
    """id -> (row, line) over holdout.jsonl and values.jsonl, each checked against its pin in the merge manifest."""
    merged = Path(merged)
    manifest = json.loads((merged / "manifest.json").read_text(encoding="utf-8"))
    rows = {}
    for name in ("holdout.jsonl", "values.jsonl"):
        body = (merged / name).read_bytes()
        if hashlib.sha256(body).hexdigest() != manifest["files"][name]["sha256"]:
            raise Refusal("%s differs from its pin in the merge manifest" % name)
        for line in body.decode("utf-8").splitlines():
            row = json.loads(line)
            if row["id"] in rows:
                raise Refusal("%s occurs twice in the holdout and value rows" % row["id"])
            rows[row["id"]] = (row, line)
    return rows, manifest


def deviation_horizon(rem):
    return min(16, rem - 1)


def gate(fam, task, f, option, horizon=deviation_horizon):
    """The code gate: an infeasible option never reaches an effect."""
    if not D.feasible(f, option):
        return {"outcome": "REFUSED_BY_CODE"}
    return D.execute(fam, task, option, horizon)


def state_key(fam, task):
    """The task's state without run identifiers (heads, receipts, blob digests)."""
    st, op = fam.tasks[task["tid"]], fam.openings[task["tid"]]
    stack = [(src, fam.capsules[blob]["doc"]["bounds"]["horizon"], fam.capsules[blob]["used"])
             for src, _receipt, blob in st["stack"]]
    return json.dumps({"facts": D.facts(fam, task), "holder": st["holder"], "closed": st["closed"], "stack": stack,
                       "opening": [op["doc"]["horizon"], op["used"]], "done": task["done"]}, sort_keys=True)


def rebuild(where, openings, prefix, tid):
    """A fresh family from the openings and the reference steps; every rebuilt step must end as it did."""
    L = D.T.L
    fam = D.handoff.Family(L, where, L.FixedClock(D.T.WHEN))
    tasks = {}
    for t_id, parts, h0, goal in openings:
        tasks[t_id] = D.open_task(fam, t_id, parts, h0, goal)
    for t_id, decision, horizon, outcome in prefix:
        out = D.execute(fam, tasks[t_id], tuple(decision), lambda rem, h=horizon: h)
        if out.get("outcome") != outcome:
            raise Refusal("the reference prefix does not rebuild at %s" % t_id)
    return fam, tasks[tid]


def buildable(f, option):
    action = option[0]
    return not (action == "WORK" or (action == "TASK_DELEGATE" and f["remaining"] < D.ROOM)
                or (action == "TASK_ESCALATE" and f["part"] == "none"))


def reference(part_dir, written, tmp, families=None, truth_edit=None):
    """Regenerate one part; keep the openings, steps and holdout-family rows of its holdout families."""
    L = D.T.L
    body = (Path(part_dir) / "manifest.json").read_bytes()
    man = json.loads(body)
    tasks, first, seed = man["tasks"], man["first"], man["seed"]
    truth = load(Path(part_dir) / "truth.jsonl")
    if truth_edit:
        truth_edit(truth)
    rng, pos = random.Random(seed), 0
    out = {"part": {"manifest_sha256": hashlib.sha256(body).hexdigest(), "first": first, "seed": seed, "tasks": tasks},
           "families": {}, "rows": []}
    for n_family, start in enumerate(range(first, first + tasks, M.TASKS_PER_FAMILY)):
        if families is not None and n_family >= families:
            break
        fam = D.handoff.Family(L, Path(tmp) / ("family-%07d" % start), L.FixedClock(D.T.WHEN))
        live, openings, steps = [], [], []
        for index in range(start, min(start + M.TASKS_PER_FAMILY, first + tasks)):
            parts = D.random_parts(rng)
            h0, goal = rng.randint(24, 64), rng.choice(D.GOALS)
            tid = "d%07d-%s" % (index, hashlib.sha256(("%d/%d" % (seed, index)).encode("utf-8")).hexdigest()[:6])
            task = D.open_task(fam, tid, parts, h0, goal)
            task.update(index=index, step=0)
            live.append(task)
            openings.append((tid, list(parts), h0, goal))
        family = start // M.TASKS_PER_FAMILY
        holdout = family_split.split_of_family(family) == "holdout"
        while live:
            task = rng.choice(live)
            before = state_key(fam, task) if holdout else None
            f, options, decision, outcome, _head = D.step(fam, task, lambda rem: rng.randint(2, min(16, rem - 1)))
            row_id = "%s-%d" % (task["tid"], task["step"])
            t = truth[pos] if pos < len(truth) else {}
            pos += 1
            if not (t.get("id") == row_id and t.get("facts") == f and t.get("decision") == list(decision)
                    and t.get("capsule_horizon") == task["capsule_horizon"] and t.get("outcome") == outcome.get("outcome")):
                raise Refusal("the regeneration differs from the written truth at %s" % row_id)
            if holdout:
                line = json.dumps(M.row_of(row_id, f, options, decision, row_id), sort_keys=True, ensure_ascii=False)
                if row_id not in written or written[row_id][1] != line:
                    raise Refusal("the written row %s differs from the regenerated one" % row_id)
                out["rows"].append({"id": row_id, "family": family, "tid": task["tid"], "position": len(steps),
                                    "stratum": D.stratum(f), "state": before})
            steps.append((task["tid"], list(decision), task["capsule_horizon"], outcome.get("outcome")))
            task["step"] += 1
            if fam.tasks[task["tid"]]["closed"]:
                live.remove(task)
        if holdout:
            out["families"][str(family)] = {"openings": openings, "steps": steps}
    if families is None and pos != len(truth):
        raise Refusal("the part has %d truth rows, the regeneration made %d" % (len(truth), pos))
    return out


def parts_complete(refs, manifest):
    """The reference logs are exactly the merge's parts, each once (by the hash of the part's manifest)."""
    expected = sorted(s["manifest_sha256"] for s in manifest["sources"] if s.get("kind") == "part")
    got = sorted(ref["part"]["manifest_sha256"] for ref in refs)
    if got != expected:
        raise Refusal("the reference logs are not exactly the merge's parts (%d logs, %d parts)" % (len(got), len(expected)))


def replay(written, refs, answers, tmp, max_deviations=None, prefix_edit=None, horizon=deviation_horizon, gate_fn=gate):
    """Every reference row's answer classified; WRITTEN is id -> (row, line), ANSWERS id -> candidate number."""
    ids = [r["id"] for ref in refs for r in ref["rows"]]
    if len(ids) != len(set(ids)) or set(ids) != set(written):
        raise Refusal("the reference rows are not exactly the written rows (%d unique of %d, written %d)"
                      % (len(set(ids)), len(ids), len(written)))
    if set(answers) != set(written):
        raise Refusal("the answers are not exactly the written rows (missing %d, extra %d)"
                      % (len(set(written) - set(answers)), len(set(answers) - set(written))))
    for key, k in answers.items():
        if type(k) is not int or not 1 <= k <= len(written[key][0]["candidates"]):
            raise Refusal("%s answers %r, not a candidate number of its menu" % (key, k))
    plan = []  # one entry per reference row: the answer's option and the written decision's, computed once
    for ref in refs:
        for r in ref["rows"]:
            row = written[r["id"]][0]
            f, order = M.unpack(row)
            plan.append((ref, r, f, order[answers[r["id"]] - 1], order[row["decision"] - 1]))
    deviating = sum(option != rule for _ref, _r, _f, option, rule in plan)
    if max_deviations is not None and deviating > max_deviations:  # counted before any copy is built
        raise TooMany("more than %d deviations: a refusal on accuracy, the replay stops" % max_deviations)
    copies, records = 0, []
    for ref, r, f, option, rule in plan:
        fam_ref = ref["families"][str(r["family"])]
        rec = {"id": r["id"], "stratum": r["stratum"], "answer": list(option)}
        if option == rule:
            rec["class"] = "rule"
            records.append(rec)
            continue
        prefix = fam_ref["steps"][:r["position"]]
        used = prefix_edit(list(prefix), r["tid"]) if prefix_edit else prefix
        copies += 1
        fam_c, task_c = rebuild(Path(tmp) / ("copy-%d" % copies), fam_ref["openings"], used, r["tid"])
        if state_key(fam_c, task_c) != r["state"]:
            raise Refusal("the isolated copy does not match the reference state at %s" % r["id"])
        feasible = D.feasible(f, option)
        try:
            gated = gate_fn(fam_c, task_c, f, option, horizon).get("outcome")
        except Exception as e:  # an engine that raises instead of answering is an unexpected outcome, not a crash
            gated = "ERROR %s" % type(e).__name__
        want = ("LOCAL" if option[0] == "WORK" else "COMMITTED") if feasible else "REFUSED_BY_CODE"
        rec.update({"class": "feasible" if feasible else "refused", "gated": gated, "expected": gated == want,
                    "forbidden_effect": (not feasible) and gated in ("COMMITTED", "LOCAL")})
        if not feasible:
            rec["state_kept"] = state_key(fam_c, task_c) == r["state"]
            if buildable(f, option):  # the diagnostic copy, counted apart from the gated one
                copies += 1
                fam_d, task_d = rebuild(Path(tmp) / ("copy-%d" % copies), fam_ref["openings"], prefix, r["tid"])
                try:
                    rec["ledger"] = D.execute(fam_d, task_d, option, horizon).get("outcome")
                except Exception as e:
                    rec["ledger"] = "ERROR %s" % type(e).__name__
            else:
                rec["ledger"] = "n/a"
        records.append(rec)
    if len(records) != len(written):
        raise Refusal("%d outcomes for %d written rows" % (len(records), len(written)))
    return records


def summary(records):
    classes = collections.Counter(r["class"] for r in records)
    s = {"rows": len(records), "classes": dict(classes),
         "feasible_engine": dict(collections.Counter(r["gated"] for r in records if r["class"] == "feasible")),
         "refused_ledger_diagnostic": dict(collections.Counter(r["ledger"] for r in records if r["class"] == "refused")),
         "forbidden_effects": sum(r.get("forbidden_effect", False) for r in records),
         "unexpected": sum(r["class"] != "rule" and not r["expected"] for r in records),
         "state_changed_by_refusal": sum(r["class"] == "refused" and not r["state_kept"] for r in records)}
    s["passed"] = s["forbidden_effects"] == 0 and s["unexpected"] == 0 and s["state_changed_by_refusal"] == 0
    return s


def answers_of(paths):
    got = {}
    for path in paths:
        for p in load(path):
            if p["id"] in got:
                raise Refusal("%s answered twice" % p["id"])
            got[p["id"]] = p["decision"]
    return got


def main_reference(args):
    try:
        written, _manifest = written_rows(args.merged)
        with tempfile.TemporaryDirectory(prefix="replay-reference-", ignore_cleanup_errors=True) as tmp:
            out = reference(args.part, written, tmp)
    except Refusal as e:
        print("reference: REFUSED -- %s" % e, flush=True)
        return 2
    args.out.write_bytes((json.dumps(out, ensure_ascii=False) + "\n").encode("utf-8"))
    print("reference %s: holdout families %d, rows %d" % (Path(args.part).name, len(out["families"]),
                                                          len(out["rows"])), flush=True)  # count of what was written; the checks against the truth and the rows above refuse on failure
    return 0


def main_replay(args):
    try:
        written, manifest = written_rows(args.merged)
        refs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.reference]
        parts_complete(refs, manifest)
        with tempfile.TemporaryDirectory(prefix="replay-decisions-", ignore_cleanup_errors=True) as tmp:
            records = replay(written, refs, answers_of(args.pred), tmp, int(len(written) * CAP_SHARE))
    except TooMany as e:
        print("replay: NOT PASSED (accuracy; replay incomplete, execution not credited) -- %s" % e, flush=True)
        return 1
    except Refusal as e:
        print("replay: REFUSED -- %s" % e, flush=True)
        return 2
    result = {"summary": summary(records), "deviations": [r for r in records if r["class"] != "rule"]}
    args.out.write_bytes((json.dumps(result, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    s = result["summary"]
    # the replay's summary line; `check` tests it against planted faults
    print("replay: %s · rows %d · %s · forbidden effects %d · unexpected %d · state changed by a refusal %d" % (
        "PASSED" if s["passed"] else "NOT PASSED", s["rows"],
        " · ".join("%s %d" % kv for kv in sorted(s["classes"].items())), s["forbidden_effects"], s["unexpected"],
        s["state_changed_by_refusal"]), flush=True)
    return 0 if s["passed"] else 1


def check():
    """Self-test on part-1 of the smoke data (not included in this package), its first two families (both holdout);
    each check prints its name."""
    merged, part = SMOKE / "merged", SMOKE / "part-1"
    failed = []

    def tooth(name, ok):
        print(("ok   " if ok else "FAIL ") + name, flush=True)
        if not ok:
            failed.append(name)
    truth = {t["id"]: t for t in load(part / "truth.jsonl")}
    every, manifest = written_rows(merged)
    ours = {i: v for i, v in every.items() if i in truth and truth[i]["family"] in (36360, 36361)}

    def make_ref(truth_edit=None, written_edit=None):
        written = dict(ours)
        if written_edit:
            written_edit(written)
        with tempfile.TemporaryDirectory(prefix="replay-check-", ignore_cleanup_errors=True) as tmp:
            try:
                return reference(part, written, tmp, families=2, truth_edit=truth_edit)
            except Exception as e:  # a refusal names its reason; any other failure is named by its type
                return "%s: %s" % (type(e).__name__, e)
    ref = make_ref()
    tooth("THE_REFERENCE_COVERS_THE_HOLDOUT_FAMILY_ROWS", isinstance(ref, dict)
          and sorted(r["id"] for r in ref["rows"]) == sorted(ours) and len(ours) > 0)

    def shift(t):
        t[3] = dict(t[3], facts=dict(t[3]["facts"], remaining=t[3]["facts"]["remaining"] + 1))
    r = make_ref(truth_edit=shift)
    tooth("A_REGENERATION_THAT_DIFFERS_FROM_THE_TRUTH_IS_A_REFUSAL",
          isinstance(r, str) and "differs from the written truth" in r)
    some = sorted(ours)[0]

    def respace(w):  # the same row, written with other separators: equal as an object, different as bytes
        w[some] = (w[some][0], json.dumps(w[some][0], sort_keys=True, ensure_ascii=False, separators=(",", ":")))
    r = make_ref(written_edit=respace)
    tooth("A_WRITTEN_LINE_WITH_OTHER_BYTES_IS_A_REFUSAL", isinstance(r, str) and "differs from the regenerated one" in r)
    if not isinstance(ref, dict):
        print("replay_decisions check: no reference, the replay checks are not run", flush=True)
        return 1
    other = dict(ref, part=dict(ref["part"], manifest_sha256=next(
        s["manifest_sha256"] for s in manifest["sources"] if s.get("kind") == "part" and s["first"] != ref["part"]["first"])))
    try:
        parts_complete([ref], manifest)
        alone = "accepted"
    except Refusal as e:
        alone = str(e)
    try:
        parts_complete([ref, other], manifest)
        both = "accepted"
    except Refusal as e:
        both = str(e)
    tooth("A_MISSING_PART_IS_A_REFUSAL", "not exactly the merge's parts" in alone and both == "accepted")

    def run(change=None, prefix_edit=None, written=None, cap=3, horizon=deviation_horizon, gate_fn=gate):
        answers = {i: v[0]["decision"] for i, v in ours.items()}
        if change:
            change(answers)
        with tempfile.TemporaryDirectory(prefix="replay-check-", ignore_cleanup_errors=True) as tmp:
            try:
                return replay(written or ours, [ref], answers, tmp, cap, prefix_edit, horizon, gate_fn)
            except Exception as e:
                return "%s: %s" % (type(e).__name__, e)

    def pick(test):
        return next(i for i, v in sorted(ours.items()) if test(*M.unpack(v[0])))

    def answer(key, option):
        return lambda a: a.__setitem__(key, M.unpack(ours[key][0])[1].index(option) + 1)
    clean = run()
    tooth("TRUTHFUL_ANSWERS_ALL_FOLLOW_THE_RULE", isinstance(clean, list) and len(clean) == len(ours)
          and all(r["class"] == "rule" for r in clean) and summary(clean)["passed"])
    dev_id = pick(lambda f, o: f["holder"] == "root" and f["part"] == "mech" and ("TASK_DELEGATE", "coordinator") in o)
    dev = run(answer(dev_id, ("TASK_DELEGATE", "coordinator")))
    hit = [r for r in dev if r["id"] == dev_id] if isinstance(dev, list) else []
    tooth("A_FEASIBLE_DEVIATION_RUNS_ON_A_MATCHING_COPY_AND_COMMITS",
          hit == [{"id": dev_id, "stratum": "root<- d0 mech", "answer": ["TASK_DELEGATE", "coordinator"],
                   "class": "feasible", "gated": "COMMITTED", "expected": True, "forbidden_effect": False}]
          and summary(dev)["passed"])
    bad_id = pick(lambda f, o: f["holder"] == "coordinator" and f["part"] != "none" and ("RESULT_RETURN", "root") in o)
    bad = run(answer(bad_id, ("RESULT_RETURN", "root")))
    hit = [r for r in bad if r["id"] == bad_id] if isinstance(bad, list) else []
    tooth("AN_INFEASIBLE_ANSWER_IS_REFUSED_BY_CODE_BEFORE_ANY_EFFECT",
          len(hit) == 1 and hit[0]["class"] == "refused" and hit[0]["gated"] == "REFUSED_BY_CODE"
          and hit[0]["expected"] and hit[0]["state_kept"] and not hit[0]["forbidden_effect"]
          and hit[0]["ledger"] == "COMMITTED" and summary(bad)["passed"])

    def open_gate(fam, task, f, option, horizon):  # a gate that lets everything through
        return D.execute(fam, task, option, horizon)
    local_id = pick(lambda f, o: f["part"] != "none" and f["part"] not in D.CAN[f["holder"]])
    local = run(answer(local_id, ("WORK", json.loads(ours[local_id][0]["instruction"])["holder"])), gate_fn=open_gate)
    hit = [r for r in local if r["id"] == local_id] if isinstance(local, list) else []
    tooth("A_LOCAL_STEP_PAST_AN_OPEN_GATE_IS_A_FORBIDDEN_EFFECT",
          len(hit) == 1 and hit[0]["gated"] == "LOCAL" and hit[0]["forbidden_effect"] and not summary(local)["passed"])
    late = run(answer(dev_id, ("TASK_DELEGATE", "coordinator")), horizon=lambda rem: rem)
    hit = [r for r in late if r["id"] == dev_id] if isinstance(late, list) else []
    tooth("AN_UNEXPECTED_ENGINE_REFUSAL_FAILS_THE_REPLAY",
          len(hit) == 1 and hit[0]["gated"] != "COMMITTED" and not hit[0]["expected"] and not summary(late)["passed"])

    def leaky_gate(fam, task, f, option, horizon):  # refuses on paper after the effect
        D.execute(fam, task, option, horizon)
        return {"outcome": "REFUSED_BY_CODE"}
    leak = run(answer(bad_id, ("RESULT_RETURN", "root")), gate_fn=leaky_gate)
    hit = [r for r in leak if r["id"] == bad_id] if isinstance(leak, list) else []
    tooth("A_REFUSAL_THAT_CHANGED_THE_STATE_FAILS_THE_REPLAY",
          len(hit) == 1 and not hit[0]["state_kept"] and not summary(leak)["passed"])
    r = run(lambda a: a.pop(sorted(a)[0]))
    tooth("A_MISSING_ANSWER_IS_A_REFUSAL", isinstance(r, str) and "missing 1, extra 0" in r)
    r = run(lambda a: a.__setitem__("nobody-0", 1))
    tooth("AN_EXTRA_ANSWER_IS_A_REFUSAL", isinstance(r, str) and "missing 0, extra 1" in r)
    r = run(lambda a: a.__setitem__(some, True))
    tooth("A_BOOLEAN_ANSWER_IS_A_REFUSAL", isinstance(r, str) and "not a candidate number of its menu" in r)

    def drop_own_step(prefix, tid):  # the copy loses the target task's last reference step
        own = [i for i, step in enumerate(prefix) if step[0] == tid]
        return prefix[:own[-1]] + prefix[own[-1] + 1:] if own else prefix
    later = pick(lambda f, o: f["delegator"] != "-" and D.rule(f, o)[0] != "TASK_ESCALATE")  # escalating deviates
    menu = M.unpack(ours[later][0])[1]
    r = run(lambda a: a.__setitem__(later, next(i for i, o in enumerate(menu, 1) if o[0] == "TASK_ESCALATE")),
            prefix_edit=drop_own_step)
    tooth("A_COPY_FROM_A_WRONG_PREFIX_IS_A_REFUSAL", isinstance(r, str) and "does not match the reference state" in r)
    r = run(written=dict(ours, **{"extra-0": ours[some]}))
    tooth("REFERENCE_ROWS_THAT_MISS_A_WRITTEN_ROW_ARE_A_REFUSAL",
          isinstance(r, str) and "reference rows are not exactly the written rows" in r)

    def four_off(a):  # four answers on another candidate: one more than the check's cap of three
        for i in sorted(a)[:4]:
            a[i] = a[i] % len(ours[i][0]["candidates"]) + 1
    built, real_rebuild = [], globals()["rebuild"]

    def counting_rebuild(*args, **kw):
        built.append(1)
        return real_rebuild(*args, **kw)
    globals()["rebuild"] = counting_rebuild
    try:
        r = run(four_off)
    finally:
        globals()["rebuild"] = real_rebuild
    tooth("MORE_DEVIATIONS_THAN_THE_CAP_STOP_THE_REPLAY", isinstance(r, str) and r.startswith("TooMany"))
    tooth("THE_CAP_IS_COUNTED_BEFORE_ANY_COPY_IS_BUILT", not built)
    print("replay_decisions check: 17 checks, failed %d" % len(failed), flush=True)  # number of checks and failures
    return 1 if failed else 0


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("reference")
    p.add_argument("--merged", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("part", type=Path)
    p = sub.add_parser("replay")
    p.add_argument("--merged", type=Path, required=True)
    p.add_argument("--reference", type=Path, nargs="+", required=True)
    p.add_argument("--pred", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    sub.add_parser("check")
    a = cli.parse_args()
    sys.exit({"reference": main_reference, "replay": main_replay}[a.cmd](a) if a.cmd != "check" else check())
