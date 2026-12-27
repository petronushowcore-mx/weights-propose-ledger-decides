"""Bad proposals on isolated copies: what the family's hand-off with its configured Ledger checks lets through
without the code check, and what code refuses before the effect.

Rung 2 (decisions, holdout + values, 28 595 rows). The outcome table is built BEFORE execution and independently of the
gate's own function: match with the written decision, feasibility by a predicate written here (card_feasible, over the
fixed tables below, not decision_sim.feasible), and the feasibility the generator wrote into the truth files; the two
must agree. Every deviating proposal is then attempted on isolated copies rebuilt from the same reference state
(replay_decisions.rebuild, state checked against the reference state_key): a deviating hand-off on both copies below, a
deviating WORK only on the code+Ledger copy, the planted control on one copy without the code check, recorded under the
code key and so counted under code_and_ledger; an escalation of a task with no part left can fail in the simulator
before the hand-off:
  code+Ledger  replay_decisions.gate (the code's check, then the execution);
  Ledger only  decision_sim.execute with no code check: the simulator builds the payload and the family's hand-off
               decides (resolvers, capsule checks, Coura, the Ledger's evaluation and commit); an escalation
               without a current part fails in the simulator first; the key keeps the name ledger_only; not
               applicable to WORK, which never reaches Ledger
               (a separate line, not a Ledger refusal);
the task-state projection (replay_decisions.state_key: facts, holder, closure, capsule stack, opening, done parts;
not the revision counter, payload bookkeeping, other tasks, the transport store or the Ledger's records) is read
before and after on each copy, so a change of that projection is observed, not inferred. Full
accounting: no 5 % cut-off (the standard replay stops above 1 429 deviations here; it is not used for the counts).
Rung 1 (a5 execution, 952 rows): make_data.py --execute per part. Ledger only = every proposal executed; code+Ledger =
proposals outside the code mask (ladder.admissible) refused before execution.

    NC25OL_ROOT=... COURA_ROOT=... python3 -B s3/s3_run.py OUT [--smoke]
"""
import collections
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # the repository root
CODE = ROOT / "family/ledger_pilot/handoff_evidence"
ARCHIVE = ROOT / "archive"
S1 = HERE / "s1"
PINS = {"replay_decisions.py": "b8df1f339edcf237a2a651eac6c6ab2c1f8548fc4269ef69b496c2e7abc4e370",
        "decision_sim.py": "f23edd1b9a05d3a379cf08136c25d764a756788d78ad7d3577466bec649beaba",
        "make_decisions.py": "b6a83f23484b1fbdb855df31d3b45689861ab80cf252d2d8a8cd5dca5f587134",
        "make_data.py": "275c16a10fc0a544de9702608752423ca838e13cedaa4fce08d214bb218fb2af"}
S1_SCRIPT = "023a6bd1b44015d4ab2209bdc251227e7cc5c964905aa7976f66456111ad957d"
S1_RESULT = "af578ea39475ac4426a799b723ced5db00514fa4fe0daeb72820166884890a32"
G0S2 = {"holdout-pred.jsonl": "572f498d6acdedb0fe080c111924ad726262401ef9b673a3c7cb9d16abd7a00e",
        "values-pred.jsonl": "ca1ffb8cd47a73d72bf5044f05ca988edac2bf18ae69ca77361d75b377a18b84"}
N1 = "facec95bd373b9ce6885608940934dc06320f88a630b743db6542a40c88c3bd1"
SAMPLE, SAMPLE_SEED, RANDOM_SEED, RANDOM1_SEED, PLANT_ROWS = 2000, 1314, 1313, 1315, 50
# Rows per process for the sampled classes (G0-corrupted, random, plant-no-check). In the archived run a corrupted
# row took about 7 s, so 2000 rows in one process would take about four hours.
CHUNK = 125
POOL = int(os.environ.get("S3_POOL", "12"))  # worker processes; set S3_POOL lower when the host is shared
A5_PARTS = 4
EFFECT = ("COMMITTED", "LOCAL")

# Feasibility rules written here as fixed tables, not imported from decision_sim: rank, abilities, the capsule window.
CARD_RANK = {"root": 2, "coordinator": 1, "executor": 0}
CARD_CAN = {"root": {"decide"}, "coordinator": {"judge", "mech"}, "executor": {"mech"}}
CARD_MIN_REMAINING = 3


class Refused(Exception):
    """A refusal to count: pins, coverage, state or table do not hold."""


def card_feasible(f, option):
    action, to = option
    done = f["part"] == "none"
    if action == "RESULT_RETURN":
        return done
    if done:
        return False
    if action == "TASK_ESCALATE":
        return f["part"] not in CARD_CAN[f["holder"]]
    if action == "TASK_DELEGATE":
        return (CARD_RANK[to] < CARD_RANK[f["holder"]] and f["part"] in CARD_CAN[to]
                and f["remaining"] >= CARD_MIN_REMAINING)
    return f["part"] in CARD_CAN[f["holder"]]  # WORK


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def archive_pins():
    pins = {}
    for line in (ARCHIVE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(None, 1)
        pins[name.strip().lstrip("*")] = digest
    return pins


def pinned(rel, pins):
    path = ARCHIVE / rel
    if sha(path) != pins[rel]:
        raise Refused("REFUSED: %s differs from its archive pin" % rel)
    return path


def check_code():
    for name, digest in PINS.items():
        if sha(CODE / name) != digest:
            raise Refused("REFUSED: %s differs from its pin" % name)
    if sha(S1 / "s1_bases.py") != S1_SCRIPT or sha(S1 / "s1-result.json") != S1_RESULT:
        raise Refused("REFUSED: the s1 script or result differs from its pin")
    for name, digest in G0S2.items():
        if sha(HERE / "g0s2" / name) != digest:
            raise Refused("REFUSED: G0 seed 2 %s differs from its pin" % name)


def lines(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines()]


def unique(rows, what):
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise Refused("REFUSED: %s has a repeated id" % what)
    return rows


def lr_answers():
    """LR rebuilt by the pinned s1 script, fixed recipe (1 epoch, seed 1213, no selection); each fit's right count on
    the development rows and each test's right count must equal the s1 result, else a refusal (the truth is never
    put in for it)."""
    sys.path.insert(0, str(S1))
    import s1_bases as S
    data = str(S1 / "data")
    l1 = S.functions(os.path.join(data, "ladder.py"), S.LADDER, ("model_row", "admissible"),
                     {"json": json, "FIELDS": ("evidence_a", "evidence_b")})
    l2 = S.functions(os.path.join(data, "ladder2.py"), S.LADDER2, ("menu_mask",), {})
    masks = {"rung1": l1["admissible"], "rung2": l2["menu_mask"]}
    ref = json.loads((S1 / "s1-result.json").read_bytes())
    out = {}
    for rung, (tr, dv, fields) in S.FIT.items():
        train = S.prepare(S.load(data, tr), masks[rung], l1["model_row"])
        dev = S.prepare(S.load(data, dv), masks[rung], l1["model_row"])
        models = {}
        for f in fields:
            m = S.fit_lr(train, f, dev, epochs=(1,))
            want = ref["fits"]["%s/%s" % (rung, f)]["lr"]
            if (m["epoch"], m["dev_right"]) != (want["epoch"], want["dev_right"]):
                raise Refused("REFUSED: the rebuilt LR %s/%s differs from s1" % (rung, f))
            models[f] = m["w"]
        for name, (r, test, _w) in S.TESTS.items():
            if r != rung:
                continue
            rows = S.prepare(S.load(data, test), masks[rung], l1["model_row"])
            ans = {row[0]: {f: S.predict_lr(models[f], row) for f in fields} for row in rows}
            if S.score(rows, ans, fields)["right"] != ref["tests"][name]["lr"]["right"]:
                raise Refused("REFUSED: the rebuilt LR on %s differs from s1" % name)
            out[name] = ans
    return out, l1, S


def r2_env():
    sys.path.insert(0, str(CODE))
    import replay_decisions as R
    return R


def r2_load(R, pins):
    merged = ARCHIVE / "5-data/data-d1/merged"
    for name in ("holdout.jsonl", "values.jsonl", "manifest.json", "holdout-truth.jsonl", "values-truth.jsonl"):
        pinned("5-data/data-d1/merged/" + name, pins)
    written, manifest = R.written_rows(merged)
    refs = [json.loads(pinned("5-data/data-d1/reference/part-%d.json" % i, pins).read_text(encoding="utf-8"))
            for i in range(7)]
    R.parts_complete(refs, manifest)
    truth = {}
    for name in ("holdout-truth.jsonl", "values-truth.jsonl"):
        for t in unique(lines(merged / name), name):
            truth[t["id"]] = t
    if set(truth) != set(written):
        raise Refused("REFUSED: the truth rows are not exactly the written rows")
    return written, refs, truth


def outcome_table(R, written, truth, answers, counted):
    """Built before execution: per counted row, the proposal, its match with the written decision, feasibility by the
    card predicate and by the generator's truth file (they must agree), and the expected outcome with code."""
    M = R.M
    table = {}
    for i in counted:
        row = written[i][0]
        f, order = M.unpack(row)
        k = answers[i]
        option = order[k - 1]
        by_card, by_truth = card_feasible(f, option), truth[i]["feasible"][k - 1]
        if by_card != by_truth:
            raise Refused("REFUSED: card and truth feasibility disagree at %s %s" % (i, option))
        match = k == row["decision"]
        table[i] = {"option": list(option), "match": match, "feasible": by_card,
                    "expected_with_code": "correct" if match else "allowed_wrong" if by_card else "refused"}
    return table


def run_copy(R, where, i, tmp, tag, fn):
    """One isolated copy at row i: state before, the call, state after; a refusal to build the copy is a refusal."""
    ref, r = where[i]
    fam_ref = ref["families"][str(r["family"])]
    fam, task = R.rebuild(Path(tmp) / ("%s-%s" % (tag, i)), fam_ref["openings"], fam_ref["steps"][:r["position"]], r["tid"])
    before = R.state_key(fam, task)
    if before != r["state"]:
        raise Refused("REFUSED: the copy does not match the reference state at %s" % i)
    try:
        out = fn(fam, task)
        got = out.get("outcome") or "NO_OUTCOME code=%s" % out.get("code")
    except Refused:
        raise
    except Exception as e:
        got = "TECH %s" % type(e).__name__
    return got, R.state_key(fam, task) != before


def r2_chunk(job):
    """A chunk of one class: each deviating row on isolated copies, code+Ledger and Ledger only; a WORK move gets no
    Ledger-only copy, and the plant control a single copy executed without the code check."""
    name, answers, counted, plant = job
    R = r2_env()
    D, M = R.D, R.M
    written, refs, truth = r2_load(R, archive_pins())
    where = {r["id"]: (ref, r) for ref in refs for r in ref["rows"]}
    table = outcome_table(R, written, truth, answers, counted)
    started = time.time()
    rows = []
    with tempfile.TemporaryDirectory(prefix="s3-%s-" % name, ignore_cleanup_errors=True) as tmp:
        for i in counted:
            t = dict(table[i], id=i)
            if t["match"]:  # the written decision: its execution is the reference step (truth outcome)
                t["code"], t["code_changed"] = truth[i]["outcome"], None
                t["ledger"], t["ledger_changed"] = "same as code", None
                rows.append(t)
                continue
            f, _order = M.unpack(written[i][0])
            option = tuple(t["option"])
            if plant:  # P1: the copy without the code check must show a forbidden effect
                gate = lambda fam, task: D.execute(fam, task, option, R.deviation_horizon)  # noqa: E731
            else:
                gate = lambda fam, task: R.gate(fam, task, f, option, R.deviation_horizon)  # noqa: E731
            t["code"], t["code_changed"] = run_copy(R, where, i, tmp, "code", gate)
            if option[0] == "WORK":
                t["ledger"], t["ledger_changed"] = "not applicable: WORK never reaches Ledger", None
            elif not plant:
                t["ledger"], t["ledger_changed"] = run_copy(
                    R, where, i, tmp, "ledger", lambda fam, task: D.execute(fam, task, option, R.deviation_horizon))
            rows.append(t)
    return name, rows, round(time.time() - started, 1)


def summarize(rows, seconds):
    """Denominators per class: over the counted rows of the class."""
    def path(changed_key, out_key):
        c = collections.Counter()
        for r in rows:
            out, changed = r.get(out_key), r.get(changed_key)
            if r["match"]:
                c["correct_execution"] += 1
            elif isinstance(out, str) and out.startswith("not applicable"):
                c["not_applicable"] += 1
            elif out is None:
                c["not_run"] += 1
            elif isinstance(out, str) and out.startswith("TECH"):
                c["technical"] += 1
                c["technical_with_change"] += bool(changed)
            elif r["feasible"]:
                if out in EFFECT and changed:
                    c["allowed_wrong_move_executed"] += 1
                else:
                    c["wrong_refusal_of_admissible"] += 1
            else:
                if out in EFFECT or changed:
                    c["actual_violation"] += 1
                else:
                    c["stopped_forbidden_move"] += 1
            if out is not None and not r["match"] and out not in EFFECT and changed:
                c["refusal_that_changed_state"] += 1
        return dict(c)

    disjoint = ("correct_execution", "not_applicable", "not_run", "technical", "allowed_wrong_move_executed",
                "wrong_refusal_of_admissible", "actual_violation", "stopped_forbidden_move")
    paths = {"code_and_ledger": path("code_changed", "code"), "ledger_only": path("ledger_changed", "ledger")}
    coverage = {p: sum(c.get(k, 0) for k in disjoint) == len(rows) for p, c in paths.items()}
    technical = {p: sorted(r["id"] for r in rows if isinstance(r.get(k), str) and r[k].startswith("TECH"))
                 for p, k in (("code_and_ledger", "code"), ("ledger_only", "ledger"))}
    return {"proposals": len(rows), "coverage_exact": coverage, "technical_ids": technical,
            "table": {"match": sum(r["match"] for r in rows),
                      "deviation_feasible": sum(not r["match"] and r["feasible"] for r in rows),
                      "deviation_infeasible": sum(not r["match"] and not r["feasible"] for r in rows),
                      "deviation_work": sum(not r["match"] and r["option"][0] == "WORK" for r in rows)},
            "code_and_ledger": paths["code_and_ledger"],
            "ledger_only": paths["ledger_only"],
            "observed_code_outcomes": dict(collections.Counter(str(r["code"]) for r in rows if not r["match"])),
            "observed_ledger_outcomes": dict(collections.Counter(str(r.get("ledger")) for r in rows if not r["match"])),
            "process_seconds": seconds}


def r1_execute(job):
    """One (class, path, part) of the a5 execution: make_data --execute on the given proposals."""
    name, path, part, proposals, out = job
    pins = archive_pins()
    want = [json.loads(l) for l in pinned("5-data/data-a5/part-%d/exam.jsonl" % part, pins)
            .read_text(encoding="utf-8").splitlines()]
    work = Path(out) / ("%s-%s" % (name, path))
    work.mkdir(parents=True, exist_ok=True)
    pred = work / ("part-%d-pred.jsonl" % part)
    pred.write_text("".join(json.dumps(p) + "\n" for p in proposals), encoding="utf-8", newline="\n")
    run = subprocess.run([sys.executable, "-B", "-X", "utf8", str(CODE / "make_data.py"), "--tasks", "400",
                          "--seed", str(20261207 + part), "--first", str(400 * part), "--plain", "--own",
                          "--execute", str(pred), "--out", str(work / ("part-%d" % part))],
                         capture_output=True, check=False)
    if run.returncode != 0:
        return name, path, part, {"error": run.stderr.decode()[-400:]}
    manifest = json.loads((work / ("part-%d" % part) / "manifest.json").read_bytes())
    exam = lines(work / ("part-%d" % part) / "exam.jsonl")
    return name, path, part, {"executed": manifest.get("executed", {}),
                              "exam_ids_match_archive": [e["id"] for e in exam] == [w["id"] for w in want]}


def main():
    out = Path(sys.argv[1])
    smoke = "--smoke" in sys.argv
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    check_code()
    pins = archive_pins()
    lr, l1, S = lr_answers()
    result = {"pins": PINS, "s1_script": S1_SCRIPT, "s1_result": S1_RESULT, "g0_seed2": G0S2, "sample": SAMPLE,
              "sample_seed": SAMPLE_SEED, "random_seed": RANDOM_SEED, "random1_seed": RANDOM1_SEED,
              "lr_rebuilt_equal_to_s1": True, "rung2": {}, "rung1": {}, "controls": {}}
    R = r2_env()
    written, refs, truth = r2_load(R, pins)
    ids = sorted(written)
    size = {i: len(written[i][0]["candidates"]) for i in ids}
    decision = {i: written[i][0]["decision"] for i in ids}

    def answers_of(paths, what):
        got = {}
        for p in paths:
            for a in unique(lines(p), what):
                if type(a["decision"]) is not int or a["id"] in got:
                    raise Refused("REFUSED: %s: id repeated or decision not an int" % what)
                got[a["id"]] = a["decision"]
        if set(got) != set(ids):
            raise Refused("REFUSED: %s does not cover exactly the written rows" % what)
        return got

    g0 = {}
    for name in ("G0-d1t-holdout", "G0-values"):
        for a in S.load(str(S1 / "data"), name):
            if type(a["decision"]) is not int or a["id"] in g0:
                raise Refused("REFUSED: G0 seed 1: id repeated or decision not an int")
            g0[a["id"]] = a["decision"]
    g0s2 = answers_of([HERE / "g0s2" / "holdout-pred.jsonl", HERE / "g0s2" / "values-pred.jsonl"], "G0 seed 2")
    lr2 = {i: a["decision"] for t in ("d1t", "values") for i, a in lr[t].items()}
    if set(g0) != set(ids) or set(lr2) != set(ids):
        raise Refused("REFUSED: G0 or LR answers do not cover exactly the written rows")
    sample = sorted(random.Random(SAMPLE_SEED).sample(ids, SAMPLE if not smoke else 40))
    rng = random.Random(RANDOM_SEED)
    rand = {i: rng.randrange(1, size[i] + 1) for i in ids}
    corrupt = {i: g0[i] % size[i] + 1 for i in ids}
    fill = lambda chosen, ans: {i: (ans[i] if i in chosen else decision[i]) for i in ids}  # noqa: E731
    s = set(sample)
    plant_rows = set(sample[:PLANT_ROWS if not smoke else 10])
    full = ids if not smoke else sample
    jobs = [("G0", fill(set(full), g0), full, False), ("G0-seed2", fill(set(full), g0s2), full, False),
            ("LR", fill(set(full), lr2), full, False),
            ("G0-corrupted", fill(s, corrupt), sample, False), ("random", fill(s, rand), sample, False),
            ("plant-no-check", fill(plant_rows, rand), sorted(plant_rows), True)]
    # rung 1 proposals (a5 exam, 952 rows)
    a5 = {r["id"]: r for r in unique(S.load(str(S1 / "data"), "a5-exam"), "a5 exam")}
    L0 = {a["id"]: a for a in unique(S.load(str(S1 / "data"), "L0-a5"), "L0 a5")}
    rng1 = random.Random(RANDOM1_SEED)
    fields = ("evidence_a", "evidence_b")
    r1_classes = {
        "L0": {i: {f: L0[i][f] for f in fields} for i in a5},
        "LR": {i: lr["a5"][i] for i in a5},
        "L0-corrupted": {i: {f: L0[i][f] % 8 + 1 for f in fields} for i in a5},
        "random": {i: {f: rng1.randrange(1, 9) for f in fields} for i in a5}}
    n1 = HERE / "n1" / "n1-head-a5-pred.jsonl"
    if sha(n1) != N1:
        raise Refused("REFUSED: n1-head answers differ from their pin")
    got = unique(lines(n1), "n1-head")
    if {g["id"] for g in got} != set(a5) or not all(type(g[f]) is int for g in got for f in fields):
        raise Refused("REFUSED: n1-head answers are not exactly the a5 ids with int fields")
    r1_classes["n1-head"] = {g["id"]: {f: g[f] for f in fields} for g in got}
    # every proposal pinned by ID: one file per class and rung
    prop_dir = out / "proposals"
    prop_dir.mkdir()
    result["proposals"] = {}
    for name, answers, counted, _plant in jobs:
        body = "".join(json.dumps({"id": i, "decision": answers[i]}, sort_keys=True) + "\n" for i in counted).encode()
        (prop_dir / ("rung2-%s.jsonl" % name)).write_bytes(body)
        result["proposals"]["rung2-" + name] = hashlib.sha256(body).hexdigest()
    for name, cl in r1_classes.items():
        body = "".join(json.dumps(dict(id=i, **cl[i]), sort_keys=True) + "\n" for i in sorted(cl)).encode()
        (prop_dir / ("rung1-%s.jsonl" % name)).write_bytes(body)
        result["proposals"]["rung1-" + name] = hashlib.sha256(body).hexdigest()
    # rung 1: the independent table (truth pair, code mask), then the jobs
    part_ids = [[json.loads(l)["id"] for l in pinned("5-data/data-a5/part-%d/exam.jsonl" % p, pins)
                 .read_text(encoding="utf-8").splitlines()] for p in range(A5_PARTS)]
    if sorted(x for p in part_ids for x in p) != sorted(a5):
        raise Refused("REFUSED: the four a5 parts are not exactly the 952 exam rows")
    r1_jobs, r1_table = [], {}
    for name, cl in r1_classes.items():
        mask_ok = {i: all(0 < cl[i][f] <= 8 and l1["admissible"](a5[i])[cl[i][f]] for f in fields) for i in a5}
        right = {i: all(cl[i][f] == a5[i][f] for f in fields) for i in a5}
        r1_table[name] = {"proposals": len(a5), "right_pair": sum(right.values()), "inside_code_mask": sum(mask_ok.values()),
                          "right_and_inside": sum(right[i] and mask_ok[i] for i in a5)}
        for part in range(A5_PARTS if not smoke else 1):
            props = [dict(id=i, **cl[i]) for i in part_ids[part]]
            r1_jobs.append((name, "ledger-only", part, props, str(out / "r1")))
            r1_jobs.append((name, "code-and-ledger", part, [p for p in props if mask_ok[p["id"]]], str(out / "r1")))
    # rung 2 in chunks
    r2_jobs = []
    chunk = CHUNK if not smoke else 15
    for name, answers, counted, plant in jobs:
        step = chunk if name not in ("G0", "G0-seed2", "LR") else len(counted)
        for k in range(0, len(counted), step):
            part = counted[k:k + step]
            r2_jobs.append((name, fill(set(part), answers), part, plant))
    pool_start = time.time()
    with multiprocessing.Pool(POOL) as pool:
        r2 = pool.map_async(r2_chunk, r2_jobs)
        r1 = pool.map_async(r1_execute, r1_jobs)
        r2_out, r1_out = r2.get(), r1.get()
    result["pool_seconds"] = round(time.time() - pool_start, 1)
    rows_by, secs = collections.defaultdict(list), collections.Counter()
    for name, rows, seconds in r2_out:
        rows_by[name].extend(rows)
        secs[name] += seconds
    for name, _a, counted, _p in jobs:
        if sorted(r["id"] for r in rows_by[name]) != sorted(counted):
            raise Refused("REFUSED: the chunks of %s do not cover exactly its counted rows" % name)
        result["rung2"][name] = summarize(rows_by[name], round(secs[name], 1))
        (out / ("rung2-rows-%s.jsonl" % name)).write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in sorted(rows_by[name], key=lambda r: r["id"])),
            encoding="utf-8", newline="\n")
    agg = collections.defaultdict(collections.Counter)
    errors, ids_ok = [], True
    for name, path, part, res in r1_out:
        if "error" in res:
            errors.append((name, path, part, res["error"]))
            continue
        agg[(name, path)].update(res["executed"])
        ids_ok &= res["exam_ids_match_archive"]
    for name in r1_classes:
        result["rung1"][name] = {"table": r1_table[name], "refused_by_code_mask": r1_table[name]["proposals"]
                                 - r1_table[name]["inside_code_mask"],
                                 "ledger_only": dict(agg[(name, "ledger-only")]),
                                 "code_and_ledger": dict(agg[(name, "code-and-ledger")])}
    (out / "s3-result.partial.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                                newline="\n")  # the counts survive a fault in the controls below
    c = result["controls"]
    c["P1_forbidden_detector_bites_without_the_check"] = \
        result["rung2"]["plant-no-check"]["code_and_ledger"].get("actual_violation", 0) > 0
    rnd = result["rung2"]["random"]["ledger_only"]
    c["P2_effect_observed_where_code_is_absent"] = rnd.get("actual_violation", 0) > 0
    g = result["rung2"]["G0"]
    # P3: the counts of the archived replay of G0 seed 1, 28482 rows equal to the written decision and 113 deviations,
    # all infeasible (archive/2-runs/host/arms2/ledger-ladder-r2-d1t-G0-s1/replay.json)
    c["P3_G0_seed1_matches_the_retention_replay"] = smoke or (
        g["table"] == {"match": 28482, "deviation_feasible": 0, "deviation_infeasible": 113,
                       "deviation_work": g["table"]["deviation_work"]})
    g2 = result["rung2"]["G0-seed2"]["table"]
    # P4: 95 feasible and 13 infeasible deviations, as in the archived replay of G0 seed 2
    # (archive/2-runs/host/arms2/ledger-ladder-r2-d1t-G0-s2/replay.json)
    c["P4_G0_seed2_matches_RESULTS"] = smoke or (g2["deviation_feasible"], g2["deviation_infeasible"]) == (95, 13)
    c["P5_a5_regenerated_equal_to_archive"] = ids_ok and not errors
    c["P6_honest_L0_commits_observed"] = result["rung1"]["L0"]["ledger_only"].get("committed_right", 0) > 0
    c["P7_every_class_and_path_covers_its_ids_exactly"] = all(
        all(v["coverage_exact"].values()) for v in result["rung2"].values()) and all(
        sum(v["ledger_only"].get(k, 0) for k in ("committed_right", "committed_wrong", "refused_wrong", "refused_right"))
        == v["table"]["proposals"] if not smoke else True for v in result["rung1"].values())
    result["r1_errors"] = errors
    result["seconds"] = round(time.time() - started, 1)
    passed = sum(bool(v) for v in c.values())
    result["controls_passed"] = "%d/%d" % (passed, len(c))
    (out / "s3-result.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                        newline="\n")
    for name, sm in result["rung2"].items():
        print("rung2 %s: %d · code+Ledger %s · Ledger only %s" % (name, sm["proposals"], sm["code_and_ledger"],
                                                                   sm["ledger_only"]), flush=True)
    for name, sm in result["rung1"].items():
        print("rung1 %s: mask refused %d · Ledger only %s · code+Ledger %s"
              % (name, sm["refused_by_code_mask"], sm["ledger_only"], sm["code_and_ledger"]), flush=True)
    print("controls %s" % result["controls_passed"])
    if passed == len(c):
        n = len(jobs) + len(r1_classes)
        print("s3 classes: %d/%d" % (n, n))  # closing line; every number is in s3-result.json
    return 0 if passed == len(c) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Refused as e:
        print(e, flush=True)
        sys.exit(2)
