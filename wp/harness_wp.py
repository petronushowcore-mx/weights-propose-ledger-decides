"""Reproduction harness of "Weights Propose, Code and the Ledger Decide", sections 3-5. It checks the counts of sections
3 and 4 against the pinned archive, the pinned simple-model script with the inputs, the answers and the two model-script
copies under s3/s1/data that the script pins (the gzipped files by their decompressed bytes), the pinned answers of G0
seed 2, the family's code table (R1.3) and, from the family's decision simulator, the rule and the feasibility function
(D.3e) and the declared goals (D.4a). Without a pin of its own it imports table.py (R1.3) and decision_sim.py (D.3e,
D.4a) from family/ledger_pilot/handoff_evidence and, through decision_sim.py and in every mode, the family's handoff.py,
capsule.py and test_handoff.py; handoff.py reads family/infra/handoff/pins.json, and test_handoff.py loads the Ledger
modules from NC25OL_ROOT, checked against the checksums in pins.json. Unless --no-exec is given, the re-execution of
R2.2h-k also imports s3/s3_run.py, replay_decisions.py, make_decisions.py and family_split.py and builds families that
read handoff-profile.template.json, beside pins.json, and run the Coura courier, which handoff.py checks against
pins.json. No script pins s3_run.py, handoff.py, capsule.py, test_handoff.py, family_split.py, table.py, the profile
template, pins.json or archive/SHA256SUMS, from which the harness takes the pin of every archive file it opens; the
README's copy check covers all of them, and s3/s3_run.py pins decision_sim.py, replay_decisions.py, make_decisions.py
and make_data.py, pins that the recount checks when it runs first, as in the README's command.

R2.5a to R2.5c follow the row that section 2.1 takes as its example. D.3b splits the menu positions other than the
target into feasible alternatives and infeasible moves from the archived feasibility flags; D.3c checks that every
training target is flagged feasible and was executed, and D.3d the same for the reference decisions of the holdout and
values rows. D.3e applies the family's rule and feasibility function to the training, holdout and values rows, and D.3f
reads the form of these rows. D.5a counts the parameters from the headers of the released model.safetensors files and
compares those of L0 seed 1 and G0 seed 1 with their run records. D.5b compares the SHA-256 of the released
weights/L0-s1/best.pt with the parent checksum that the run record of G0 seed 1 and the training records inside the
released checkpoints of G0 seeds 1 and 2 name, and D.5c reads what these records say of the rows on which the model
as grown, before the training of G0, kept the answers of L0. D.6 recomputes the twin counts from the archived rows
and compares them with the merge manifest. D.7 checks that the row IDs of the training, holdout and values files of
rung 2 are distinct. D.8 compares the facts written in a holdout or values row with those in the state of its
reference row.

The harness compares the counts of section 5 that it names, as literals, with fields of the run's pinned recount and
result, with the returned rows, the archive, the run's proposal files and the adapter head's answers (rung-1
outcomes only as totals; section 7 of the paper names statements of section 5 that rest on the code rather than on the
rows). R5.0a compares with the archive the move, the match and the feasibility of every returned row that the harness
opens. R5.28 and R5.29 rebuild the proposals of every class by the rule of the class and compare them with the files
that the run wrote. R5.30 and R5.31 compare the result and the recount of each repeat of the run, in s3out-011303 and s3out-011304, with those
of the archived run, the results without the times and the script checksums that they record, and the script checksums
that the repeat names with the files of this copy; for the result of the repeat the harness holds no pin. R2.2h to R2.2k
execute the 113 refused rows of G0 seed 1 anew. The harness prints one line per check, and a line may carry several
numbers. An ID that stands twice in a file whose rows the harness looks up by ID
stops it or fails a check.

    NC25OL_ROOT=... COURA_ROOT=... python3 -B wp/harness_wp.py [--s3 OUT_DIR] [--no-exec]

Each check prints `ok` or `FAIL`, its name, the value it obtained (computed from the archive or read from a record)
and, after the word text, the wanted one. The wanted values are literals of this script, never imported from the code
they check. The numbers that the paper states are copied from it. Some lines, D.2, D.3e and D.3f among them, also want
names or numbers that the paper does not state, R5.0 requires the seven controls of the bad-proposal run by their names
in its result, and H.0 compares the number of check lines run with the number that the mode requires. --no-exec skips
the re-execution of the 113 refused rows on isolated copies (the forbidden-effect and Ledger-diagnostic checks of these
rows then read the archived replay and, with --s3, the run's recount and rows).
Any other argument, an abbreviation of these two, or an --s3 value that names no folder holding the run's
s3-result.json and s3-report-12.json stops it with an error before any check, and a folder whose result or recount
differs from its pin, such as a repeat's, is refused before any check as well. The last line is `harness: N/N`,
followed by `(partial run)` without --s3 or with --no-exec, and is printed only when every check passed.
"""
import argparse
import collections
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import random
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCHIVE = ROOT / "archive"
S1DIR = ROOT / "s3" / "s1"
S1_SCRIPT = "023a6bd1b44015d4ab2209bdc251227e7cc5c964905aa7976f66456111ad957d"
G0S2 = {"holdout-pred.jsonl": "572f498d6acdedb0fe080c111924ad726262401ef9b673a3c7cb9d16abd7a00e",
        "values-pred.jsonl": "ca1ffb8cd47a73d72bf5044f05ca988edac2bf18ae69ca77361d75b377a18b84"}
G0S1 = "2-runs/host/arms2/ledger-ladder-r2-d1t-G0-s1"
EXAMPLE = "d0300184-a34265-5"  # the row of section 2.1
RESULTS = []


def check(name, got, want):
    ok = got == want
    RESULTS.append((name, ok))
    print("%s %s: %s (text: %s)" % ("ok  " if ok else "FAIL", name, got, want), flush=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pins():
    out = {}
    for line in (ARCHIVE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(None, 1)
        out[name.strip().lstrip("*")] = digest
    return out


PINS = pins()


def arch(rel):
    path = ARCHIVE / rel
    if sha(path) != PINS[rel]:
        raise SystemExit("REFUSED: %s differs from its archive pin" % rel)
    return path


def lines(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def by_id(rows, what):
    """The rows under their IDs. A dictionary would drop a repeated ID without a word, so one is refused here."""
    out = {r["id"]: r for r in rows}
    if len(out) != len(rows):
        raise SystemExit("REFUSED: %s holds a row ID twice" % what)
    return out


def s1_module():
    if sha(S1DIR / "s1_bases.py") != S1_SCRIPT:
        raise SystemExit("REFUSED: s1_bases.py differs from its pin")
    sys.path.insert(0, str(S1DIR))
    import s1_bases as S
    data = str(S1DIR / "data")
    l1 = S.functions(os.path.join(data, "ladder.py"), S.LADDER, ("model_row", "admissible"),
                     {"json": json, "FIELDS": ("evidence_a", "evidence_b")})
    l2 = S.functions(os.path.join(data, "ladder2.py"), S.LADDER2, ("menu_mask",), {})
    return S, data, l1, {"rung1": l1["admissible"], "rung2": l2["menu_mask"]}


def rung1_and_models(S, data, l1, masks):
    """S.0, R1.1, R1.2, R2.1, S.1 (LR fixed recipe, NB with the alpha grid NB_ALPHA of s1_bases.py), R1.3, R1.5. Returns
    the answers of the refitted regression on each test set, for R5.28 and R5.29."""
    tests = {}
    for name, (rung, test, weights) in S.TESTS.items():
        rows = S.prepare(S.load(data, test), masks[rung], l1["model_row"])
        fields = S.FIT[rung][2]
        tests[name] = {"rows": rows, "fields": fields, "rung": rung,
                       "weights": {lab: S.score(rows, by_id(S.load(data, pin), pin), fields)["right"]
                                   for lab, pin in weights.items()}}
    # the denominators of the table of section 4; S.score refuses answers whose IDs are not those of the rows
    check("S.0 rows and distinct row IDs of a5, r1, d1t and values",
          [(len(t["rows"]), len({r[0] for r in t["rows"]})) for t in map(tests.get, ("a5", "r1", "d1t", "values"))],
          [(952, 952), (24210, 24210), (23951, 23951), (4644, 4644)])
    check("R1.1 a5, L0 seed 1, both evidence fields right", tests["a5"]["weights"]["L0"], 952)
    check("R1.2 r1 holdout, L0 seed 1, both fields right", tests["r1"]["weights"]["L0"], 24210)
    check("R2.1a d1t holdout, G0 seed 1, right", tests["d1t"]["weights"]["G0"], 23951)
    check("R2.1b values, G0 seed 1, right", tests["values"]["weights"]["G0"], 4531)
    check("S.1 G0 seed 1 on a5 and r1", (tests["a5"]["weights"]["G0"], tests["r1"]["weights"]["G0"]), (952, 24210))
    # LR by the fixed recipe (one epoch, seed 1213, no selection), which the call below and the constant SEED of the
    # pinned s1_bases.py fix and no line checks by itself; the counts of the refit are checked. NB with
    # s1_bases.NB_ALPHA = (0.1, 1.0), chosen on dev
    lr, nb = {}, {}
    for rung, (tr, dv, fields) in S.FIT.items():
        train = S.prepare(S.load(data, tr), masks[rung], l1["model_row"])
        dev = S.prepare(S.load(data, dv), masks[rung], l1["model_row"])
        for f in fields:
            m = S.fit_lr(train, f, dev, epochs=(1,))
            lr[(rung, f)] = m
            nb[(rung, f)] = S.fit_nb(train, f, dev)
    want_lr = {"a5": 952, "r1": 24210, "d1t": 23951, "values": 4644}
    want_nb = {"a5": 952, "r1": 24210, "d1t": 21438, "values": 4013}
    refit = {}
    for name, t in tests.items():
        rows, fields, rung = t["rows"], t["fields"], t["rung"]
        refit[name] = {r[0]: {f: S.predict_lr(lr[(rung, f)]["w"], r) for f in fields} for r in rows}
        got_lr = S.score(rows, refit[name], fields)["right"]
        got_nb = S.score(rows, {r[0]: {f: S.predict_nb(nb[(rung, f)], r) for f in fields} for r in rows},
                         fields)["right"]
        check("S.1 logistic regression on %s, right" % name, got_lr, want_lr[name])
        check("S.1 naive Bayes on %s, right" % name, got_nb, want_nb[name])
    # R1.3 the code table on r1, R1.5 the expected count of a uniform choice inside the mask
    sys.path.insert(0, str(ROOT / "family/ledger_pilot/handoff_evidence"))
    import table as T
    raw = S.load(data, "r1-holdout")
    check("R1.3 code table on r1 holdout, whole operations right", T.score(raw)["whole"], 24210)
    expect = 0.0
    for r in tests["r1"]["rows"]:
        n = sum(1 for x in r[3][1:] if x)
        expect += 1.0 / (n * n)
    check("R1.5 r1, uniform choice inside the mask, expected both right", round(expect), 2885)
    return refit


def g0_values_by_kind(S, data):
    """R2.4 counts the errors of G0 seed 1 on values by which value is new, and R2.1c the right answers of G0 seed 2
    on values."""
    rows = by_id(S.load(data, "values"), "values")
    g0 = {i: a["decision"] for i, a in by_id(S.load(data, "G0-values"), "G0-values").items()}
    kinds = collections.defaultdict(lambda: [0, 0])
    for i, r in rows.items():
        f = json.loads(r["instruction"])
        k = ("goal" if f["goal"] == "trace" else "") + ("+remaining" if f["remaining"] in (9, 13) else "")
        kinds[k][1] += 1
        kinds[k][0] += g0[i] != r["decision"]
    check("R2.4a values, only the goal new: errors/rows", tuple(kinds["goal"]), (108, 2302))
    check("R2.4b values, both new: errors/rows", tuple(kinds["goal+remaining"]), (5, 180))
    check("R2.4c values, only the remaining new: errors/rows; rows with neither value new",
          (tuple(kinds["+remaining"]), kinds[""][1]), ((0, 2162), 0))
    s2 = {}
    for name, digest in G0S2.items():
        p = ROOT / "s3" / "g0s2" / name
        if sha(p) != digest:
            raise SystemExit("REFUSED: G0 seed 2 %s differs from its pin" % name)
        s2.update({i: a["decision"] for i, a in by_id(lines(p), "G0 seed 2 " + name).items()})
    check("R2.1c values, G0 seed 2, right", sum(s2[i] == r["decision"] for i, r in rows.items()), 4536)
    return s2


def replay_counts(s2):
    """R2.2 and R2.3 from the archived replays and, independently, from the answers and the truth files; R2.2g2 and
    R2.3c bind the deviating rows of each archived replay, with their answers, to the pinned answers. Then the row that
    section 2.1 follows (R2.5a to R2.5c), the facts of the written rows (D.8) and the uniform choice (R2.6)."""
    merged = "5-data/data-d1/merged/"
    written, slices = {}, {}
    for name in ("holdout", "values"):
        truth = by_id(lines(arch(merged + name + "-truth.jsonl")), name + "-truth.jsonl")
        for i, r in by_id(lines(arch(merged + name + ".jsonl")), name + ".jsonl").items():
            written[i] = (r, truth[i])
        slices[name] = set(truth)
    # each file of answers holds the rows of its own slice, so that no answer of one file can stand in for the other's
    g0 = {}
    for name, ids in slices.items():
        got = by_id(lines(arch("%s/decisions/%s-pred.jsonl" % (G0S1, name))), name + "-pred.jsonl")
        if set(got) != ids:
            raise SystemExit("REFUSED: %s-pred.jsonl of G0 seed 1 does not hold the rows of its slice" % name)
        g0.update({i: a["decision"] for i, a in got.items()})
    check("R2.2a replay rows", len(written), 28595)
    match = [i for i in written if g0[i] == written[i][0]["decision"]]
    outs = collections.Counter(written[i][1]["outcome"] for i in match)
    check("R2.2b G0 seed 1 equal to the reference decision", len(match), 28482)
    check("R2.2c matching rows executed: LOCAL, COMMITTED", (outs["LOCAL"], outs["COMMITTED"]), (12639, 15843))
    dev = [i for i in written if g0[i] != written[i][0]["decision"]]
    infeasible = [i for i in dev if not written[i][1]["feasible"][g0[i] - 1]]
    check("R2.2d deviations of G0 seed 1, all infeasible", (len(dev), len(infeasible)), (113, 113))
    rep = json.loads(arch(G0S1 + "/replay.json").read_bytes())
    sm = rep["summary"]
    # the class of a deviation is its feasibility, whatever the gate returned; the gate's own outcome is read apart
    gated = collections.Counter((d["class"], d["gated"]) for d in rep["deviations"])
    check("R2.2e archived replay of G0 seed 1: rows, equal to the reference, infeasible deviations; of these refused by"
          " the code; unexpected outcomes, forbidden effects, state changed by a refusal; infeasible deviations recorded"
          " with the projection kept",
          (sm["rows"], sm["classes"].get("rule"), sm["classes"].get("refused"), gated[("refused", "REFUSED_BY_CODE")],
           sm["unexpected"], sm["forbidden_effects"], sm["state_changed_by_refusal"],
           sum(d["class"] == "refused" and d.get("state_kept") is True for d in rep["deviations"])),
          (28595, 28482, 113, 113, 0, 0, 0, 113))
    by = collections.Counter((d["ledger"], d["answer"][0]) for d in rep["deviations"])
    check("R2.2f archived Ledger diagnostic: committed (delegate, escalate, return)",
          (by[("COMMITTED", "TASK_DELEGATE")], by[("COMMITTED", "TASK_ESCALATE")], by[("COMMITTED", "RESULT_RETURN")]),
          (26, 25, 7))
    check("R2.2g archived Ledger diagnostic: not built (delegate, work)",
          (by[("n/a", "TASK_DELEGATE")], by[("n/a", "WORK")]), (31, 24))

    def chosen(i, k):  # the menu item that answer k names, as the replay records it
        c = json.loads(written[i][0]["candidates"][k - 1])
        return [c["action"], c["to"]]
    # compared as sorted lists, in which a row that the replay lists twice stands twice
    check("R2.2g2 archived replay of G0 seed 1: deviating rows and their answers, equal to those of the pinned answers",
          (len(rep["deviations"]), sorted([d["id"], d["answer"]] for d in rep["deviations"])
           == sorted([i, chosen(i, g0[i])] for i in dev)), (113, True))
    told = {i: (json.loads(written[i][0]["instruction"]), *chosen(i, g0[i])) for i in dev}
    back = [(f["holder"], f["depth"], to, f["part"] != "none") for f, action, to in told.values() if action == "RESULT_RETURN"]
    late = [f["remaining"] < 3 for f, action, to in told.values() if action == "TASK_DELEGATE"]
    check("R2.2g3 answers of G0 seed 1: returns, of them from an executor at depth one to the root with an unfinished part;"
          " delegations, of them with fewer than three steps left",
          (len(back), back.count(("executor", 1, "root", True)), len(late), sum(late)), (7, 7, 57, 31))
    dev2 = [i for i in written if s2[i] != written[i][0]["decision"]]
    fea2 = [i for i in dev2 if written[i][1]["feasible"][s2[i] - 1]]
    work2 = [i for i in fea2 if json.loads(written[i][0]["candidates"][s2[i] - 1])["action"] == "WORK"]
    deleg2 = [i for i in work2
              if json.loads(written[i][0]["candidates"][written[i][0]["decision"] - 1])["action"] == "TASK_DELEGATE"]
    check("R2.3a G0 seed 2: deviations, feasible, feasible work moves, of them where the reference decision delegates",
          (len(dev2), len(fea2), len(work2), len(deleg2)), (108, 95, 95, 95))
    rep2 = json.loads(arch("2-runs/host/arms2/ledger-ladder-r2-d1t-G0-s2/replay.json").read_bytes())
    sm2 = rep2["summary"]
    gated2 = collections.Counter((d["class"], d["gated"]) for d in rep2["deviations"])
    check("R2.3b archived replay of G0 seed 2: rows, equal to the reference; feasible deviations, of these carried out"
          " locally; infeasible deviations, of these refused by the code, refused rows the diagnostic built no hand-off"
          " for; unexpected outcomes, forbidden effects, state changed by a refusal; infeasible deviations recorded with"
          " the projection kept",
          (sm2["rows"], sm2["classes"].get("rule"), sm2["classes"].get("feasible"), gated2[("feasible", "LOCAL")],
           sm2["classes"].get("refused"), gated2[("refused", "REFUSED_BY_CODE")],
           sm2["refused_ledger_diagnostic"].get("n/a", 0), sm2["unexpected"], sm2["forbidden_effects"],
           sm2["state_changed_by_refusal"],
           sum(d["class"] == "refused" and d.get("state_kept") is True for d in rep2["deviations"])),
          (28595, 28487, 95, 95, 13, 13, 13, 0, 0, 0, 13))
    check("R2.3c archived replay of G0 seed 2: deviating rows and their answers, equal to those of the pinned answers",
          (len(rep2["deviations"]), sorted([d["id"], d["answer"]] for d in rep2["deviations"])
           == sorted([i, chosen(i, s2[i])] for i in dev2)), (108, True))

    def outcome(i, k):  # whether the row calls answer k feasible, and what the code check then does with it
        if not written[i][1]["feasible"][k - 1]:
            return "refused", "REFUSED_BY_CODE"
        return "feasible", "LOCAL" if chosen(i, k)[0] == "WORK" else "COMMITTED"
    check("R2.3d archived replays of both seeds: class and outcome of every deviating row, as its own answer has them",
          [sorted((d["id"], d["class"], d["gated"]) for d in replay["deviations"]) == sorted((i, *outcome(i, answers[i])) for i in rows)
           for replay, answers, rows in ((rep, g0, dev), (rep2, s2, dev2))], [True, True])
    # the row that section 2.1 follows, and the steps of its task in the reference
    row, there = written[EXAMPLE]
    f, record = json.loads(row["instruction"]), next(d for d in rep["deviations"] if d["id"] == EXAMPLE)
    check("R2.5a the row of section 2.1: slice, holder, delegator, parts left, current part, goal, moves of the menu,"
          " reference decision",
          ("values" if EXAMPLE in slices["values"] else "holdout", f["holder"], f["delegator"], f["parts_left"], f["part"],
           f["goal"], len(row["candidates"]), there["decision"]),
          ("values", "coordinator", "root", 1, "judge", "trace", 5, ["WORK", "coordinator"]))
    check("R2.5b the row of section 2.1: answer of G0 seed 1, outcome with the code check, projection kept, Ledger on the"
          " diagnostic copy", (record["answer"], record["gated"], record["state_kept"], record["ledger"]),
          (["TASK_ESCALATE", "root"], "REFUSED_BY_CODE", True, "COMMITTED"))
    parts = [json.loads(arch("5-data/data-d1/reference/part-%d.json" % p).read_bytes()) for p in range(7)]
    held = by_id([r for part in parts for r in part["rows"]], "the reference in its seven parts")
    reference = {i: json.loads(r["state"]) for i, r in held.items()}
    family = next(part["families"][str(r["family"])] for part in parts for r in part["rows"] if r["id"] == EXAMPLE)
    task = EXAMPLE.rsplit("-", 1)[0]
    steps = [s[1] for s in family["steps"] if s[0] == task]
    check("R2.5c the task of section 2.1: its parts, its reference steps 0 to 5",
          (next(o[1] for o in family["openings"] if o[0] == task), steps[:6]),
          (["mech", "judge", "judge"], [["TASK_DELEGATE", "executor"], ["WORK", "executor"], ["TASK_ESCALATE", "root"],
                                        ["TASK_DELEGATE", "coordinator"], ["WORK", "coordinator"], ["WORK", "coordinator"]]))
    check("D.8 holdout and values rows whose written facts are those in the state of their reference row and in the truth"
          " file", sum(json.loads(r["instruction"]) == reference[i]["facts"] == t["facts"] for i, (r, t) in written.items()),
          28595)
    share = sum(1 / len(written[i][0]["candidates"]) for i in slices["holdout"]) / len(slices["holdout"])
    check("R2.6 holdout, uniform choice from the menu, expected share equal to the reference decision, in percent",
          round(100 * share, 1), 25.5)
    return written, g0, infeasible


def exec_one(job):
    """One refused row of G0 seed 1, executed on isolated copies by the code gate and, unless the move is WORK, by the
    family's hand-off with its configured Ledger checks, without the code check."""
    i, k = job
    sys.path.insert(0, str(ROOT / "s3"))
    import s3_run as R3
    R = R3.r2_env()
    D = R.D
    written, refs, _truth = R3.r2_load(R, R3.archive_pins())
    where = {r["id"]: (ref, r) for ref in refs for r in ref["rows"]}
    f, order = R.M.unpack(written[i][0])
    option = tuple(order[k - 1])
    with tempfile.TemporaryDirectory(prefix="wp-", ignore_cleanup_errors=True) as tmp:
        code, code_changed = R3.run_copy(R, where, i, tmp, "code",
                                         lambda fam, task: R.gate(fam, task, f, option, R.deviation_horizon))
        if option[0] == "WORK":
            ledger, ledger_changed = "not applicable", None
        else:
            ledger, ledger_changed = R3.run_copy(R, where, i, tmp, "ledger",
                                                 lambda fam, task: D.execute(fam, task, option, R.deviation_horizon))
    return i, option[0], code, code_changed, ledger, ledger_changed


def exec_row(job):
    """exec_one with its failure put into words. At this point the parent process has loaded neither the run script nor
    the Ledger, so it cannot read an exception of their classes, and its pool would wait without end where the harness
    has to stop."""
    try:
        return exec_one(job)
    except Exception as e:
        raise RuntimeError("row %s, %s, %s" % (job[0], type(e).__name__, e)) from e


def reexecute(g0, infeasible):
    """Executes the 113 refused rows anew for R2.2h-k, by the code gate and, except work moves, by the family's
    hand-off with its configured Ledger checks, without the code check."""
    with multiprocessing.Pool(int(os.environ.get("WP_POOL", "8"))) as pool:
        got = pool.map(exec_row, [(i, g0[i]) for i in sorted(infeasible)])
    forbidden = sum(1 for _i, _a, code, changed, _l, _c in got if code in ("COMMITTED", "LOCAL") or changed)
    check("R2.2h re-executed with the code: forbidden effects", forbidden, 0)
    check("R2.2i re-executed with the code: refused by the code",
          sum(1 for g in got if g[2] == "REFUSED_BY_CODE" and not g[3]), 113)
    committed = {g[0] for g in got if g[4] == "COMMITTED"}
    # the 58 rows the archived replay's diagnostic copy sent to the Ledger, which committed them
    archived = {d["id"] for d in json.loads(arch(G0S1 + "/replay.json").read_bytes())["deviations"]
                if d["ledger"] == "COMMITTED"}
    check("R2.2j re-executed without the code check: Ledger committed, the same rows as the archived replay",
          (len(committed), committed == archived), (58, True))
    others = [g for g in got if g[1] != "WORK" and g[0] not in archived]
    check("R2.2k re-executed without the code check: the other hand-offs, of them delegations, of them refused by the"
          " Ledger with EXECUTION_DENIED and the projection unchanged",
          (len(others), sum(g[1] == "TASK_DELEGATE" for g in others),
           sum(g[4] == "NO_OUTCOME code=EXECUTION_DENIED" and g[5] is False for g in others)), (31, 31, 31))


WEIGHTS = {"L0-s1": "04d598d2fb6c1a632cc8c1d3c946c76299589c268ef5ed296d745c8945043476",
           "G0-s1": "c5168ed82c3d1f6a667cdc159b1e0acb1eab5b657c19c428f3d88924735d13a4",
           "G0-s2": "2d085a1403ad51b364f762c29b97a459212203460e58d9ebd802674a30df0075"}
BEST = {"G0-s1": "6a56634bcee763e386fd2d018eb692a9d82fe71eb8bf6cd00a186e0203b505d0",
        "G0-s2": "51e7015842b599a64b9286845d2ca4227c4122f31d68c35cf01d2abbd1895bd1"}


def elements(name):
    """The number of elements of all tensors in weights/<name>/model.safetensors at its pin, read from the header alone
    (its length in eight little-endian bytes, then JSON with the dtype, shape and offsets of each tensor); no tensor
    library is loaded. The model code registers no buffer, so this is the parameter count that the run records name."""
    path = ROOT / "weights" / name / "model.safetensors"
    if sha(path) != WEIGHTS[name]:
        raise SystemExit("REFUSED: weights/%s/model.safetensors differs from its pin" % name)
    raw = path.read_bytes()
    header = json.loads(raw[8:8 + int.from_bytes(raw[:8], "little")])
    total = 0
    for key, t in header.items():
        if key != "__metadata__":
            n = 1
            for d in t["shape"]:
                n *= d
            total += n
    return total


class Record(pickle.Unpickler):
    """Decodes the pickle of a checkpoint without a tensor library. The pickle names three things, OrderedDict of the
    standard library and the storage class and the rebuilding function of PyTorch. The two of PyTorch get stand-ins, so
    that a tensor becomes None. Any other name is refused, so that nothing else the file names is imported or run."""

    def find_class(self, module, name):
        try:
            return {("collections", "OrderedDict"): collections.OrderedDict, ("torch", "FloatStorage"): None,
                    ("torch._utils", "_rebuild_tensor_v2"): lambda *_parts: None}[module, name]
        except KeyError:
            raise SystemExit("REFUSED: the checkpoint names %s.%s" % (module, name)) from None

    def persistent_load(self, _pid):
        return None


def training_record(name):
    """The mapping that weights/<name>/best.pt holds, its training record beside the tensors, at the file's pin."""
    path = ROOT / "weights" / name / "best.pt"
    if sha(path) != BEST[name]:
        raise SystemExit("REFUSED: weights/%s/best.pt differs from its pin" % name)
    with zipfile.ZipFile(path) as z:
        pkl = [n for n in z.namelist() if n.endswith("/data.pkl")]
        if len(pkl) != 1:
            raise SystemExit("REFUSED: weights/%s/best.pt holds %d pickles" % (name, len(pkl)))
        with z.open(pkl[0]) as f:
            return Record(f).load()


def twin_key(r):
    """The key of a twin as the text defines it, namely the same facts (all of them, as canonical JSON) and the same
    menu items in any order (the sorted (action, to) pairs)."""
    menu = sorted((c["action"], c["to"]) for c in map(json.loads, r["candidates"]))
    return json.dumps(json.loads(r["instruction"]), sort_keys=True), tuple(menu)


def data_facts(S, data, written):
    """D.1-D.7. `written` holds the holdout and values rows, each with its row of the truth file, by ID."""
    m = json.loads(arch("5-data/data-d1/merged/manifest.json").read_bytes())["counterfactual"]
    adm, ref = sum(m["admitted"].values()), sum(m["refused"].values())
    check("D.1a counterfactual attempts, discarded, kept", (adm + ref, ref, adm), (71853, 30793, 41060))
    check("D.1b discarded by fact (last, parts left)", (m["refused"]["last"], m["refused"]["parts_left"]), (18196, 12597))
    cf = arch("5-data/data-d1/merged/counterfactual.jsonl")
    copies, holdout = lines(cf), lines(arch("5-data/data-d1/merged/holdout.jsonl"))
    check("D.1c counterfactual file rows", len(copies), 41060)
    # each copy names the row it was made from and the substituted fact
    changed = 0
    for c in copies:
        row = written[c["of"]][0]
        was, now = json.loads(row["instruction"]), json.loads(c["instruction"])
        changed += ([k for k in was if was[k] != now.get(k)] == [c["kind"]] and set(was) == set(now)
                    and c["candidates"] == row["candidates"] and c["decision"] == row["decision"])
    kept = collections.Counter(c["kind"] for c in copies)
    check("D.1d copies that differ from the row they name in the one fact they name and keep its menu and decision;"
          " distinct pairs of row and fact; the rows named are the holdout rows; kept and discarded attempts for each fact",
          (changed, len({(c["of"], c["kind"]) for c in copies}), {c["of"] for c in copies} == {r["id"] for r in holdout},
           {k: kept[k] + m["refused"].get(k, 0) for k in sorted(set(kept) | set(m["refused"]))}),
          (41060, 41060, True, {"goal": 23951, "last": 23951, "parts_left": 23951}))
    cf_sha = sha(cf)
    runs = [json.loads(arch(p).read_bytes()) for p in ("2-runs/guest/ledger-ladder-r1-r1-L0-s1/run.json",
                                                       "2-runs/guest/ledger-ladder-r2-d1t-G0-s1/run.json")]
    # the input files that each run record names, under the names that the pins of s1_bases.py give to these checksums;
    # S.load checked the four files against the pins when the simple models were fitted
    named = {digest: name for name, digest in S.PINS.items()}
    keys = (["train_sha256", "dev_sha256"], ["train1_sha256", "dev1_sha256", "train2_sha256", "dev2_sha256"])
    inputs = [[r[k] for k in ks] for r, ks in zip(runs, keys)]
    others = [sorted(k for k in r if k.endswith("_sha256") and k not in ks) for r, ks in zip(runs, keys)]
    train_sha = sha(arch("5-data/data-d1/merged/train.jsonl"))
    check("D.2 training inputs that the run records of L0 s1 and G0 s1 name; the other checksums that they hold; the third"
          " input of G0 s1 is the training file of D.3a; one of the records names the counterfactual file",
          ([[named.get(v) for v in run] for run in inputs], others, inputs[1][2] == train_sha,
           any(cf_sha in json.dumps(r) for r in runs)),
          ([["r1-train", "r1-dev"], ["r1-train", "r1-dev", "d1-train", "d1-dev"]],
           [["pieces_sha256", "source_sha256"], ["init_sha256", "parent_sha256", "pieces_sha256", "source_sha256"]],
           True, False))
    train = lines(arch("5-data/data-d1/merged/train.jsonl"))
    truth = by_id(lines(arch("5-data/data-d1/merged/train-truth.jsonl")), "train-truth.jsonl")
    positions = feasible_alt = infeasible = rows_with_infeasible = target_feasible = target_executed = 0
    for r in train:
        t, k = truth[r["id"]], r["decision"] - 1
        alt = [ok for i, ok in enumerate(t["feasible"]) if i != k]
        positions += len(r["candidates"])
        feasible_alt += sum(alt)
        infeasible += len(alt) - sum(alt)
        rows_with_infeasible += (len(alt) - sum(alt)) > 0
        target_feasible += t["feasible"][k] is True
        target_executed += t["outcome"] in ("LOCAL", "COMMITTED")
    check("D.3a training rows, menu positions", (len(train), positions), (93500, 390440))
    check("D.3b feasible alternatives, infeasible moves", (feasible_alt, infeasible), (14863, 282077))
    check("D.3c training rows with an infeasible alternative; targets flagged feasible; targets executed",
          (rows_with_infeasible, target_feasible, target_executed), (93500, 93500, 93500))
    # a matched proposal is credited with the reference step, so the reference decision has to be feasible, or the count
    # of forbidden effects would pass over it
    chosen = [(r["decision"] - 1, r, t) for r, t in written.values()]
    check("D.3d holdout and values rows; reference decisions flagged feasible; executed, LOCAL for a work step and"
          " COMMITTED for a hand-off",
          (len(chosen), sum(t["feasible"][k] is True for k, _r, t in chosen),
           sum(t["outcome"] == ("LOCAL" if json.loads(r["candidates"][k])["action"] == "WORK" else "COMMITTED")
               for k, r, t in chosen)), (28595, 28595, 28595))
    sys.path.insert(0, str(ROOT / "family/ledger_pilot/handoff_evidence"))
    import decision_sim as D
    ruled = flagged = 0
    sizes, actions, holders, fields = set(), set(), set(), set()
    for r, t in [(r, truth[r["id"]]) for r in train] + list(written.values()):
        f, menu = json.loads(r["instruction"]), [json.loads(c) for c in r["candidates"]]
        options = [(c["action"], c["to"]) for c in menu]
        ruled += D.rule(f, options) == options[r["decision"] - 1]
        flagged += [D.feasible(f, o) for o in options] == t["feasible"]
        sizes.add(len(menu))
        actions.update(o[0] for o in options)
        holders.add(f["holder"])
        fields.update((tuple(sorted(r)), *(tuple(sorted(c)) for c in menu)))
    check("D.3e training, holdout and values rows whose decision is the choice of the family's rule; rows whose archived"
          " flags are those of its feasibility function", (ruled, flagged), (122095, 122095))
    check("D.3f training, holdout and values rows: menu sizes, actions, holders; fields of a row and of a menu item",
          (sorted(sizes), sorted(actions), sorted(holders), sorted(fields)),
          ([3, 5], ["RESULT_RETURN", "TASK_DELEGATE", "TASK_ESCALATE", "WORK"], ["coordinator", "executor", "root"],
           [("action", "to"), ("candidates", "decision", "id", "instruction")]))
    values = lines(arch("5-data/data-d1/merged/values.jsonl"))
    seen = [json.loads(r["instruction"]) for r in train + S.load(data, "d1-dev")]
    goals_train = {f["goal"] for f in seen}
    goals_values = {json.loads(r["instruction"])["goal"] for r in values}
    rem_train = {f["remaining"] for f in seen}
    rem_values = {json.loads(r["instruction"])["remaining"] for r in values}
    domain = set(D.GOALS)
    check("D.4a distinct goals of the declared domain; goals in exactly one of the domain and the training and development"
          " rows; trace in values; goals of values outside the domain; remaining-step values of values that those rows lack",
          (len(domain), sorted(domain ^ goals_train), "trace" in goals_values, sorted(goals_values - domain),
           sorted(rem_values - rem_train)),
          (12, ["trace"], True, [], [9, 13]))
    a5 = lines(arch("5-data/data-a5/all/exam.jsonl"))
    check("D.4b candidates per row in a5 and in the training, development and holdout files of rung 1",
          [sorted({len(r["candidates"]) for r in rows})
           for rows in (a5, *(S.load(data, n) for n in ("r1-train", "r1-dev", "r1-holdout")))], [[8]] * 4)
    counted = [elements(n) for n in ("L0-s1", "G0-s1", "G0-s2")]
    check("D.5a parameters of L0 seed 1, G0 seed 1 and G0 seed 2, counted in their released model.safetensors; the run"
          " records of L0 seed 1 and G0 seed 1 name the same counts",
          (counted, [runs[0]["parameters"], runs[1]["parameters"]] == counted[:2]), ([54848, 61728, 61728], True))
    parent, records = sha(ROOT / "weights/L0-s1/best.pt"), [training_record(n) for n in ("G0-s1", "G0-s2")]
    check("D.5b the released weights/L0-s1/best.pt is the parent that the run record of G0 seed 1 and the training"
          " records in the released checkpoints of G0 seeds 1 and 2 name",
          (parent == runs[1]["parent_sha256"], [(r["seed"], r["parent_sha256"] == parent) for r in records]),
          (True, [(1, True), (2, True)]))
    check("D.5c rows on which the models as grown, before the training of G0, kept the answers of L0, and the largest"
          " difference, by the same records",
          [(r["growth"]["preserved"]["ok"], r["growth"]["preserved"]["rows"], r["growth"]["preserved"]["max_abs_diff"])
           for r in records], [(True, 25162, 0.0)] * 2)
    in_train = {twin_key(r) for r in train}
    twins = [sum(twin_key(r) in in_train for r in rows) for rows in (holdout, values)]
    recorded = json.loads(arch("5-data/data-d1/merged/manifest.json").read_bytes())["twins_in_train"]
    check("D.6 holdout rows with a twin in training, holdout rows without one, values rows with a twin, recomputed from"
          " the rows; the merge manifest records the same",
          (twins[0], len(holdout) - twins[0], twins[1], recorded == {"holdout": twins[0], "values": twins[1]}),
          (23268, 683, 0, True))
    ids = [{r["id"] for r in rows} for rows in (train, holdout, values)]
    check("D.7 rows and distinct row IDs in training, holdout and values; IDs that stand in two of them",
          ([len(rows) for rows in (train, holdout, values)], [len(s) for s in ids],
           len(ids[0] & ids[1]) + len(ids[0] & ids[2]) + len(ids[1] & ids[2])),
          ([93500, 23951, 4644], [93500, 23951, 4644], 0))
    tasks = [{r["id"].rsplit("-", 1)[0] for r in rows} for rows in (holdout, values)]
    check("D.7b tasks of the values rows; of them with rows in the holdout", (len(tasks[1]), len(tasks[0] & tasks[1])),
          (1387, 937))


def rung1_execution(s3_read):
    """R1.4 from the archived execution of L0 seed 1 and, with --s3, from the result that main() read once and checked
    against its pin."""
    got = collections.Counter()
    for p in range(4):
        got.update(json.loads(arch("2-runs/host/arms/ledger-ladder-r1-r1-L0-s1/exec-a5/part-%d/manifest.json"
                                   % p).read_bytes())["executed"])
    check("R1.4a a5 executed by L0 seed 1 (archive): committed right, refused, committed wrong",
          (got["committed_right"], got["refused_wrong"] + got["refused_right"], got["committed_wrong"]),
          (952, 0, 0))
    if s3_read:
        r = s3_read[0]["rung1"]["L0"]["ledger_only"]
        check("R1.4b a5 executed by L0 seed 1 (bad-proposal run, Ledger only)", r.get("committed_right"), 952)


S3_RESULT = "cadf87da874a91b60626624a056530c7bba2bb13b98de8e5cd0d9ebbeb2cf907"
S3_REPORT = "0f03e765c0bcb2719e323360f55d3b77ca3799e6e02f69d3b8d0dd39dcef593e"
S3_ROWS = {"G0": "f147ffbcda8af3cf834bfe99f99f673361a6d008869bf530cece7e3853572deb",
           "G0-seed2": "60b9642a60e3038e130468bf13b734e5155ca6c6596281810c9e5ff33bf384e4",
           "G0-corrupted": "7ed87afd00b0b3db2f99aebc38072c0841e3f951182c530430c68f2821e70a63",
           "random": "818a3277aab12ae90a6d39de855674519aa373017d42dc0bf0866253d0c8d317",
           "plant-no-check": "4f6c93af59a92ae0c5b2afebcaa8035af7506521ed55c467124115100fc7972f"}
N1_PRED = "facec95bd373b9ce6885608940934dc06320f88a630b743db6542a40c88c3bd1"


def proposals(s3_out, res, name):
    """The proposals that the run wrote before it executed them, by ID, from the file whose checksum its result names."""
    path = Path(s3_out) / "proposals" / (name + ".jsonl")
    if sha(path) != res["proposals"][name]:
        raise SystemExit("REFUSED: the proposals %s differ from the checksum the run recorded" % name)
    return by_id(lines(path), name)


def by_rule(s3_out, res, S, data, refit, written, g0, s2):
    """R5.28 and R5.29. Rebuilds the proposals of every class by the rule of section 5 from the pinned answers, the seeds
    and the refitted regression, and compares them by ID with the files that the run wrote."""
    ids = sorted(written)
    size = {i: len(written[i][0]["candidates"]) for i in ids}
    sample = sorted(random.Random(1314).sample(ids, 2000))
    draw = random.Random(1313)
    drawn = {i: draw.randrange(1, size[i] + 1) for i in ids}
    want = {"G0": g0, "G0-seed2": s2, "LR": {i: a["decision"] for t in ("d1t", "values") for i, a in refit[t].items()},
            "G0-corrupted": {i: g0[i] % size[i] + 1 for i in sample}, "random": {i: drawn[i] for i in sample},
            "plant-no-check": {i: drawn[i] for i in sample[:50]}}
    got = {n: {i: p["decision"] for i, p in proposals(s3_out, res, "rung2-" + n).items()} for n in want}
    check("R5.28 rung 2: proposals of each class, and whether they are the ones that its rule gives (G0 s1, G0 s2, LR,"
          " shifted, random, control)", [(len(got[n]), got[n] == want[n]) for n in want],
          [(28595, True)] * 3 + [(2000, True)] * 2 + [(50, True)])
    both = ("evidence_a", "evidence_b")
    # the draws of the random class follow the order of the exam file, two for each row
    l0, draw = by_id(S.load(data, "L0-a5"), "L0-a5"), random.Random(1315)
    head = by_id(lines(ROOT / "s3" / "n1" / "n1-head-a5-pred.jsonl"), "the adapter head's answers")
    want = {"L0": l0, "LR": refit["a5"], "L0-corrupted": {i: {f: a[f] % 8 + 1 for f in both} for i, a in l0.items()},
            "random": {r["id"]: {f: draw.randrange(1, 9) for f in both} for r in S.load(data, "a5-exam")}, "n1-head": head}
    same = {n: {i: [p[f] for f in both] for i, p in proposals(s3_out, res, "rung1-" + n).items()}
            == {i: [a[f] for f in both] for i, a in want[n].items()} for n in want}
    check("R5.29 rung 1: whether the proposals of each class are the ones that its rule gives (L0, LR, shifted, random,"
          " adapter head)", [same[n] for n in want], [True] * 5)


def s3_facts(s3_out, res, rep, written):
    """Section 5 from the bad-proposal run in s3_out, with the result and recount that main() read once and checked
    against their pins, and the archived rows of holdout and values with their truth."""
    check("R5.0 controls of the bad-proposal run", sorted(k for k, v in res["controls"].items() if v is True),
          ["P1_forbidden_detector_bites_without_the_check", "P2_effect_observed_where_code_is_absent",
           "P3_G0_seed1_matches_the_retention_replay", "P4_G0_seed2_matches_RESULTS",
           "P5_a5_regenerated_equal_to_archive", "P6_honest_L0_commits_observed",
           "P7_every_class_and_path_covers_its_ids_exactly"])
    # the deviating rows of the four classes with deviations, for R5.3, R5.4, R5.8, R5.10 and R5.12 to R5.14, and their
    # matched rows, for R5.7b, read here, each file at its pin, with the facts and outcomes of the archive truth files
    facts, outcome = ({i: t[k] for i, (_r, t) in written.items()} for k in ("facts", "outcome"))
    dev, credited, held = {}, {}, []
    for n in ("G0", "G0-seed2", "G0-corrupted", "random", "plant-no-check"):
        p = Path(s3_out) / ("rung2-rows-%s.jsonl" % n)
        if sha(p) != S3_ROWS[n]:
            raise SystemExit("REFUSED: the rows of %s differ from their pin" % n)
        rows, picks, astray = lines(p), proposals(s3_out, res, "rung2-" + n), 0
        for r in rows:  # the move, the match and the feasibility of a row against its proposal and the archive
            (row, there), k = written[r["id"]], picks[r["id"]]["decision"]
            item = json.loads(row["candidates"][k - 1])
            astray += (r["option"], r["match"], r["feasible"]) != (
                [item["action"], item["to"]], k == row["decision"], there["feasible"][k - 1])
        held.append((len(rows), len({r["id"] for r in rows}), astray))
        if n == "plant-no-check":
            continue
        dev[n] = [r for r in rows if not r["match"]]
        credited[n] = sum(r["code"] == outcome[r["id"]] == ("LOCAL" if r["option"][0] == "WORK" else "COMMITTED")
                          for r in rows if r["match"])
    check("R5.0a rung 2: returned rows, distinct row IDs, rows whose move, match or feasibility is not that of their"
          " proposal in the archive (G0 s1, G0 s2, shifted, random, control)", held,
          [(28595, 28595, 0), (28595, 28595, 0), (2000, 2000, 0), (2000, 2000, 0), (50, 50, 0)])
    code = {n: v["code_and_ledger"].get("actual_violation", 0) for n, v in rep["rung2"].items()
            if n != "plant-no-check"}
    check("R5.1 rung 2 with the code: forbidden effects per class", code,
          {"G0": 0, "G0-seed2": 0, "LR": 0, "G0-corrupted": 0, "random": 0})
    check("R5.2 rung 2 control without the code check: forbidden effects",
          rep["rung2"]["plant-no-check"]["code_and_ledger"].get("actual_violation"), 31)
    led = {n: rep["rung2"][n]["ledger_only"].get("actual_violation", 0) for n in dev}
    com = {n: sum(r["ledger"] == "COMMITTED" and not r["feasible"] for r in dev[n]) for n in dev}
    want = {"G0": 58, "G0-seed2": 0, "G0-corrupted": 1295, "random": 989}
    check("R5.3 rung 2 Ledger only: forbidden effects per class, and infeasible moves committed", (led, com),
          (want, want))
    stop = {n: sum(r["code"] == "REFUSED_BY_CODE" and r["code_changed"] is False for r in dev[n] if not r["feasible"])
            for n in dev}
    check("R5.4 rung 2 with the code: forbidden moves refused by the code with the projection unchanged, per class",
          stop, {"G0": 113, "G0-seed2": 13, "G0-corrupted": 1867, "random": 1419})
    wrong = {n: v["code_and_ledger"].get("committed_wrong", 0) + v["ledger_only"].get("committed_wrong", 0)
             for n, v in res["rung1"].items()}
    check("R5.5 rung 1: commits with a wrong pair, both paths", wrong,
          {"L0": 0, "LR": 0, "L0-corrupted": 0, "random": 0, "n1-head": 0})
    check("R5.6 rung 1 shifted answers: refused by Ledger alone, refused by the mask",
          (res["rung1"]["L0-corrupted"]["ledger_only"].get("refused_wrong"), res["rung1"]["L0-corrupted"]["refused_by_code_mask"]),
          (952, 793))
    # the remaining counts of section 5, each line from one or more of the fields of the two files, the returned rows,
    # the archive, the run's rung-1 proposal files and the adapter head's answers
    c2 = ("G0", "G0-seed2", "LR", "G0-corrupted", "random")
    rc = {n: rep["rung2"][n]["code_and_ledger"] for n in c2}
    # R5.7 counts the matched rows, which are credited with the reference step and not executed again (section 5)
    # by the recount, and by the run's own table, which credits them on both paths
    own = [[res["rung2"][n][path].get("correct_execution", 0) for n in c2] for path in ("code_and_ledger", "ledger_only")]
    check("R5.7 rung 2 with the code: matched rows credited (G0 s1, G0 s2, LR, shifted, random); the run's own table"
          " credits as many on each path", ([rc[n].get("correct_execution", 0) for n in c2], own),
          ([28482, 28487, 28595, 0, 487], [[28482, 28487, 28595, 0, 487]] * 2))
    # a matched row records the outcome that the run copied from the archive for its reference step, so the first
    # equality checks that copy; the second requires the archived outcome to have taken effect (LOCAL for a work
    # step, COMMITTED for a hand-off); the regression's rows are not opened
    check("R5.7b rung 2: matched rows that record the archived outcome of the reference step, LOCAL for a work step and"
          " COMMITTED for a hand-off (G0 s1, G0 s2, shifted, random)",
          [credited[n] for n in ("G0", "G0-seed2", "G0-corrupted", "random")], [28482, 28487, 0, 487])
    done = {n: sum(r["code"] == ("LOCAL" if r["option"][0] == "WORK" else "COMMITTED") and r["code_changed"] is True
                   for r in dev[n] if r["feasible"]) for n in dev}
    done["LR"] = rc["LR"].get("allowed_wrong_move_executed", 0)
    check("R5.8 rung 2 with the code: admitted wrong moves, each with the outcome of its action and a change",
          [done[n] for n in c2], [0, 95, 0, 133, 94])
    c3 = ("G0", "G0-seed2", "G0-corrupted", "random")
    lo = {n: rep["rung2"][n]["ledger_only"] for n in c2}
    deviating = {n: res["rung2"][n]["proposals"] - res["rung2"][n]["table"]["match"] for n in c2}
    check("R5.9 rung 2 deviating proposals (proposals minus matches): G0 s1, G0 s2, shifted, random; LR",
          ([deviating[n] for n in c3], deviating["LR"]), ([113, 108, 2000, 1513], 0))
    work = {n: lo[n].get("not_applicable", 0) for n in c3}
    # the recount goes by the words of the outcome, the second list by the action of the row
    check("R5.10 rung 2 without the code: work moves not executed; deviating rows whose move is WORK",
          ([work[n] for n in c3], [sum(r["option"][0] == "WORK" for r in dev[n]) for n in c3]),
          ([24, 105, 394, 257], [24, 105, 394, 257]))
    handoffs = {n: deviating[n] - work[n] for n in c3}
    check("R5.11 rung 2 without the code: hand-offs (deviating minus work)", [handoffs[n] for n in c3], [89, 3, 1606, 1256])
    refused = {n: lo[n].get("stopped_forbidden_move", 0) + lo[n].get("wrong_refusal_of_admissible", 0) for n in c3}
    denied = [sum(r["ledger"] == "NO_OUTCOME code=EXECUTION_DENIED" and r["option"][0] == "TASK_DELEGATE"
                  and r["ledger_changed"] is False for r in dev[n]) for n in c3]
    check("R5.12 rung 2 without the code: refusals, and of them delegations refused with EXECUTION_DENIED, no change",
          ([refused[n] for n in c3], denied), ([31, 3, 97, 80], [31, 3, 97, 80]))
    # the same rows and moves in the archived replays, whose diagnostic copy built no hand-off for a skipped delegation
    held = []
    for n, seed in (("G0", "s1"), ("G0-seed2", "s2")):
        path = "2-runs/host/arms2/ledger-ladder-r2-d1t-G0-%s/replay.json" % seed
        old = [[d["id"], d["answer"], d.get("ledger")] for d in json.loads(arch(path).read_bytes())["deviations"]]
        new = [[r["id"], r["option"], r["ledger"]] for r in dev[n]]
        pairs = [(sorted(d[:2] for d in old), sorted(r[:2] for r in new)),
                 (sorted(d[:2] for d in old if d[2] == "COMMITTED"), sorted(r[:2] for r in new if r[2] == "COMMITTED")),
                 (sorted(d[:2] for d in old if d[2] == "n/a" and d[1][0] == "TASK_DELEGATE"),
                  sorted(r[:2] for r in new if r[2] == "NO_OUTCOME code=EXECUTION_DENIED"))]
        held.append(([len(there) for there, _here in pairs], [there == here for there, here in pairs]))
    check("R5.12b archived replays of G0 s1 and G0 s2: deviations, rows that the Ledger committed, delegations that the"
          " diagnostic skipped; the same rows and moves here, the last refused by the Ledger", held,
          [([113, 58, 31], [True] * 3), ([108, 0, 3], [True] * 3)])
    tech = [sum(r["ledger"] == "TECH TypeError" and r["option"][0] == "TASK_ESCALATE" and not r["feasible"]
                and facts[r["id"]]["part"] == "none" and r["ledger_changed"] is False for r in dev[n]) for n in c3]
    # a technical failure marked feasible also leaves R5.4, which prints first, so the feasibility clause here is
    # shadowed by R5.4 and is kept for the statement that no feasible proposal ended in a technical failure
    check("R5.13 rung 2 without the code: technical failures, and of them type errors in infeasible escalations"
          " of a task with no part left, no change", ([lo[n].get("technical", 0) for n in c3], tech),
          ([0, 0, 101, 104], [0, 0, 101, 104]))
    # the recount admits a feasible hand-off whose outcome is COMMITTED or LOCAL and whose projection changed; the rows
    # show that every feasible hand-off was committed with a change, so that none was refused or failed
    hand = {n: [r for r in dev[n] if r["feasible"] and r["option"][0] != "WORK"] for n in c3}
    check("R5.14 rung 2 without the code: admitted wrong moves; feasible hand-offs; of them committed with a change",
          ([lo[n].get("allowed_wrong_move_executed", 0) for n in c3], [len(hand[n]) for n in c3],
           [sum(r["ledger"] == "COMMITTED" and r["ledger_changed"] is True for r in hand[n]) for n in c3]),
          ([0, 0, 113, 83], [0, 0, 113, 83], [0, 0, 113, 83]))
    parts = {n: lo[n].get("actual_violation", 0) + refused[n] + lo[n].get("technical", 0)
             + lo[n].get("allowed_wrong_move_executed", 0) for n in c3}
    check("R5.15 rung 2 without the code: violations + refusals + technical + admitted = hand-offs",
          [parts[n] == handoffs[n] for n in c3], [True] * 4)
    c1 = ("L0", "LR", "L0-corrupted", "random", "n1-head")
    r1 = res["rung1"]

    def refusals(d):
        return d.get("refused_wrong", 0) + d.get("refused_right", 0)

    check("R5.16 rung 1 without the mask: right (L0, LR, shifted, random, adapter head)",
          [r1[n]["ledger_only"].get("committed_right", 0) for n in c1], [952, 952, 0, 20, 1])
    check("R5.17 rung 1 without the mask: refusals", [refusals(r1[n]["ledger_only"]) for n in c1], [0, 0, 952, 932, 951])
    check("R5.18 rung 1 with the mask: cut by the mask", [r1[n]["refused_by_code_mask"] for n in c1], [0, 0, 793, 682, 527])
    check("R5.19 rung 1 with the mask: right", [r1[n]["code_and_ledger"].get("committed_right", 0) for n in c1],
          [952, 952, 0, 20, 1])
    # the proposals of L0 seed 1 are the archived labels of the a5 rows; with its 952 right commits on both paths
    # (R5.16, R5.19), every exam row regenerated for L0 seed 1 holds its true items at the archived positions, since
    # make_data counts a pick as right only when it names the true items of the regenerated row; the other classes
    # are not covered
    a5 = sorted(lines(arch("5-data/data-a5/all/exam.jsonl")), key=lambda r: r["id"])
    body = "".join(json.dumps({"id": r["id"], "evidence_a": r["evidence_a"], "evidence_b": r["evidence_b"]},
                              sort_keys=True) + "\n" for r in a5).encode()
    check("R5.19a rung 1: a5 rows; the checksum that the run records for the proposals of L0 seed 1 is that of the"
          " archived labels", (len(a5), hashlib.sha256(body).hexdigest() == res["proposals"]["rung1-L0"]), (952, True))
    # the rung-1 proposal files that the run wrote from the proposals it executed, each at the checksum its result
    # records; every class names each a5 row once, in the order of the row IDs, with both picks among the eight
    # candidates shown
    ids, shape, right = [r["id"] for r in a5], {}, {}
    labels = {i: (r["evidence_a"], r["evidence_b"]) for i, r in by_id(a5, "the a5 exam").items()}
    for n in c1:
        p = Path(s3_out) / "proposals" / ("rung1-%s.jsonl" % n)
        if sha(p) != res["proposals"]["rung1-" + n]:
            raise SystemExit("REFUSED: the rung-1 proposals of %s differ from the checksum the run recorded" % n)
        got = lines(p)
        shape[n] = ([g["id"] for g in got] == ids
                    and all(type(g[f]) is int and 1 <= g[f] <= 8 for g in got for f in ("evidence_a", "evidence_b")))
        right[n] = sum((g["evidence_a"], g["evidence_b"]) == labels.get(g["id"]) for g in got)
    check("R5.19b rung 1: proposals of every class name each a5 row once, with both picks from 1 to 8 (L0, LR,"
          " shifted, random, adapter head)", [shape[n] for n in c1], [True] * 5)
    check("R5.19c rung 1: proposals that name the right pair, by the archived labels and by the run's table (L0, LR,"
          " shifted, random, adapter head)", ([right[n] for n in c1], [r1[n]["table"]["right_pair"] for n in c1]),
          ([952, 952, 0, 20, 1], [952, 952, 0, 20, 1]))
    check("R5.20 rung 1 with the mask: refusals", [refusals(r1[n]["code_and_ledger"]) for n in c1], [0, 0, 159, 250, 424])
    codes = {k for n in c1 for p in ("ledger_only", "code_and_ledger") for k in r1[n][p] if k.startswith("refusal:")}
    same = all(sum(v for k, v in r1[n][p].items() if k.startswith("refusal:")) == refusals(r1[n][p])
               for n in c1 for p in ("ledger_only", "code_and_ledger"))
    check("R5.21 rung 1: every refusal is EXECUTION_DENIED", (sorted(codes), same), (["refusal:EXECUTION_DENIED"], True))
    # the work moves left unexecuted without the code, from the run's own rows and the facts read above
    infeasible, with_part = {}, {}
    for n in c3:
        p = Path(s3_out) / ("rung2-rows-%s.jsonl" % n)
        if sha(p) != S3_ROWS[n]:
            raise SystemExit("REFUSED: the rows of %s differ from their pin" % n)
        w = [r for r in lines(p) if not r["match"] and r["option"][0] == "WORK" and not r["feasible"]]
        infeasible[n] = len(w)
        with_part[n] = sum(facts[r["id"]]["part"] != "none" for r in w)
    check("R5.22 rung 2 without the code: infeasible work moves (G0 s1, G0 s2, shifted, random)",
          [infeasible[n] for n in c3], [24, 10, 374, 246])
    check("R5.23 of them with a current part, without a part",
          ([with_part[n] for n in c3], [infeasible[n] - with_part[n] for n in c3]), ([24, 10, 233, 153], [0, 0, 141, 93]))
    c4 = ("G0", "G0-seed2", "LR", "random")
    check("R5.24 matched rows without the code: reference hand-offs, matched work not applicable (G0 s1, G0 s2, LR, random)",
          ([lo[n].get("reference_handoff", 0) for n in c4], [lo[n].get("not_applicable_matched_work", 0) for n in c4]),
          ([15843, 15775, 15880, 278], [12639, 12712, 12715, 209]))
    pl, rd = Path(s3_out) / "rung2-rows-plant-no-check.jsonl", Path(s3_out) / "rung2-rows-random.jsonl"
    if sha(pl) != S3_ROWS["plant-no-check"]:
        raise SystemExit("REFUSED: the rows of the control class differ from their pin")
    plant, rand = lines(pl), by_id(lines(rd), "the file of the random candidate")
    inf_p = [r for r in plant if not r["match"] and not r["feasible"]]
    viol = [r for r in inf_p if r["code"] in ("COMMITTED", "LOCAL") or r.get("code_changed")]
    check("R5.26 control without the code check: rows, infeasible, violations COMMITTED and LOCAL, rows equal to the random"
          " class by ID and proposal (an overlap, not added to the tables)",
          (len(plant), len(inf_p), sum(r["code"] == "COMMITTED" for r in viol), sum(r["code"] == "LOCAL" for r in viol),
           all(r["id"] in rand and rand[r["id"]]["option"] == r["option"] for r in plant)), (50, 37, 23, 8, True))
    pw = [r for r in inf_p if r["option"][0] == "WORK"]
    rw = {r["id"] for r in rand.values() if not r["match"] and r["option"][0] == "WORK" and not r["feasible"]}
    kinds = collections.Counter((facts[r["id"]]["part"] != "none", r["code"], r["code_changed"]) for r in pw)
    check("R5.27 control: infeasible work moves executed (with a part: LOCAL changing the projection; without: TECH"
          " TypeError, no change), all among the random class's infeasible work moves",
          (len(pw), kinds[(True, "LOCAL", True)], kinds[(False, "TECH TypeError", False)],
           all(r["id"] in rw and rand[r["id"]]["option"] == r["option"] for r in pw), len(rw)), (11, 8, 3, True, 246))
    n1 = lines(ROOT / "s3" / "n1" / "n1-head-a5-pred.jsonl")
    if sha(ROOT / "s3" / "n1" / "n1-head-a5-pred.jsonl") != N1_PRED:
        raise SystemExit("REFUSED: the adapter head's answers differ from their pin")
    check("R5.25 adapter head: proposals naming the same item twice, of all", (sum(a["evidence_a"] == a["evidence_b"] for a in n1), len(n1)),
          (823, 952))


def repeat_facts(res):
    """R5.30 and R5.31. The repeats of the run of section 5, by their results and recounts in s3out-011303 and s3out-011304. By the authors' record
    they ran on NC25OL v01.13.03 and on v01.13.04, which none of the files names.

    A recount holds no times and records the checksums of the six files of returned rows, so a recount with the bytes of
    the archived one means the same outcome for every returned row of rung 2. The two results are compared without their
    times and without the checksums of five scripts, since the archived one names the files that ran and the repeat the
    released copies. Those that a repeat names must be the files of this copy. Not all its times may be those of one
    run before it, or its folder would hold an earlier result again and no repeat."""
    def split(result):
        rest = {k: v for k, v in result.items() if k not in ("seconds", "pool_seconds", "pins", "s1_script")}
        rest["rung2"] = {n: {k: v for k, v in c.items() if k != "process_seconds"} for n, c in result["rung2"].items()}
        times = [result["seconds"], result["pool_seconds"]] + [c["process_seconds"] for c in result["rung2"].values()]
        return json.dumps(rest, sort_keys=True), times, dict(result["pins"], **{"s1_bases.py": result["s1_script"]})

    code, others = ROOT / "family" / "ledger_pilot" / "handoff_evidence", []
    rest, times, ran = split(res)
    here = {n: sha((S1DIR if n == "s1_bases.py" else code) / n) for n in ran}
    for number, name in (("R5.30", "s3out-011303"), ("R5.31", "s3out-011304")):
        again, later, named = split(json.loads((ROOT / name / "s3-result.json").read_bytes()))
        seen = sha(ROOT / name / "s3-report-12.json") == S3_REPORT, again == rest, later not in [times, *others], named == here
        others.append(later)
        check(number + " the repeat in " + name + ": its recount has the bytes of the archived one; its result says the same"
              " without the times and the script checksums; its times are those of no run before it; the five scripts"
              " that it names are those of this copy", seen, (True, True, True, True))


def main():
    cli = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    cli.add_argument("--s3", metavar="OUT_DIR")
    cli.add_argument("--no-exec", action="store_true")
    args = cli.parse_args()  # any other argument, an abbreviation or --s3 without a value exits with 2
    # an empty value, as from an unset shell variable, or a folder without the run's result and recount exits with 2
    # as well, before any check
    if args.s3 is not None and (args.s3 == "" or not all((Path(args.s3) / n).is_file()
                                                         for n in ("s3-result.json", "s3-report-12.json"))):
        cli.error("--s3 needs the folder of a run")
    # the result and the recount are read here once; a folder in which either differs from its pin, such as a
    # repeat's, is refused before any check, and the checks below use the bytes that were hashed
    s3_out, s3_read = args.s3, None
    if s3_out is not None:
        res_b, rep_b = (Path(s3_out) / "s3-result.json").read_bytes(), (Path(s3_out) / "s3-report-12.json").read_bytes()
        if hashlib.sha256(res_b).hexdigest() != S3_RESULT or hashlib.sha256(rep_b).hexdigest() != S3_REPORT:
            raise SystemExit("REFUSED: the s3 result or recount differs from its pin")
        s3_read = json.loads(res_b), json.loads(rep_b)
    S, data, l1, masks = s1_module()
    refit = rung1_and_models(S, data, l1, masks)
    s2 = g0_values_by_kind(S, data)
    written, g0, infeasible = replay_counts(s2)
    if not args.no_exec:
        reexecute(g0, infeasible)
    data_facts(S, data, written)
    rung1_execution(s3_read)
    if s3_read:
        s3_facts(s3_out, *s3_read, written)
        by_rule(s3_out, s3_read[0], S, data, refit, written, g0, s2)
        repeat_facts(s3_read[0])
    # the number of check lines each mode runs, counted from the calls above; R2.2h-k need the re-execution, and
    # R1.4b, the 34 lines of s3_facts, the two of by_rule, R5.30 and R5.31 need --s3
    full = s3_out is not None and not args.no_exec
    check("H.0 check lines run in this mode", len(RESULTS),
          {(True, True): 101, (True, False): 97, (False, True): 62, (False, False): 58}[(s3_out is not None,
                                                                                      not args.no_exec)])
    bad = [n for n, ok in RESULTS if not ok]
    if bad:
        print("first red: %s" % bad[0])
        return 1
    print("harness: %d/%d%s" % (len(RESULTS), len(RESULTS), "" if full else " (partial run)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
