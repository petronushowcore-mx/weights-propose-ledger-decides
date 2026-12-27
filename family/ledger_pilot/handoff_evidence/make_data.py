"""Training data for the own 0.8B: choose the two evidence items of a Ledger handoff operation.

Real handoff chains run on a Ledger copy through infra/handoff (engine NC25OL as pinned in infra/handoff/pins.json;
the runs used v01.13.01). For every committed operation the truth is what Family.handoff itself puts in the evidence
bundle: TASK_CAPSULE and RESULT_RECORD are the payload blob, HOLDER_RECEIPT is the task head before the operation,
DELEGATION_RECEIPT is the receipt on top of the task stack. Candidates are the two true items and decoys by structure:
objects and receipts of other tasks, earlier receipts and used objects of the same task, objects of another kind. The
tasks of a family run interleaved and each in-flight task has its next payload staged in state "new", so "new" alone
does not pick evidence_a: the first decoys are up to RIVALS staged objects of other tasks, its kind first.
Hash identity is checked by code, and a true item that looks like another candidate in the view shown stops the
generation. So in the --plain views, which leave the hashes out, no decoy differs from a true item only by its hash;
in the default view the short hashes make every candidate look different, and a decoy may differ from a true item
only by them. Every row has exactly
CANDIDATES candidates: an operation whose family catalog still holds fewer items is committed but gets no row (counted
in the manifest as operations_without_row).

Split by task, declared before generation: int(sha256(task_id)[:8], 16) % 10 gives 0..6 train, 7 dev, 8..9 exam.

Views: with the short hashes; --plain without them; --plain --own also without the task id: code marks each
candidate own (it belongs to the operation's task) or not, and the model chooses by kind, state and chain position.

Run: NC25OL_ROOT=<NC25OL clone> COURA_ROOT=<Coura clone> python -B make_data.py --tasks N --seed S --out NEW_DIR
Writes train.jsonl, dev.jsonl, exam.jsonl (id, instruction, candidates, evidence_a, evidence_b), exam-blind.jsonl
(the exam without the two evidence fields: what the model is given), truth.jsonl (full
hashes and the chain position of every row) and manifest.json (counts, refusals, SHA-256 of every file). The two
evidence fields number candidates from 1; a prediction may give 0 for "no candidate".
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
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "infra" / "handoff"))
import handoff  # noqa: E402
import test_handoff as T  # noqa: E402  (test fixtures: L, capsule, record, WHEN, OPENING)

PATTERNS = {
    "short-return": [("TASK_DELEGATE", "root", "coordinator"), ("RESULT_RETURN", "coordinator", "root")],
    "short-escalate": [("TASK_DELEGATE", "root", "coordinator"), ("TASK_ESCALATE", "coordinator", "root")],
    "direct-return": [("TASK_DELEGATE", "root", "executor"), ("RESULT_RETURN", "executor", "root")],
    "deep-return": [("TASK_DELEGATE", "root", "coordinator"), ("TASK_DELEGATE", "coordinator", "executor"),
                    ("RESULT_RETURN", "executor", "coordinator"), ("RESULT_RETURN", "coordinator", "root")],
    "deep-escalate": [("TASK_DELEGATE", "root", "coordinator"), ("TASK_DELEGATE", "coordinator", "executor"),
                      ("TASK_ESCALATE", "executor", "coordinator"), ("RESULT_RETURN", "coordinator", "root")],
}
RECORD_KIND = {"RESULT_RETURN": "result_record", "TASK_ESCALATE": "escalation_record"}
GOALS = ("audit", "build", "check", "draft", "index", "merge", "parse", "probe", "read", "scan", "sort", "trace")
TASKS_PER_FAMILY = 8
CANDIDATES = 8
RIVALS = 2  # decoys from other tasks staged "new", those with the kind of evidence_a first
HASH_FIELDS = ("id", "parent", "closes")  # short hashes in a candidate's view; --plain leaves them out
SHORT = 12


def split_of(task_id):
    part = int(hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:8], 16) % 10
    return "train" if part <= 6 else "dev" if part == 7 else "exam"


def digest(obj):
    return handoff.sha(handoff.canonical(obj))


class Catalog:
    """Everything a candidate list may show, with the facts code knows about each item."""

    def __init__(self):
        self.items = {}  # full hash -> candidate fields (without id)
        self.order = []

    def add(self, full, fields):
        if full not in self.items:
            self.order.append(full)
        self.items[full] = fields

    def view(self, full):
        return dict(self.items[full], id=full[:SHORT])


def candidates(cat, task_id, truth, rng):
    """The two true items and structural decoys; refuses a list where two items share a short id.

    Decoys in this order, most recent first within each pool: up to RIVALS objects of other tasks staged "new", those
    with the kind of evidence_a first (so the "new" state alone does not pick it), items of the same task (earlier
    receipts, the opening, used objects), objects of other tasks of a true item's kind, the rest.
    """
    other = [h for h in reversed(cat.order) if cat.items[h]["task"] != task_id]
    kind_a = cat.items[truth[0]]["kind"]
    staged = [h for h in other if cat.items[h].get("state") == "new"]
    rivals = ([h for h in staged if cat.items[h]["kind"] == kind_a]
              + [h for h in staged if cat.items[h]["kind"] != kind_a])[:RIVALS]
    same = [h for h in reversed(cat.order) if cat.items[h]["task"] == task_id and h not in truth]
    kinds = {cat.items[h]["kind"] for h in truth}
    other_like = [h for h in other if cat.items[h]["kind"] in kinds]
    other_rest = [h for h in other if cat.items[h]["kind"] not in kinds]
    chosen = list(truth)
    for pool in (rivals, same, other_like, other_rest):
        for h in pool:
            if len(chosen) == CANDIDATES:
                break
            if h not in chosen:
                chosen.append(h)
    rng.shuffle(chosen)
    if len({h[:SHORT] for h in chosen}) != len(chosen):
        raise ValueError("short id collision")
    return chosen


def stage(fam, cat, rng, task):
    """Build the task's next payload now; the catalog shows it as "new" until its operation commits.

    Only the task's own operations change its head and stack, so a payload staged after the previous operation is the
    one that operation needs, however other tasks interleave in between."""
    action, src, dst = PATTERNS[task["pattern"]][task["step"]]
    task_id, capsules = task["task_id"], task["capsules"]
    if action == "TASK_DELEGATE":
        parent = digest(capsules[-1]) if capsules else None
        payload = T.capsule(head=fam.tasks[task_id]["head"], parent=parent, issuer=src, task_id=task_id,
                            goal=rng.choice(GOALS), horizon=4 if capsules else 6)
        fields = {"kind": "task_capsule", "task": task_id, "issuer": src,
                  "parent": parent[:SHORT] if parent else "-", "state": "new"}
    else:
        closes = digest(capsules[-1])
        payload = T.record(RECORD_KIND[action], closes, task_id=task_id,
                           body="%s-%d-%d" % (action.lower(), task["index"], task["step"]))
        fields = {"kind": RECORD_KIND[action], "task": task_id, "closes": closes[:SHORT], "state": "new"}
    task.update(action=action, src=src, dst=dst, payload=payload, fields=fields, first=digest(payload))
    cat.add(task["first"], fields)


def attempt(fam, task, chosen, shown, first, second, executed):
    """The model's choice executed: its two candidates (numbers from 1, 0 = none) go into the evidence bundle between
    Family.handoff and the engine. Returns the answer when the operation committed with them, else None (the caller
    then attempts the honest operation, and a task whose honest operation is not committed ends there). Counts
    right commits, wrong commits, refusals of a wrong choice and refusals of a right choice, and each refusal again
    under refusal:<code> by the message code of the Ledger's evaluation, also when the evaluation admitted it."""
    kinds = handoff.EVIDENCE[task["action"]]
    picked = [shown[n - 1] if n else None for n in (chosen["evidence_a"], chosen["evidence_b"])]
    right = picked == [first, second]
    real = fam.engine.evaluate_intent

    def swapped(intent, evidence, who):
        items = []
        for item in evidence["items"]:
            if item["evidence_type"] in kinds:
                digest = picked[kinds.index(item["evidence_type"])]
                if digest is None:
                    continue  # the missing slot: no item of this kind
                item = dict(item, sha256=digest.upper())
            items.append(item)
        return real(intent, dict(evidence, items=items), who)
    fam.engine.evaluate_intent = swapped
    try:
        out = fam.handoff(task["action"], task["task_id"], task["src"], task["dst"], task["payload"])
    finally:
        fam.engine.evaluate_intent = real
    committed = out.get("outcome") == "COMMITTED"
    executed["committed_right" if right and committed else "committed_wrong" if committed else
             "refused_wrong" if not right else "refused_right"] += 1
    if not committed:
        executed["refusal:" + str(out.get("code"))] += 1
    return out if committed else None


def run(tasks, seed, out, first_index=0, plain=False, execute=None, own=False):
    rng = random.Random(seed)
    L = T.L
    rows = {"train": [], "dev": [], "exam": []}
    truth_rows, refusals, ops, short = [], [], 0, 0
    executed = collections.Counter()
    end = first_index + tasks
    with tempfile.TemporaryDirectory(prefix="handoff-evidence-") as tmp:
        for start in range(first_index, end, TASKS_PER_FAMILY):
            fam = handoff.Family(L, Path(tmp) / ("family-%04d" % start), L.FixedClock(T.WHEN))
            cat = Catalog()
            live = []
            for index in range(start, min(start + TASKS_PER_FAMILY, end)):
                task_id = "t%04d-%s" % (index, hashlib.sha256(("%d/%d" % (seed, index)).encode()).hexdigest()[:6])
                fam.open_task(dict(T.OPENING, task_id=task_id, body="opening-%d" % index))
                cat.add(fam.tasks[task_id]["head"], {"kind": "task_opening", "task": task_id})
                task = {"index": index, "task_id": task_id, "pattern": rng.choice(sorted(PATTERNS)), "step": 0,
                        "capsules": [], "seq": 0}
                stage(fam, cat, rng, task)
                live.append(task)
            # The family's tasks run interleaved, each with its next payload already staged.
            while live:
                task = rng.choice(live)
                task_id, action, src, dst, first = (task[k] for k in ("task_id", "action", "src", "dst", "first"))
                state = fam.tasks[task_id]
                second = state["head"] if action == "TASK_DELEGATE" else state["stack"][-1][1]
                shown = candidates(cat, task_id, [first, second], rng)
                views = [cat.view(h) for h in shown]  # what the model is shown: the catalog before the operation
                if plain:  # hashes are code's business: the model answers with a number, truth.jsonl maps it back
                    views = [{k: v for k, v in view.items() if k not in HASH_FIELDS} for view in views]
                if own:  # the task match is code's: a candidate says whether it belongs to this task, not which task
                    views = [dict({k: v for k, v in view.items() if k != "task"}, own=view["task"] == task_id)
                             for view in views]
                if any(views.count(views[shown.index(h)]) > 1 for h in (first, second)):
                    raise ValueError("a true item looks like another candidate")
                in_flight = len(live)
                row_id = "%s-%d" % (task_id, task["step"])
                out_ = None
                if execute is not None and row_id in execute and len(shown) == CANDIDATES:
                    out_ = attempt(fam, task, execute[row_id], shown, first, second, executed)
                if out_ is None:
                    out_ = fam.handoff(action, task_id, src, dst, task["payload"])
                if out_.get("outcome") != "COMMITTED":
                    refusals.append({"task": task_id, "step": task["step"], "action": action, "out": str(out_)[:300]})
                    live.remove(task)
                    continue
                ops += 1
                task["seq"] += 1
                receipt = out_["receipt"]
                cat.add(receipt, {"kind": "receipt", "task": task_id, "action": action, "from": src, "to": dst,
                                  "seq": task["seq"]})
                cat.items[first] = dict(task["fields"], state="used")
                if action == "TASK_DELEGATE":
                    task["capsules"].append(task["payload"])
                else:
                    task["capsules"].pop()
                step = task["step"]
                task["step"] += 1
                if task["step"] < len(PATTERNS[task["pattern"]]):
                    stage(fam, cat, rng, task)
                else:
                    live.remove(task)
                if len(shown) < CANDIDATES:  # too few items in the family catalog to choose from
                    short += 1
                    continue
                row_id = "%s-%d" % (task_id, step)
                instruction = {"op": action, "task": task_id, "from": src, "to": dst}
                split = split_of(task_id)
                rows[split].append({"id": row_id, "instruction": json.dumps(instruction, sort_keys=True),
                                    "candidates": [json.dumps(v, sort_keys=True) for v in views],
                                    "evidence_a": shown.index(first) + 1, "evidence_b": shown.index(second) + 1})
                truth_rows.append({"id": row_id, "split": split, "pattern": task["pattern"], "step": step,
                                   "action": action, "in_flight": in_flight, "evidence_a": first,
                                   "evidence_b": second, "receipt": receipt, "candidates": shown})
    out.mkdir(parents=False, exist_ok=False)
    files = {}
    blind = [{k: r[k] for k in ("id", "instruction", "candidates")} for r in rows["exam"]]
    for name, data in [("train.jsonl", rows["train"]), ("dev.jsonl", rows["dev"]), ("exam.jsonl", rows["exam"]),
                       ("exam-blind.jsonl", blind), ("truth.jsonl", truth_rows)]:
        body = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in data).encode("utf-8")
        (out / name).write_bytes(body)
        files[name] = {"rows": len(data), "sha256": hashlib.sha256(body).hexdigest()}
    manifest = {"card": "ledger_pilot/handoff_evidence/CARD.md", "seed": seed, "tasks": tasks, "first_index": first_index,
                "view": ("plain, without %s" % "/".join(HASH_FIELDS) + ("; own instead of task" if own else ""))
                        if plain else "with hashes",
                "operations": ops, "refusals": refusals, "files": files, "candidates_per_row": CANDIDATES,
                "operations_without_row": short,
                "without_row_reason": "fewer than %d items in the family catalog (first operations of a family)" % CANDIDATES,
                "split_rule": "int(sha256(task_id)[:8], 16) % 10: 0..6 train, 7 dev, 8..9 exam"}
    if execute is not None:
        manifest["executed"] = dict(sorted(executed.items()))
    (out / "manifest.json").write_bytes((json.dumps(manifest, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--tasks", type=int, required=True)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--first", type=int, default=0, help="index of the first task (several runs: disjoint ranges)")
    cli.add_argument("--plain", action="store_true", help="candidates without the hash fields %s" % (HASH_FIELDS,))
    cli.add_argument("--own", action="store_true", help="with --plain: candidates say own (marked by code) instead of "
                                                       "carrying the task id")
    cli.add_argument("--execute", type=Path, help="predictions (id, evidence_a, evidence_b) to execute on the replayed "
                                                  "chains: the same seed, first and view as the dataset they answer")
    args = cli.parse_args()
    if args.own and not args.plain:
        cli.error("--own needs --plain")
    execute = None
    if args.execute:
        execute = {p["id"]: p for p in map(json.loads, args.execute.read_text(encoding="utf-8").splitlines())}
    result = run(args.tasks, args.seed, args.out, args.first, args.plain, execute, args.own)
    if execute is not None:
        # counts; only they show that the predictions were attempted, while an exam.jsonl sha256 equal to that of the
        # answered dataset shows only that the exam was regenerated
        print("executed:", json.dumps(result["executed"], sort_keys=True))
    print(json.dumps({k: result[k] for k in ("tasks", "operations", "operations_without_row", "files")},
                     sort_keys=True))
    print("refusals:", len(result["refusals"]))  # the count of refusals listed in the manifest
