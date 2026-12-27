"""Code table for the handoff evidence task: the control for the exam.

The rule a specialist has to learn, written as code over the candidate facts:
- evidence_a: the object of this task in state "new" whose kind fits the operation (task_capsule for TASK_DELEGATE,
  result_record for RESULT_RETURN, escalation_record for TASK_ESCALATE);
- evidence_b: for TASK_DELEGATE the holder receipt, the receipt of this task with the highest seq or, with no receipt
  yet, the task opening; for RESULT_RETURN and TASK_ESCALATE the delegation receipt, the TASK_DELEGATE receipt of this
  task whose "to" is the operation's "from", highest seq.
"Of this task": the candidate's task equals the instruction's, or, in the --own view, the candidate says own.
Run: python -B table.py FILE.jsonl  -> prints rows, whole operations right, and per field; exit 1 if any row is wrong.
"""
import json
import sys

KIND = {"TASK_DELEGATE": "task_capsule", "RESULT_RETURN": "result_record", "TASK_ESCALATE": "escalation_record"}


def choose(row):
    op = json.loads(row["instruction"])
    cands = [json.loads(c) for c in row["candidates"]]
    mine = [(i, c) for i, c in enumerate(cands) if (c["own"] if "own" in c else c.get("task") == op["task"])]
    a = [i for i, c in mine if c["kind"] == KIND[op["op"]] and c.get("state") == "new"]
    receipts = [(c["seq"], i) for i, c in mine if c["kind"] == "receipt"]
    if op["op"] == "TASK_DELEGATE":
        opening = [i for i, c in mine if c["kind"] == "task_opening"]
        b = [max(receipts)[1]] if receipts else opening
    else:
        b = [max((c["seq"], i) for i, c in mine
                 if c["kind"] == "receipt" and c["action"] == "TASK_DELEGATE" and c["to"] == op["from"])[1]]
    return (a[0] if len(a) == 1 else None), (b[0] if len(b) == 1 else None)


def score(rows):
    whole = field_a = field_b = 0
    for row in rows:
        a, b = (0 if x is None else x + 1 for x in choose(row))  # labels number candidates from 1, 0 = none
        field_a += a == row["evidence_a"]
        field_b += b == row["evidence_b"]
        whole += (a, b) == (row["evidence_a"], row["evidence_b"])
    return {"rows": len(rows), "whole": whole, "evidence_a": field_a, "evidence_b": field_b}


if __name__ == "__main__":
    rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]
    result = score(rows)
    print(json.dumps(result, sort_keys=True))
    sys.exit(0 if result["whole"] == result["rows"] else 1)
