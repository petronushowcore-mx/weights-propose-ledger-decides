"""Re-split make_data parts by FAMILY, so no family catalog is shared between training, development and holdout
(make_data splits by task, and the tasks of one family share its catalog,
so a decoy of a holdout row can be an object of a training task).

A family is the block of TASKS_PER_FAMILY consecutive task indices that make_data runs on one Ledger copy; a part's first
index is a multiple of that size. Rule, declared before the split: int(sha256("family/%d" % (index // 8))[:8], 16) % 10
gives 0..6 train, 7 dev, 8..9 holdout. Every row of a part (its train, dev and exam alike) is regrouped by this rule.

Run: python -B family_split.py OUT_DIR PART_DIR [PART_DIR ...]
Writes train.jsonl, dev.jsonl, holdout.jsonl, holdout-blind.jsonl and manifest.json (rows, SHA-256 of every file, the
number of families in each split, the parts it came from with their manifests' hashes). Refuses a part whose first
index is not a family boundary, a row whose id does not have the form of make_data's ids (a final newline passes),
and any family or task found in two splits.
"""
import hashlib
import json
from pathlib import Path
import re
import sys

TASKS_PER_FAMILY = 8  # a copy of make_data.TASKS_PER_FAMILY; no code compares the two
ID = re.compile(r"^t(\d+)-[0-9a-f]{6}-(\d+)$")
RULE = 'int(sha256("family/%d" % (task_index // 8))[:8], 16) % 10: 0..6 train, 7 dev, 8..9 holdout'


def family_of(row_id):
    m = ID.match(row_id)
    if not m:
        raise ValueError("not a make_data row id: %r" % row_id)
    return int(m.group(1)) // TASKS_PER_FAMILY


def split_of_family(family):
    part = int(hashlib.sha256(("family/%d" % family).encode("utf-8")).hexdigest()[:8], 16) % 10
    return "train" if part <= 6 else "dev" if part == 7 else "holdout"


def split(parts):
    rows = {"train": [], "dev": [], "holdout": []}
    families = {"train": set(), "dev": set(), "holdout": set()}
    sources = []
    for part in parts:
        manifest = json.loads((part / "manifest.json").read_text(encoding="utf-8"))
        if manifest["first_index"] % TASKS_PER_FAMILY:
            raise ValueError("%s starts at %d, not a family boundary" % (part, manifest["first_index"]))
        sources.append({"part": part.name, "seed": manifest["seed"], "first_index": manifest["first_index"],
                        "tasks": manifest["tasks"], "view": manifest["view"],
                        "manifest_sha256": hashlib.sha256((part / "manifest.json").read_bytes()).hexdigest()})
        for name in ("train.jsonl", "dev.jsonl", "exam.jsonl"):
            for line in (part / name).read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                family = family_of(row["id"])
                where = split_of_family(family)
                rows[where].append(row)
                families[where].add(family)
    for a, b in (("train", "dev"), ("train", "holdout"), ("dev", "holdout")):
        if families[a] & families[b]:
            raise ValueError("a family occurs in both %s and %s" % (a, b))
        if {r["id"].rsplit("-", 1)[0] for r in rows[a]} & {r["id"].rsplit("-", 1)[0] for r in rows[b]}:
            raise ValueError("a task occurs in both %s and %s" % (a, b))
    for name in rows:
        rows[name].sort(key=lambda r: r["id"])
    return rows, families, sources


def write(out, rows, families, sources):
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    blind = [{k: r[k] for k in ("id", "instruction", "candidates")} for r in rows["holdout"]]
    for name, data in (("train.jsonl", rows["train"]), ("dev.jsonl", rows["dev"]), ("holdout.jsonl", rows["holdout"]),
                       ("holdout-blind.jsonl", blind)):
        body = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in data).encode("utf-8")
        (out / name).write_bytes(body)
        files[name] = {"rows": len(data), "sha256": hashlib.sha256(body).hexdigest()}
    manifest = {"card": "ledger_pilot/handoff_evidence/CARD-ladder-1.md", "rule": RULE, "files": files,
                "families": {k: len(v) for k, v in families.items()}, "parts": sources}
    (out / "manifest.json").write_bytes((json.dumps(manifest, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return manifest


if __name__ == "__main__":
    out, parts = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    manifest = write(out, *split(parts))
    # row and family counts
    print(json.dumps({"files": {k: v["rows"] for k, v in manifest["files"].items()}, "families": manifest["families"]}))
