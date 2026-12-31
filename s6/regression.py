# measured: exempt -- it asks a released program and prints its counts, and a set whose counts are stored ends it when they come out otherwise
"""The regression of Section 4 is fitted again by its released program and asked the new exam.

    python -B regression.py S1 EXAM OUT.json        S1 is the folder s3/s1 of the release, EXAM the folder of the exam
    python -B regression.py check

Everything about the fit stands in s1_bases.py, its data, its seed and the number of passes, which the development rows pick. The counts on d1t and
on the values slice have to be the stored ones of s1-result.json, else nothing is written. OUT holds the answers as digits, one for each row, in the
order of the rows. No list appointed this question, it was asked after the 23 trainings had been counted.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def program(path):
    spec = importlib.util.spec_from_file_location("s1_bases", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digits(bases, weights, rows):
    """The number of the chosen move for every row, in the order of the rows."""
    return "".join(str(bases.predict_lr(weights, r)) for r in rows)


def main(folder, exam, out):
    folder, exam = Path(folder), Path(exam)
    bases, data = program(folder / "s1_bases.py"), folder / "data"
    stored = json.loads((folder / "s1-result.json").read_text(encoding="utf-8"))
    model_row = bases.functions(str(data / "ladder.py"), bases.LADDER, ("model_row",), {"json": json, "FIELDS": ("evidence_a", "evidence_b")})["model_row"]
    mask = bases.functions(str(data / "ladder2.py"), bases.LADDER2, ("menu_mask",), {})["menu_mask"]
    train, dev = (bases.prepare(bases.load(str(data), name), mask, model_row) for name in ("d1-train", "d1-dev"))
    fit = bases.fit_lr(train, "decision", dev)
    if {k: fit[k] for k in ("epoch", "dev_right", "dev_total")} != stored["fits"]["rung2/decision"]["lr"]:
        sys.exit("REFUSED: another fit than the stored one")
    for name, pinned in (("d1t", "d1t-holdout"), ("values", "values")):
        rows = bases.prepare(bases.load(str(data), pinned), mask, model_row)
        right = sum(int(d) == r[1]["decision"] for d, r in zip(digits(bases, fit["w"], rows), rows, strict=True))
        if (right, len(rows)) != tuple(stored["tests"][name]["lr"][k] for k in ("right", "total")):
            sys.exit("REFUSED: %d of %d right on %s, stored are other counts" % (right, len(rows), name))
    raw = (exam / "rows.jsonl").read_bytes()
    asked = bases.prepare([json.loads(x) for x in raw.decode("utf-8").splitlines()], mask, model_row)
    said = {"program_sha256": hashlib.sha256((folder / "s1_bases.py").read_bytes()).hexdigest(), "passes": fit["epoch"], "rows_sha256": hashlib.sha256(raw).hexdigest(),
            "answers": digits(bases, fit["w"], asked)}
    Path(out).write_text(json.dumps(said, indent=1) + "\n", encoding="ascii", newline="\n")
    print("regression: %d passes, %d rows of the new exam answered" % (fit["epoch"], len(asked)))
    return 0


def check():
    class Bases:
        @staticmethod
        def predict_lr(weights, row):
            return weights[row]
    ok = digits(Bases, {"a": 2, "b": 1}, ["a", "b", "a"]) == "212"
    print("regression check:", "ok" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(check() if sys.argv[1:] == ["check"] else main(*sys.argv[1:]))
