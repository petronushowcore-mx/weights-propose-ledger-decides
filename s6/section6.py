"""The check of Section 6 of the paper. It counts anew from the stored answers of the models, from the stored outcomes of the hand-offs on copies and from the records of
the runs, and compares the text with the counts.

    NC25OL_ROOT=... COURA_ROOT=... python -B section6.py --data DIR --archive DIR [--paper PAPER.md] [--exam-again N] [--copies-again N]
                                                         [--regression-again]

DIR of --data holds runs.json, WEIGHTS.txt, block.json with the header of the block, weights, rows, keys, exam, answers, second, published, outside, copies,
regression.json, counts.json, report.json and rows.json, large files packed with gzip, and --archive the folder archive/5-data/data-d1 with the reference histories of the values slice.
Without --exam-again the exam is read a second time and not made again. Without --copies-again the outcomes of the hand-offs on copies are the stored
ones, and without --regression-again the answers of the regression of Section 4 are the stored ones. That the saved models give the stored answers is not asked here.
sweep.py and outside.py ask them again.
One line is printed per check, and the program ends with 1 when one of them fails. Some checks make a result anew and compare it with the stored one, and the checks after them
take the stored one. The others hold fields and checksums of the stored records against each other and against the files. A file that one of the programs refuses, or that is missing, gives a red line with the reason. When no check can go on from there, this is the line
"the checks came to their end", and the checks that were to follow are not made. The last line counts the red ones. Below a red check of the paper stand the places that it misses,
nine at most.
"""
import argparse
import contextlib
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile

HERE = Path(__file__).resolve().parent
for place in (HERE, HERE.parent / "s4"):
    if (place / "fresh_exam.py").is_file():
        sys.path.insert(0, str(place))
        break
import chapter  # noqa: E402
import copies  # noqa: E402
import fresh_exam  # noqa: E402
import open_rows  # noqa: E402
import regression  # noqa: E402
import report  # noqa: E402

MODELS, AHEAD = 92, 72


def unpacked(data, home):
    """A plain copy of the folder without its folders of weights, every .gz without its packing."""
    for path in sorted(p for p in data.rglob("*") if p.is_file() and "weights" not in p.relative_to(data).parts[:-1]):
        target = home / path.relative_to(data)
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as packed, target.with_suffix("").open("wb") as plain:
                shutil.copyfileobj(packed, plain)
        else:
            shutil.copyfile(path, target)
    return home


def frozen_list(text):
    """-> the height of the exam's block, the newest block of that moment and the checksums, model by model."""
    height = int(re.search(r"^The new exam is made from the hash of the Bitcoin block at height (\d+)\.$", text, re.M).group(1))
    newest = int(re.search(r"^When this list was written the newest block was (\d+) with the hash [0-9a-f]{64}\.$", text, re.M).group(1))
    sums = dict(reversed(line.split("  ", 1)) for line in text.splitlines() if re.match(r"[0-9a-f]{64}  ", line))
    return height, newest, sums


def list_agrees(text, runs):
    """The list names every saved model of every run with the checksum that the record of the run gives for it, and a block at least AHEAD above the newest one that it names."""
    height, newest, sums = frozen_list(text)
    recorded = {"%s/%s" % (r["name"], point): sha for r in runs for point, sha in r["weights"].items()}
    return len(sums) == MODELS and sums == recorded and height >= newest + AHEAD


def files_agree(folder, sums):
    """Which .pt files of the list are missing under FOLDER, which ones there the list does not name and which ones have another checksum."""
    there = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*.pt")}
    return sorted(set(there) ^ set(sums) | {n for n, p in there.items() if n in sums and report.digest(p) != sums[n]})


def parameters(path):
    """How many parameters a file of weights holds, from the shapes in its head."""
    with path.open("rb") as file:
        head = json.loads(file.read(int.from_bytes(file.read(8), "little")))
    return sum(math.prod(part["shape"]) for name, part in head.items() if name != "__metadata__")


def networks_agree(folder, answers, table):
    """Has every file of the outside series the name and the checksum that the stored ANSWERS give, with as many parameters as the TABLE says, and is none missing and none too many?"""
    files = [p for p in folder.rglob("*") if p.is_file()]
    there = {p.relative_to(folder).with_suffix("").as_posix(): p for p in files}
    with table.open(encoding="utf-8-sig", newline="") as file:
        sizes = {chapter.network(r): int(r["params"]) for r in csv.DictReader(file)}
    return (len(files) == len(there) and {name: report.digest(p) for name, p in there.items()} == {a["checkpoint"]: a["sha256"] for a in report.lines(answers)}
            and {name: parameters(p) for name, p in there.items()} == sizes)


def header_hash(b):
    """The hash of a block as the chain makes it, from the six fields of its header."""
    head = struct.pack("<I", b["version"]) + bytes.fromhex(b["previousblockhash"])[::-1] + bytes.fromhex(b["merkle_root"])[::-1] + struct.pack("<III", b["timestamp"], b["bits"], b["nonce"])
    return hashlib.sha256(hashlib.sha256(head).digest()).digest()[::-1].hex()


def block_agrees(exam, height, block):
    """EXAM is what the exam says of its block. The list has to name the same height, and the hash has to be that of the header and to lie below 2 to the power of 177, which is a
    little less than the target of this block. A made-up header with such a hash would cost the work of a real one."""
    made = header_hash(block)
    return exam["height"] == block["height"] == height and exam["hash"] == block["id"] == made and int(made, 16) < 2 ** 177


def steps_agree(counts, runs):
    """Does every line of the counts name the step that the name of its saved point says, and that of a scored point the scored step of its run?"""
    scored = {r["name"]: r["best_step"] for r in runs}
    return all(c["step"] == (scored[name] if point == "best.pt" else int(point[5:10])) for c in counts for name, point in [c["checkpoint"].split("/")])


def open_sets_differ(data, home):
    """The blind rows and the keys of the five sets that were released before the series, made again from DATA -> the sets that differ from the stored ones in HOME."""
    theirs, out = open_rows.simulator(), []
    for name, file in open_rows.SETS.items():
        rows = open_rows.rows_of(data / (file + ".jsonl.gz"))
        blind = [{k: r[k] for k in ("id", "instruction", "candidates")} for r in rows]
        if blind != report.lines(home / "rows" / (name + ".jsonl")) or [open_rows.key_of(r, name, theirs) for r in rows] != report.lines(home / "keys" / (name + ".jsonl")):
            out.append(name)
    return out


def models_of_copies(answers, sets, moves, points=("best.pt",)):
    """The table of copies.py, made anew from the answers and the outcome of each pair of row and move. SETS gives rows, key and
    the checksum of the rows for each set. MOVES has to hold every hand-off that these models chose wrongly once and no other, or there is no table."""
    outcomes, chosen = {(m["id"], m["action"], m["to"]): m for m in moves}, set()
    out = []
    for line in report.answer_lines(answers, {n: s[2] for n, s in sets.items()}, others=True):
        if line["mode"] == "plain" and line["checkpoint"].split("/")[-1] in points:
            rows, key, _sha = sets[line["set"]]
            bad = copies.bad_moves(rows, key, line["answers"])
            chosen |= {m for m in bad if m[1] != "WORK"}
            if not chosen <= outcomes.keys():
                return []
            kinds = [copies.kind_of(m, outcomes) for m in bad]
            out.append({"checkpoint": line["checkpoint"], "set": line["set"], "infeasible": len(bad),
                        **{k: kinds.count(k) for k in set(kinds)}})
    return sorted(out, key=lambda r: (r["checkpoint"], r["set"])) if len(moves) == len(chosen) else []


def quietly(call, *args):
    """The result of one of the other programs, with its own lines kept back. When it refuses a file, the reason stands in the place of its last line."""
    kept = io.StringIO()
    try:
        with contextlib.redirect_stdout(kept):
            code = call(*args)
    except (SystemExit, ValueError) as refused:
        return 1, str(refused)
    return code, (kept.getvalue().strip().splitlines() or [""])[-1]


def run(args):
    failed = []

    def line(name, ok, shown=""):
        print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if shown == "" else "  %s" % (shown,)), flush=True)
        if not ok:
            failed.append(name)
    try:
        every_check(args, line)
    except (Exception, SystemExit) as reason:
        line("the checks came to their end", False, "%s: %s" % (type(reason).__name__, reason))
    print("section 6: %d checks failed" % len(failed))  # measured: exempt, a check compares something made anew with the stored one, or a file with its checksum
    return 1 if failed else 0


def every_check(args, line):
    with tempfile.TemporaryDirectory(prefix="section6-") as tmp:
        home = unpacked(args.data, Path(tmp) / "data")
        runs = json.loads((home / "runs.json").read_text(encoding="utf-8"))
        text = (home / "WEIGHTS.txt").read_text(encoding="utf-8")
        height, newest, sums = frozen_list(text)
        line("the list names the %d saved models with the checksums that the records of their runs give, and a block at least %d above the newest one" % (MODELS, AHEAD), list_agrees(text, runs), (height, newest))
        differ = files_agree(args.data / "weights", sums)
        line("the .pt files among the released weights are the %d of the list with its checksums" % MODELS, not differ, differ[:3] or len(sums))
        exam = home / "exam"
        manifest, key = fresh_exam.opened(exam)
        line("the exam names the block of the list, and the hash that it names is that of the block's own header and lies below 2 to the power of 177",
             block_agrees(manifest["block"], height, json.loads((home / "block.json").read_text(encoding="ascii"))), manifest["block"]["hash"])
        training = args.archive.parents[2] / "s3/s1/data"
        packs = [training / (n + ".jsonl.gz") for n in ("d1-train", "d1-dev", "r1-train", "r1-dev")]
        code, said = quietly(fresh_exam.verify, argparse.Namespace(exam=exam, train=packs[0], texts=packs))
        inside = all(type(k["decision"]) is int and 1 <= k["decision"] <= len(k["feasible"]) for k in key)
        line("the second reading of the exam finds nothing wrong, and every right answer is a place in its menu", code == 0 and inside, said)
        differ = open_sets_differ(training, home)
        line("the rows and keys of the %d older sets, made again from the released data" % len(open_rows.SETS), not differ, ", ".join(differ or open_rows.SETS))
        reader = report.lines(home / "rows/reader.jsonl"), report.lines(home / "keys/reader.jsonl")
        try:
            differ = chapter.against_the_rules(*reader)
        except ValueError as reason:
            differ = [str(reason)]
        line("the key of the reader's set has the feasible moves of the family's rules, and every right answer is one of them", not differ, differ[:3] or len(reader[0]))
        answers = sorted((home / "answers").glob("*.jsonl"))
        code, said = quietly(report.count, argparse.Namespace(answers=answers, keys=home, exam=exam, out=Path(tmp) / "counts.json"))
        line("the counts, made anew from the answers", code == 0 and (Path(tmp) / "counts.json").read_bytes() == (home / "counts.json").read_bytes(), said)
        counts = json.loads((home / "counts.json").read_text(encoding="utf-8"))
        line("every line of the counts names the step that the name of its saved point or the record of its run says", steps_agree(counts, runs))
        code, said = quietly(report.compare, argparse.Namespace(counts=home / "counts.json", runs=home / "runs.json", out=Path(tmp) / "report.json"))
        line("the comparisons, made anew from the counts and the records of the runs", code == 0 and (Path(tmp) / "report.json").read_bytes() == (home / "report.json").read_bytes(), said)
        rows = {"values": home / "rows/values.jsonl", "fresh": exam / "rows.jsonl"}
        sets = {"values": (report.lines(rows["values"]), report.lines(home / "keys/values.jsonl"), report.digest(rows["values"])),
                "fresh": (report.lines(rows["fresh"]), key, report.digest(rows["fresh"]))}
        moves, models = report.lines(home / "copies/moves.jsonl"), json.loads((home / "copies/models.json").read_text(encoding="utf-8"))
        line("the outcomes on copies, one for each infeasible hand-off that a model chose, joined anew to the answers", models_of_copies(answers, sets, moves) == models, len(moves))
        stored = json.loads((home / "rows.json").read_text(encoding="utf-8"))
        try:
            counted = chapter.rows_of_files(exam, answers, home / "second/fresh.jsonl", home / "copies/moves.jsonl", packs[0], home / "WEIGHTS.txt", home / "block.json", home, home / "published",
                                            home / "regression.json", home / "outside")
            shown = counted["block"]
        except (ValueError, SystemExit) as reason:
            counted, shown = None, reason
        line("the rows counted one by one, made anew", counted == stored, shown)
        released = {"%s/best.pt" % p.parent.name: report.digest(p) for p in (args.archive.parents[2] / "weights").glob("G0-s*/best.pt")}
        line("the stored answers of the two published models name the checksums of the released files", released == {name: m["sha256"] for name, m in stored["published"].items()}, len(released))
        line("the outside networks have the names and the checksums that the stored answers give, none more and none fewer, and are as large as their table says",
             networks_agree(args.data / "outside/weights", home / "outside/answers.jsonl", home / "outside/scores.csv"), stored["outside"]["networks"])
        if args.regression_again:
            code, said = quietly(regression.main, training.parent, exam, Path(tmp) / "regression.json")
            line("the regression fitted and asked again", code == 0 and (Path(tmp) / "regression.json").read_bytes() == (home / "regression.json").read_bytes(), said)
        if args.exam_again:
            code, said = quietly(fresh_exam.again, argparse.Namespace(exam=exam, processes=args.exam_again))
            line("the exam made again from the hash of the block", code == 0, said)
        if args.copies_again:
            out = Path(tmp) / "copies"
            code, said = quietly(copies.run, argparse.Namespace(answers=answers, sets=["values", "fresh"], archive=args.archive, keys=home, exam=exam,
                                                                runs=home / "runs.json", points=["best.pt"], out=out, processes=args.copies_again))
            line("the hand-offs run again on copies", code == 0 and (out / "moves.jsonl").read_bytes() == (home / "copies/moves.jsonl").read_bytes(), said)
        if args.paper:
            try:
                wanted = chapter.wanted_of(chapter.Facts(counts, json.loads((home / "report.json").read_text(encoding="utf-8")), models, stored))
                absent = chapter.missing(args.paper.read_text(encoding="utf-8"), wanted)
                shown = "%d of %d" % (len(wanted) - len(absent), len(wanted))
            except ValueError as reason:  # words of a passage that the counts can decide do not hold for them
                absent, shown = [], reason
            line("the tables and the set passages, filled with the values counted here, stand in the paper once, each in its section", not absent and isinstance(shown, str), shown)
            for one in absent[:9]:
                print("     " + one)


def processes(text):
    if int(text) < 1:
        raise argparse.ArgumentTypeError("a check that is made again needs at least one process")
    return int(text)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--paper", type=Path)
    cli.add_argument("--exam-again", type=processes, metavar="PROCESSES")
    cli.add_argument("--copies-again", type=processes, metavar="PROCESSES")
    cli.add_argument("--regression-again", action="store_true")
    return run(cli.parse_args())


if __name__ == "__main__":
    sys.exit(main())
