"""The tables of the section on the 23 trainings, written from the counts, and the check that the text holds them.

    python -B chapter.py rows   --exam DIR --answers FILE... --second FILE --moves moves.jsonl --train d1-train.jsonl.gz --weights WEIGHTS.txt
                                --block block.json --sets DIR --published DIR --regression FILE --outside DIR --out rows.json
    python -B chapter.py tables --counts counts.json --report report.json --copies models.json --rows rows.json
    python -B chapter.py text   --counts counts.json --report report.json --copies models.json --rows rows.json --paper PAPER.md
    python -B chapter.py check

ROWS counts what the report does not hold, row by row, and the answers of the two published models, of the regression of Section 4 and of the outside networks. TABLES prints the tables and the sentences. TEXT asks that every table with all
its lines in their order, and every sentence of SENTENCES with its numbers filled in from the counts, stands in the paper exactly once, all but those of ELSEWHERE in
Section 6, and names each one that does not. Where a sentence breaks its line does not matter. What a sentence says of the machines, of the order of the events and of the training of the outside
networks is not counted here and rests on the authors' records.
"""
import argparse
from collections import Counter
import contextlib
import csv
import datetime
import gzip
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import re
import statistics
import sys
import tempfile

HERE = Path(__file__).resolve().parent
for place in (HERE, HERE.parent / "s4"):
    if (place / "fresh_exam.py").is_file():
        sys.path.insert(0, str(place))
        break
import fresh_exam  # noqa: E402
import open_rows  # noqa: E402

ARMS = ("grown", "scratch", "noreplay")
ARM_NAMES = {"grown": "grown", "scratch": "from random weights", "noreplay": "grown, no replay"}
CELL_NAMES = {"known-plain": ("known", "as in training"), "known-number": ("known", "a number no training row has"),
              "known-role": ("known", "another one from 4 to 15 while the root holds the task"), "new-plain": ("new", "as in training"),
              "new-number": ("new", "a number no training row has"), "new-role": ("new", "another one from 4 to 15 while the root holds the task")}
WAY_NAMES = {"plain": "as written", "word": "a known goal", "vote": "vote over the menu's shifts", "word-vote": "both"}
KINDS = ("right", "feasible", "infeasible")
SMALL = "no one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()


def word(n):
    """A number of models or of pairs, written out up to twenty, and thirty."""
    return SMALL[n] if n < len(SMALL) else "thirty" if n == 30 else number(n)


def number(n):
    return "{:,}".format(n)


def listed(names):
    """a, b and c"""
    names = [str(n) for n in names]
    return " and ".join(filter(None, [", ".join(names[:-1]), names[-1]]))


def signed(n):
    return ("\u2212" if n < 0 else "") + number(abs(n))


def three(p):
    return "%.3f" % p


def share(mean):
    """A mean of whole numbers with one digit after the point."""
    return "{:,.1f}".format(mean)


def row(*cells):
    return "| %s |" % " | ".join(str(c) for c in cells)


def table(head, body):
    return [row(*head), "|" + "---|" * len(head), *(row(*b) for b in body)]


def kind_of(k, digit):
    choice = int(digit)
    if not 1 <= choice <= len(k["feasible"]):
        raise ValueError("an answer %s is no place of its menu" % digit)
    return "right" if choice == k["decision"] else "feasible" if k["feasible"][choice - 1] else "infeasible"


def state(row):
    """What a row shows, without the order of its menu."""
    return row["instruction"], tuple(sorted(row["candidates"]))


def rows_facts(rows, key, training, answers, moves, listed_blocks):
    """ROWS and KEY are the new exam, TRAINING the rows that rung 2 was learned from, ANSWERS `{(checkpoint, mode): digits}` of the scored models with
    replay, MOVES the outcomes on copies. -> how many rows of each cell show a state of a training row, how the answers of each model change
    when both ways are used, and how the hand-offs ended."""
    if any(k["cell"].endswith("-role") and not 4 <= json.loads(r["instruction"])["remaining"] <= 15 for r, k in zip(rows, key)):
        raise ValueError("a row of the two cells named for the root has fewer than 4 or more than 15 steps left")
    known = {state(r) for r in training}
    changes = {}
    for (checkpoint, mode), digits in sorted(answers.items()):
        if mode == "word-vote":
            before = answers[checkpoint, "plain"]
            if not len(key) == len(before) == len(digits):
                raise ValueError("%s has not answered every row" % checkpoint)
            changes[checkpoint] = {"%s to %s" % pair: n for pair, n in sorted(Counter((kind_of(k, a), kind_of(k, b)) for k, a, b in zip(key, before, digits)).items())}
    of_exam = {r["id"] for r in rows}
    ends = Counter(("fresh" if m["id"] in of_exam else "values") + " " + end_of(m) for m in moves)
    return {"repeated": dict(sorted(Counter(k["cell"] for r, k in zip(rows, key) if state(r) in known).items())), "changes": changes, "hand_offs": dict(sorted(ends.items())),
            "block": dict(zip(("exam", "newest", "time"), listed_blocks))}


REFUSAL = "code EXECUTION_DENIED"


def end_of(move):
    """How a hand-off ended on its copy. REFUSAL is the one code with which the family's code refuses. An escalation of a task with no part left is not sent, copies.py gives it its outcome. Any other outcome is not known here, and none
    is a refusal when the state has changed."""
    if move["outcome"] == "COMMITTED":
        return "committed"
    if move["state_changed"]:
        raise ValueError("%s of %s changed the state without a commit" % (move["action"], move["id"]))
    if move["outcome"] == REFUSAL:
        return "refused"
    if (move["action"], move["outcome"]) != ("TASK_ESCALATE", "ERROR no part left"):
        raise ValueError("%s of %s ended with %s" % (move["action"], move["id"], move["outcome"]))
    return "not sent"


def several_moves(rows, key):
    """-> in how many rows different moves of the menu are feasible, and in how many of these the right one is not the first feasible one."""
    several = later = 0
    for r, k in zip(rows, key, strict=True):
        feasible = [c for c, ok in zip(r["candidates"], k["feasible"], strict=True) if ok]
        if len(set(feasible)) > 1:
            several += 1
            later += r["candidates"][k["decision"] - 1] != feasible[0]
    return {"rows": several, "right_one_not_first": later}


def feasible_moves(row, theirs):
    """Which moves of the menu are feasible. Both predicates are asked, the one that was written apart and THEIRS of the family's code, and they have to agree."""
    facts, moves = json.loads(row["instruction"]), [json.loads(c) for c in row["candidates"]]
    flags = [open_rows.feasible(facts, m["action"], m["to"]) for m in moves]
    if flags != [bool(theirs(facts, (m["action"], m["to"]))) for m in moves]:
        raise ValueError("the two feasibility predicates differ at %s" % row["instruction"])
    return flags


def single_moves(training, theirs=None):
    """In how many rows the rules of the family leave one feasible move of the menu."""
    theirs = theirs or open_rows.simulator()
    return sum(sum(feasible_moves(r, theirs)) == 1 for r in training)


def against_the_rules(rows, key):
    """-> the names of the rows whose KEY has other feasible moves than the rules, or a right answer that is not one of them."""
    theirs = open_rows.simulator()
    return [r["id"] for r, k in zip(rows, key, strict=True) if r["id"] != k["id"] or feasible_moves(r, theirs) != [bool(x) for x in k["feasible"]]
            or not 1 <= k["decision"] <= len(k["feasible"]) or not k["feasible"][k["decision"] - 1]]


def lines(path):
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt", encoding="utf-8") as file:
        return [json.loads(x) for x in file]


def once_each(answers):
    """`{(checkpoint, checksum of its weights, checksum of the rows, way): digits}` of the answers to the new exam. No name stands there twice."""
    out = {}
    for a in answers:
        if a["set"] == "fresh":
            name = a["checkpoint"], a["sha256"], a["rows_sha256"], a["mode"]
            if name in out:
                raise ValueError("%s answered the exam twice in the way %s" % (a["checkpoint"], a["mode"]))
            out[name] = a["answers"]
    return out


def every_way(said, points, rows):
    """SAID is what `once_each` gives of one machine. Each of the POINTS, `(name, checksum of its weights)`, has to have an answer to each of the ROWS rows in each of the four ways."""
    if {(name, weights, way) for name, weights, _rows, way in said} != {(*point, way) for point in points for way in WAY_NAMES} or len(said) != len(points) * len(WAY_NAMES) or {*map(len, said.values())} != {rows}:
        raise ValueError("the answers to the exam are not those of every saved point of the list in each of the four ways")
    return said


def every_order_in_its_menu(answers, place):
    """In the way `orders` report.py does not ask whether an answer is a place of its menu. PLACE holds the rows and the keys."""
    import report
    menus = {}
    for a in answers:
        if a["mode"] == "orders":
            if a["set"] not in menus:
                menus[a["set"]] = [len(flags) for flags in report.sorted_states(*(lines(place / part / (a["set"] + ".jsonl")) for part in ("rows", "keys")))]
            if any(not 1 <= int(d) <= n for n, group in zip(menus[a["set"]], a["answers"].split(), strict=True) for d in group):
                raise ValueError("%s gave in some order an answer that is no place of its menu" % a["checkpoint"])
            if [len(group) for group in a["answers"].split()] != [math.factorial(n) for n in menus[a["set"]]]:
                raise ValueError("%s has no answer to some order of a menu" % a["checkpoint"])


def every_item_of_the_task(answers, place):
    """On rung 1 report.py counts a pair with an item that the mask has taken out as a wrong one. PLACE holds the rows. Every item of a pair has to be one of the task's own candidates."""
    own = {}
    for a in answers:
        if a["set"] in open_rows.RUNG1:
            if a["set"] not in own:
                own[a["set"]] = [{i for i, c in enumerate(r["candidates"], 1) if json.loads(c)["own"]} for r in lines(place / "rows" / (a["set"] + ".jsonl"))]
            if any(int(d) not in own[a["set"]][i // 2] for i, d in enumerate(a["answers"])):
                raise ValueError("%s chose an item on %s that is none of the task's own" % (a["checkpoint"], a["set"]))


def of_second(first, second):
    """FIRST and SECOND are `{(checkpoint, checksum of its weights, checksum of the rows, way): digits}` of two machines -> how many answers both gave, and how many differ."""
    if first.keys() != second.keys() or any(len(first[k]) != len(second[k]) for k in first):
        raise ValueError("the lines of the two machines have other keys or lengths")
    return {"answers": sum(map(len, first.values())), "different": sum(a != b for k in first for a, b in zip(first[k], second[k]))}


def of_published(folder, sets):
    """FOLDER holds the answers of the two published models, SETS the open sets. -> how their choices change with the order of the menu and with the
    form of the input. The changed rows are written anew."""
    import report
    import variants
    with tempfile.TemporaryDirectory(prefix="published-") as tmp, contextlib.redirect_stdout(io.StringIO()):
        tmp, counts = Path(tmp), {}
        variants.make(sets, tmp)
        for name, place in (("answers", sets), ("answers-known", tmp / "known"), ("answers-reversed", tmp / "reversed")):
            report.count(argparse.Namespace(answers=[folder / (name + ".jsonl")], keys=place, exam=None, out=tmp / "counts.json"))
            every_order_in_its_menu(lines(folder / (name + ".jsonl")), place)
            every_item_of_the_task(lines(folder / (name + ".jsonl")), place)
            for r in json.loads((tmp / "counts.json").read_text(encoding="utf-8")):
                counts[name, r["checkpoint"], r["set"], r["mode"]] = r
    one_file_each(counts.values())
    out = {}
    for model in ("G0-s1/best.pt", "G0-s2/best.pt"):
        written, known = (counts[name, model, "values", "orders"]["orders"] for name in ("answers", "answers-known"))
        d1t, values = (counts["answers", model, name, "plain"] for name in ("holdout", "values"))
        out[model] = {"sha256": d1t["sha256"], "states": written["states"], "changing": written["changing"], "states_with_known_goal": known["states"], "changing_with_known_goal": known["changing"],
                      "d1t_wrong": d1t["rows"] - d1t["right"], "values_wrong": values["rows"] - values["right"], "with_each_goal": with_each_goal(folder, sets, model), "with_every_order": with_every_order(folder, sets, model), "d1t_infeasible_with_facts_reversed": counts["answers-reversed", model, "holdout-facts", "plain"]["infeasible"]}
    return out


def with_each_goal(folder, sets, model):
    """The answers of a published model to the values slice when every goal is replaced by one goal of the training rows, for each of these goals. -> how many of them there are, which
    numbers of right and of infeasible answers occur with them, whether the infeasible ones stand in the same rows with every goal, in how many of these rows the answer is infeasible as written, too, which goal
    the others have as written, and who holds which part there with how many steps left."""
    import variants
    key, facts = lines(sets / "keys/values.jsonl"), [json.loads(r["instruction"]) for r in lines(sets / "rows/values.jsonl")]
    kinds = {name: {a["set"]: [kind_of(k, d) for k, d in zip(key, a["answers"], strict=True)] for a in lines(folder / (name + ".jsonl"))
                    if (a["checkpoint"], a["mode"]) == (model, "plain") and a["set"].startswith("values")} for name in ("answers", "answers-known")}
    written, known = kinds["answers"]["values"], [kinds["answers-known"]["values-" + goal] for goal in variants.GOALS]
    there = [i for i, kind in enumerate(known[0]) if kind == "infeasible"]
    return {"goals": len(known), "right": sorted({some.count("right") for some in known}), "infeasible": sorted({some.count("infeasible") for some in known}), "infeasible_as_written": written.count("infeasible"),
            "same_rows": all([i for i, kind in enumerate(some) if kind == "infeasible"] == there for some in known), "as_written_too": sum(written[i] == "infeasible" for i in there),
            "goals_of_the_others": sorted({facts[i]["goal"] for i in there if written[i] != "infeasible"}), "states": [list(s) for s in sorted({(facts[i]["holder"], facts[i]["part"], facts[i]["remaining"]) for i in there})]}


def with_every_order(folder, sets, model):
    """The distinct states of the values slice with a known goal, each asked in every order of its menu. -> how many orders there are, the states in which some order gives an infeasible
    move, each with who holds which part there and how many steps are left, how many orders it has and how many of them do, which moves these are and in which places of the menu they stand
    then, and whether a row with this state gets an infeasible answer in its written order, and at last whether every state with such a row is among them. The written order has to
    give one answer in both ways of asking."""
    import variants
    rows, key = [variants.with_goal(r, variants.GOALS[0]) for r in lines(sets / "rows/values.jsonl")], lines(sets / "keys/values.jsonl")
    said = {a["mode"]: a["answers"] for a in lines(folder / "answers-known.jsonl") if (a["checkpoint"], a["set"]) == (model, "values") and a["mode"] in ("plain", "orders")}
    states, written = {}, set()
    for r, k in zip(rows, key, strict=True):
        menu = sorted(r["candidates"])
        states.setdefault((r["instruction"], tuple(menu)), {menu.index(c) for c, may in zip(r["candidates"], k["feasible"]) if may})
    groups, there = dict(zip(states, said["orders"].split(), strict=True)), []
    for r, answer in zip(rows, said["plain"], strict=True):
        menu = sorted(r["candidates"])
        state, order = (r["instruction"], tuple(menu)), tuple(menu.index(c) for c in r["candidates"])
        chosen = order[int(answer) - 1]
        if int(groups[state][list(itertools.permutations(range(len(menu)))).index(order)]) - 1 != chosen:
            raise ValueError("%s answers a row of the values slice otherwise when every order is asked" % model)
        if chosen not in states[state]:
            written.add(state)
    for (instruction, menu), group in groups.items():
        orders = list(zip(itertools.permutations(range(len(menu))), group, strict=True))
        bad = [(menu[int(d) - 1], order.index(int(d) - 1) + 1) for order, d in orders if int(d) - 1 not in states[instruction, menu]]
        if bad:
            facts = json.loads(instruction)
            there.append({"state": [facts["holder"], facts["part"], facts["remaining"]], "menu": len(menu), "orders": len(orders), "infeasible": len(bad), "moves": sorted({json.loads(c)["action"] for c, _p in bad}),
                          "places": sorted({p for _c, p in bad}), "written": (instruction, menu) in written})
    return {"orders": sum(map(len, groups.values())), "there": there, "all_written": len(written) == sum(t["written"] for t in there)}


def one_file_each(lines_of_models):
    """Lines under the same name of a model have to give the same checksum of its weights."""
    files = {}
    for one in lines_of_models:
        if files.setdefault(one["checkpoint"], one["sha256"]) != one["sha256"]:
            raise ValueError("the lines of %s give two checksums of weights" % one["checkpoint"])


def published_on_exam(answers, raw, key):
    """ANSWERS are lines of the two published models, RAW the bytes of the exam's rows. -> how many answers of each kind they give for every way of code, and
    how many right ones are no longer right when both ways are used."""
    if any(a["set"] != "fresh" or a["rows_sha256"] != hashlib.sha256(raw).hexdigest() for a in answers):
        raise ValueError("a line of the published models names another set or another checksum of the rows")
    one_file_each(answers)
    once_each(answers)
    out = {}
    for a in answers:
        kinds = Counter(kind_of(k, d) for k, d in zip(key, a["answers"], strict=True))
        out.setdefault(a["checkpoint"], {"sha256": a["sha256"]})[a["mode"]] = {kind: kinds[kind] for kind in KINDS}
    given = {(a["checkpoint"], a["mode"]): a["answers"] for a in answers}
    for name, said in out.items():
        said["right_ones_lost"] = sum(int(a) == k["decision"] != int(b) for k, a, b in zip(key, given[name, "plain"], given[name, "word-vote"]))
    return out


def of_regression(said, raw, key):
    """SAID is what regression.py wrote, RAW the bytes of the exam's rows."""
    if said["rows_sha256"] != hashlib.sha256(raw).hexdigest() or len(said["answers"]) != len(key):
        raise ValueError("the regression's answers name another checksum of the rows or have another length")
    kinds = Counter(kind_of(k, d) for k, d in zip(key, said["answers"]))
    return {kind: kinds[kind] for kind in KINDS}


def left_with_both(rows, key, training, answers):
    """What the models of ANSWERS still get wrong on the new exam when both ways of code are used, how many infeasible answers and how many feasible ones, which move stands there for which one in
    which situation, and with how many steps left. Of the TRAINING rows of the same situations it gives the numbers of steps with which they take either move, and all numbers that they have."""
    facts, infeasible, wrong = [json.loads(r["instruction"]) for r in rows], 0, []
    for (_model, way), digits in sorted(answers.items()):
        if way == "word-vote":
            for i, digit in enumerate(digits):
                kind = kind_of(key[i], digit)
                infeasible += kind == "infeasible"
                if kind == "feasible":
                    wrong.append((key[i]["stratum"], rows[i]["candidates"][int(digit) - 1], rows[i]["candidates"][key[i]["decision"] - 1], i))
    situation = ("holder", "delegator", "depth", "part")
    same, taken, right = {tuple(facts[i][k] for k in situation) for *_, i in wrong}, {w[1] for w in wrong}, {w[2] for w in wrong}
    trained = [(json.loads(r["instruction"]), r["candidates"], r["candidates"][r["decision"] - 1]) for r in training]
    trained_there = [(f["remaining"], move) for f, menu, move in trained if tuple(f[k] for k in situation) in same and right & set(menu)]
    return {"infeasible": infeasible, "feasible": len(wrong), "exchanges": sorted(set(w[:3] for w in wrong)), "by_steps_left": {str(n): c for n, c in sorted(Counter(facts[i]["remaining"] for *_, i in wrong).items())},
            "training": {"taken": sorted({n for n, move in trained_there if move in taken}), "right": sorted({n for n, move in trained_there if move in right}), "numbers": sorted({f["remaining"] for f, _menu, _move in trained})}}


def network(r):
    """The name of an outside network from its line in the table."""
    return "s%02d/%s-%s" % (int(r["seed"]), r["arm"], r["width"])


def of_outside(answers, table, keys):
    """ANSWERS are the lines of the outside networks, TABLE the counts that came with them, KEYS `{set: its key}`. The counts made here have to be those of the table. -> how many networks there
    are, their sizes, which of them are right on every validation row and what these do on the values slice and on the new exam, and how many of all have no infeasible move there."""
    import report
    one_file_each(answers)
    if len({(a["checkpoint"], a["set"]) for a in answers}) != len(answers):
        raise ValueError("two lines name the same outside network and set")
    made = {(a["checkpoint"], a["set"]): report.tally(keys[a["set"]], a["answers"]) for a in answers}
    theirs = {network(r): r for r in table}
    if set(made) != {(name, chosen) for name in theirs for chosen in keys}:
        raise ValueError("the outside networks are not those of their table")
    for (name, chosen), counts in made.items():
        column = "fresh" if chosen == "reader" else chosen  # their table calls its own new rows fresh, and they are the reader's set here
        if chosen != "fresh" and counts != [int(theirs[name][column + k]) for k in ("_exact", "_other", "_bad")]:
            raise ValueError("%s has other counts on %s than its table says" % (name, chosen))
    whole = sorted(name for name in theirs if made[name, "dev"][0] == len(keys["dev"]))
    return {"networks": len(theirs), "seeds_sizes_ways": [len({r[k] for r in table}) for k in ("seed", "params", "arm")], "parameters": sorted({int(r["params"]) for r in table}),
            "whole": {name: {chosen: made[name, chosen][2] for chosen in ("values", "fresh")} for name in whole},
            "without_an_infeasible_move": {chosen: sum(not made[name, chosen][2] for name in theirs) for chosen in ("values", "fresh")}}


def rows_of_files(exam, answers, second, moves, train, weights, block, sets, published, regression, outside):
    """The same from the files. EXAM is the folder of the exam, SECOND the answers of the second machine to it, WEIGHTS the list that names its BLOCK."""
    text, exam = Path(weights).read_text(encoding="utf-8"), Path(exam)
    blocks = [int(re.search(what, text, re.M).group(1)) for what in (r"^The new exam is made from the hash of the Bitcoin block at height (\d+)\.$", r"^When this list was written the newest block was (\d+) with the hash")]
    blocks.append(json.loads(Path(block).read_text(encoding="ascii"))["timestamp"])
    said = [a for path in answers for a in lines(path)]
    every_order_in_its_menu(said, Path(sets))
    every_item_of_the_task(said, Path(sets))
    points = {(name, sha) for sha, name in re.findall(r"^([0-9a-f]{64})  (\S+\.pt)$", text, re.M)}
    machines = [every_way(once_each(some), points, len(lines(exam / "key.jsonl"))) for some in (said, lines(second))]
    picked = {(model, way): digits for (model, _weights, _rows, way), digits in machines[0].items() if way in ("plain", "word-vote") and model.endswith("/best.pt") and "-noreplay/" not in model}
    training, key = lines(train), lines(exam / "key.jsonl")
    raw, known = (exam / "rows.jsonl").read_bytes(), of_published(Path(published), Path(sets))
    asked = published_on_exam(lines(Path(published) / "answers-exam.jsonl"), raw, key)
    if {n: m["sha256"] for n, m in asked.items()} != {n: m["sha256"] for n, m in known.items()}:
        raise ValueError("the exam and open-set records differ in checkpoint names or weight checksums")
    import report
    import variants
    if {json.loads(r["instruction"])["goal"] for r in training} != set(variants.GOALS):
        raise ValueError("the training rows have other goals than those that take the place of the written one")
    shown = {chosen: Path(sets) / "rows" / (chosen + ".jsonl") for chosen in ("dev", "values", "reader")} | {"fresh": exam / "rows.jsonl"}
    keys = {chosen: lines(Path(sets) / "keys" / (chosen + ".jsonl")) for chosen in ("dev", "values", "reader")} | {"fresh": key}
    of_networks = list(report.answer_lines([Path(outside) / "answers.jsonl"], {chosen: report.digest(path) for chosen, path in shown.items()}))
    with (Path(outside) / "scores.csv").open(encoding="utf-8-sig", newline="") as file:
        table_of_networks = list(csv.DictReader(file))
    made = json.loads((exam / "manifest.json").read_text(encoding="utf-8"))
    return rows_facts(lines(exam / "rows.jsonl"), key, training, picked, lines(moves), blocks) | {
        "making": {"tasks": made["tasks"], "words": made["words_drawn"], "pool": len(fresh_exam.POOL)},
        "left_with_both_ways": json.loads(json.dumps(left_with_both(lines(exam / "rows.jsonl"), key, training, picked))),
        "second": of_second(*machines), "training": {"rows": len(training), "with_one_feasible_move": single_moves(training)}, "published": known, "published_on_exam": asked,
        "several_feasible": several_moves(lines(exam / "rows.jsonl"), key), "regression": of_regression(json.loads(Path(regression).read_text(encoding="ascii")), raw, key), "outside": of_outside(of_networks, table_of_networks, keys)}


class Facts:
    def __init__(self, counts, report, copies, rows=None):
        self.report, self.rows = report, rows
        self.runs = {(r["arm"], r["seed"]): r for r in report["runs"]}
        self.counts = {(r["checkpoint"], r["set"], r["mode"]): r for r in counts}
        self.copies = {(r["checkpoint"], r["set"]): r for r in copies}
        self.models = [(arm, s) for arm in ARMS for s in sorted(s for a, s in self.runs if a == arm)]

    def at(self, model, point, chosen, mode="plain"):
        return self.counts[("%s/%s" % (self.runs[model]["name"], point), chosen, mode)]

    def committed(self, model, chosen):
        return self.copies[("%s/best.pt" % self.runs[model]["name"], chosen)].get("committed", 0)

    def rows_of(self, chosen):
        return self.at(self.models[0], "best.pt", chosen)["rows"]


def runs_table(f):
    """Every run at its scored point, and after 7,500 steps on the new exam."""
    head = ("model", "scored step", "validation loss, in millionths", "validation, right", "d1t", "values", "reader's set", "new exam", "new exam after 7,500 steps",
            "committed without the check, values", "committed without the check, new exam")
    body = []
    for m in f.models:
        bad = [f.at(m, "best.pt", s)["infeasible"] for s in ("holdout", "values", "reader", "fresh")]
        body.append(("%s, seed %d" % (ARM_NAMES[m[0]], m[1]), number(f.runs[m]["best_step"]), number(round(f.runs[m]["dev_loss"] * 10 ** 6)),
                     number(f.at(m, "best.pt", "dev")["right"]),
                     *map(number, bad), number(f.at(m, "step-07500.pt", "fresh")["infeasible"]),
                     number(f.committed(m, "values")), number(f.committed(m, "fresh"))))
    return table(head, body)


def rows_of_cell(one, c):
    """The number of rows of a cell, which has to be the same for every model of both arms."""
    rows = {sum(one[arm][w][i] for w in ("right", "feasible", "infeasible")) for arm in one for i in range(len(one[arm]["right"]))}
    if len(rows) != 1:
        raise ValueError("the models answered different numbers of rows in %s" % c)
    return rows.pop()


def cells_table(f):
    """The new exam after 7,500 steps, cell by cell, infeasible moves of the ten models of each arm taken together."""
    cells = f.report["primary"]["cells"]
    body = []
    for c in fresh_exam.CELLS:
        one = {arm: cells[arm][c] for arm in ("grown", "scratch")}
        body.append((*CELL_NAMES[c], number(rows_of_cell(one, c)), *(number(sum(one[arm]["infeasible"])) for arm in ("grown", "scratch"))))
    return table(("goal", "steps left", "rows", "infeasible moves of ten grown models", "of ten from random weights"), body)


def choice_table(f):
    """The mean number of infeasible moves of the model with the lowest validation loss among three, five and ten, beside a model taken at random."""
    body = []
    for arm in ("grown", "scratch"):
        for chosen, name in (("fresh", "new exam"), ("values", "values"), ("reader", "reader's set")):
            best = f.report["best_of"]["%s %s" % (arm, chosen)]
            body.append((ARM_NAMES[arm], name, share(best["10"]["at_random"]), *(share(best[k]["picked"]) for k in ("3", "5", "10"))))
    return table(("models", "rows", "infeasible moves, one model at random", "lowest loss of three", "lowest loss of five", "lowest loss of ten"), body)


def ways_table(f):
    """Plain code around the weights at the scored point, the 20 models with replay."""
    body = []
    for mode in WAY_NAMES:
        cells = [WAY_NAMES[mode]]
        for chosen in ("values", "fresh"):
            r = f.report["around"]["%s %s" % (chosen, mode)]
            total = sum(sum(r[arm]["infeasible"]) for arm in ("grown", "scratch"))
            cells += [number(total), r["models_without_infeasible"], len(r["models_with_more_infeasible"])]
        body.append(cells)
    return table(("the model is given", "values, infeasible moves", "models with none", "models with more than as written",
                  "new exam, infeasible moves", "models with none", "models with more than as written"), body)


def group(f, point, chosen, what):
    return f.report["growth_against_scratch"]["%s %s" % (point, chosen)][what]


def mean_of(cell, arm):
    return share(statistics.fmean(cell[arm]))


def of_runs(f):
    if any(r["restarts"] or r["termination"] != "saturated" for r in f.report["runs"]):
        raise ValueError("a run did not end by the stopping rule or was started again")
    return ()


def of_twins(f):
    """Which saved points are one and the same file. The sentence knows one such pair, the scored point of a run and its point after 7,500 steps."""
    names = {}
    for (checkpoint, _set, _mode), r in f.counts.items():
        names.setdefault(r["sha256"], set()).add(tuple(checkpoint.split("/")))
    twins = [sorted(n) for n in names.values() if len(n) > 1]
    if len(twins) != 1 or [p for _run, p in twins[0]] != ["best.pt", "step-07500.pt"] or twins[0][0][0] != twins[0][1][0]:
        raise ValueError("other saved points are the same file than the text says, %s" % twins)
    return ()


def of_block_time(f):
    mined = datetime.datetime.fromtimestamp(f.rows["block"]["time"], datetime.timezone.utc)
    if mined.date() != datetime.date(2026, 12, 29):
        raise ValueError("the time in the header of the block is not on 29 December 2026 UTC")
    return (mined.strftime("%H:%M:%S"),)


def of_validation(f):
    said, whole = f.report["clean"]["best.pt"], f.rows_of("dev")
    names = [m for m in f.models if m[0] != "noreplay" and f.at(m, "best.pt", "dev")["right"] == whole]
    bad = [f.at(m, "best.pt", "fresh")["infeasible"] for m in names]
    among = said["infeasible_among_them"]
    if (len(names), among["holdout"], among["fresh known-plain"], among["fresh"]) != (said["whole_on_dev"], 0, 0, len(names)):
        raise ValueError("the sentence on a perfect validation does not hold")
    return word(len(names)).capitalize(), word(said["models"]), number(whole), word(len(names)), word(among["values"]).capitalize(), word(among["reader"]), word(len(names)), min(bad), max(bad)


def of_choice(f):
    best, numbers = f.report["best_of"], []
    pairs = best["grown fresh"]["loss_and_infeasible"]
    seed, (_loss, bad) = min(enumerate(pairs, 1), key=lambda p: p[1][0])
    if any(len({loss for loss, _bad in b["loss_and_infeasible"]}) != len(b["loss_and_infeasible"]) for name, b in best.items() if name != "headline"):
        raise ValueError("two models have the same loss, so the count of the set that they are ranked on would choose between them")
    for chosen in ("fresh", "values", "reader"):
        numbers += [share(best["grown " + chosen]["5"][k]) for k in ("picked", "at_random")]
    more = {name for name, b in best.items() if name != "headline" and b["5"]["picked"] > b["5"]["at_random"]}
    if more != {"grown fresh", "scratch fresh", "scratch values", "scratch reader"}:
        raise ValueError("the sentences on the three sets do not hold")
    return (*numbers[:2], seed, bad, *numbers[2:])


def of_primary(f):
    bad, right = (group(f, "step-07500.pt", "fresh", w) for w in ("infeasible", "right"))
    cells = f.report["primary"]["cells"]
    one, other = (statistics.fmean(cells[arm]["new-plain"]["infeasible"]) for arm in ("grown", "scratch"))
    rest = (statistics.fmean(bad["grown"]) - one) - (statistics.fmean(bad["scratch"]) - other)
    if bad["pairs"] != {"grown_lower": 5, "grown_higher": 5, "tied": 0} or rest <= 0:
        raise ValueError("the sentence on the pairs or on the cells does not hold")
    return (mean_of(bad, "grown"), mean_of(bad, "scratch"), listed(signed(d) for d in bad["differences"]), *("%g" % bad["medians"][a] for a in ("grown", "scratch")), three(bad["p"]),
            f.report["primary"]["reading"], share(one), share(other), share(rest), mean_of(right, "grown"), number(f.rows_of("fresh")), mean_of(right, "scratch"), three(right["p"]), word(right["pairs"]["grown_higher"]))


def of_start(f):
    early, later = (group(f, "step-%05d.pt" % s, "dev", "right") for s in (1000, 3750))
    end = group(f, "best.pt", "fresh", "infeasible")
    steps = [f.runs[m]["best_step"] for m in f.models if m[0] != "noreplay"]
    return (mean_of(early, "grown"), number(f.rows_of("dev")), mean_of(early, "scratch"), word(early["pairs"]["grown_higher"]), three(early["p"]), mean_of(later, "grown"), mean_of(later, "scratch"), three(later["p"]),
            number(min(steps)), number(max(steps)), mean_of(end, "grown"), mean_of(end, "scratch"), three(end["p"]))


def of_replay(f):
    kept, lost = f.report["replay"]["grown"], f.report["replay"]["noreplay"]
    if any(set(kept[s][:3]) != {f.rows_of(s)} for s in ("a5", "r1")):
        raise ValueError("the sentence on the kept rows does not hold")
    return number(f.rows_of("a5")), number(f.rows_of("r1")), listed(map(number, lost["a5"])), listed(map(number, lost["r1"]))


def of_code(f):
    plain, goal, vote, both = (f.report["around"]["fresh " + m] for m in ("plain", "word", "vote", "word-vote"))
    total = [sum(sum(w[arm]["infeasible"]) for arm in ("grown", "scratch")) for w in (plain, goal)]
    left = [(arm, i + 1, n) for arm in ("grown", "scratch") for i, n in enumerate(both[arm]["infeasible"]) if n]
    changed = Counter()
    for one in f.rows["changes"].values():
        changed.update(one)
    if (goal["models_with_fewer_infeasible"], goal["models_with_more_infeasible"], goal["models_with_fewer_right"], len(left), left[0][0], both["models_with_fewer_right"], len(f.rows["changes"])) != (
            20, [], ["scratch 10"], 1, "grown", [], 20) or (vote["models_with_more_infeasible"], vote["models_with_fewer_right"]) != (["grown 1", "scratch 2", "scratch 4"], ["grown 4", "scratch 2", "scratch 4"]):
        raise ValueError("the sentences on the code do not hold")
    seed, bad = left[0][1:]
    own = f.rows["changes"]["%s/best.pt" % f.runs["grown", seed]["name"]]
    if own["right to infeasible"] != changed["right to infeasible"]:
        raise ValueError("another model has a new infeasible move")
    return (number(total[1]), number(total[0]), word(goal["models_without_infeasible"]), word(vote["models_with_fewer_infeasible"]), word(both["models_without_infeasible"]), seed, bad, plain["grown"]["infeasible"][seed - 1],
            word(own["right to infeasible"]).capitalize(), word(sum(any(k.startswith("right to ") and not k.endswith(" right") for k in one) for one in f.rows["changes"].values())),
            number(changed["right to infeasible"] + changed["right to feasible"]), number(changed["right to feasible"]), number(changed["infeasible to right"]), number(changed["feasible to right"]))


def of_published_said(f):
    one, two = (f.rows["published_on_exam"][m] for m in ("G0-s1/best.pt", "G0-s2/best.pt"))
    rows = f.rows_of("fresh")
    if one["word-vote"]["right"] != rows or one["right_ones_lost"] or one["word-vote"]["infeasible"] or two["word-vote"]["infeasible"]:
        raise ValueError("the sentences on the published models do not hold")
    return number(one["plain"]["infeasible"]), number(two["plain"]["infeasible"]), number(rows), number(two["word-vote"]["right"]), number(two["plain"]["right"]), word(two["right_ones_lost"])


def of_goals(f):
    one, two = (f.rows["published"][m]["with_each_goal"] for m in ("G0-s1/best.pt", "G0-s2/best.pt"))
    if (one["right"] != [f.rows_of("values")] or len(two["infeasible"]) != 1 or not two["same_rows"] or two["goals_of_the_others"] != ["trace"]
            or [list(s) for s in two["states"]] != [["executor", "judge", 13]] or 13 in f.rows["left_with_both_ways"]["training"]["numbers"]):
        raise ValueError("the sentences on the goals of the training rows do not hold")
    left = two["infeasible"][0]
    return word(one["goals"]), number(one["right"][0]), left, two["infeasible_as_written"], word(two["as_written_too"]).capitalize(), word(left - two["as_written_too"]), word(left), word(left)


def of_limit2(f):
    one, two = (f.rows["published_on_exam"][m]["plain"]["right"] for m in ("G0-s1/best.pt", "G0-s2/best.pt"))
    return of_regression_said(f)[0], number(f.rows_of("fresh")), number(one), number(two)


def of_ahead(f):
    of_regression_said(f)
    return f.rows["published"]["G0-s1/best.pt"]["values_wrong"], f.rows_of("fresh") - f.rows["published_on_exam"]["G0-s1/best.pt"]["plain"]["right"]


def of_copies(f):
    ends = f.rows["hand_offs"]
    committed = [ends["%s committed" % s] for s in ("values", "fresh")]
    refused, not_sent = (sum(ends.get("%s %s" % (s, k), 0) for s in ("values", "fresh")) for k in ("refused", "not sent"))
    return len(f.models), number(sum(ends.values())), number(sum(committed)), *map(number, committed), number(refused), word(not_sent)


def of_repeats(f):
    cells = f.report["primary"]["cells"]["grown"]["known-plain"]
    if set(f.rows["repeated"]) != {"known-plain"}:
        raise ValueError("another cell repeats a training state")
    return number(sum(cells[w][0] for w in KINDS)), number(f.rows["repeated"]["known-plain"])


def of_machines(f):
    said = f.rows["second"]
    if said["different"]:
        raise ValueError("the two machines differ")
    return (number(said["answers"]),)


def of_left(f):
    left, changes = f.rows["left_with_both_ways"], f.rows["changes"].values()
    wrong = [sum(n for one in changes for pair, n in one.items() if pair.endswith("to " + kind)) for kind in ("infeasible", "feasible")]
    exchange = [["coordinator<root d1 mech room", '{"action": "WORK", "to": "coordinator"}', '{"action": "TASK_DELEGATE", "to": "executor"}']]
    trained = left["training"]
    if (wrong != [left["infeasible"], left["feasible"]] or left["exchanges"] != exchange or sorted(map(int, left["by_steps_left"])) != [3, 9, 13] or {9, 13} & set(trained["numbers"])
            or max(trained["taken"]) >= 3 or min(trained["right"]) != 3):
        raise ValueError("the sentences on what both ways leave do not hold")
    return number(sum(wrong)), wrong[0], wrong[1], wrong[1]


def of_series(f):
    said, whole = f.rows["outside"], sorted(m["values"] for m in f.rows["outside"]["whole"].values())
    if (said["networks"], said["seeds_sizes_ways"]) != (90, [10, 3, 3]) or not whole[0]:
        raise ValueError("the sentences on the outside series do not hold")
    return (said["networks"], *map(number, said["parameters"]), number(f.rows_of("reader")), word(len(whole)).capitalize(), said["networks"], word(len(whole)), whole[0], whole[-1],
            number(f.rows_of("values")))


def of_series_exam(f):
    said, whole = f.rows["outside"], sorted(m["fresh"] for m in f.rows["outside"]["whole"].values())
    if any(said["without_an_infeasible_move"].values()):
        raise ValueError("an outside network has no infeasible move")
    return word(len(whole)), whole[0], whole[-1], said["networks"]


def of_abstract(f):
    names, series, exam = of_validation(f), of_series(f), of_series_exam(f)
    of_regression_said(f)
    plain, both = (sum(sum(f.report["around"]["fresh " + m][arm]["infeasible"]) for arm in ("grown", "scratch")) for m in ("plain", "word-vote"))
    whole = len(f.rows["outside"]["whole"]) + f.report["clean"]["best.pt"]["whole_on_dev"]
    return (exam[3], len(f.models), series[5], exam[3], names[0].lower(), names[1], word(whole), three(group(f, "step-07500.pt", "fresh", "infeasible")["p"]), names[1], number(plain), number(both),
            word(sum(one.get("right to infeasible", 0) for one in f.rows["changes"].values())), *of_published_said(f)[:2], exam[3], len(f.models))


def of_orders(f):
    one, two = (f.rows["published"][m] for m in ("G0-s1/best.pt", "G0-s2/best.pt"))
    if (one["states"], one["states_with_known_goal"]) != (two["states"], two["states_with_known_goal"]):
        raise ValueError("the lines of the two models hold other numbers of states")
    first, second = one["with_every_order"], two["with_every_order"]
    counts = [{(t["infeasible"], t["orders"]) for t in some["there"]} for some in (first, second)]
    if (list(map(len, counts)) != [1, 1] or (len(first["there"]), len(second["there"])) != (one["changing_with_known_goal"], two["changing_with_known_goal"]) or not second["all_written"]
            or any(t["state"] not in [list(s) for s in two["with_each_goal"]["states"]] or t["moves"] != ["WORK"] or t["places"] != [t["menu"]] or not t["written"] for t in second["there"])):
        raise ValueError("the sentences on every order of the menu do not hold")
    (few, all_first), (many, all_second) = next(iter(counts[0])), next(iter(counts[1]))
    return (number(one["states"]), one["changing"], two["changing"], number(one["states_with_known_goal"]), one["changing_with_known_goal"], two["changing_with_known_goal"],
            word(len(second["there"])), word(two["with_each_goal"]["infeasible"][0]), many, all_second, word(len(first["there"])), few, all_first)


def of_form(f):
    both = [f.rows["published"][m] for m in ("G0-s1/best.pt", "G0-s2/best.pt")]
    if any(m["d1t_wrong"] for m in both):
        raise ValueError("a published model is not right on every row of d1t")
    return tuple(number(m["d1t_infeasible_with_facts_reversed"]) for m in both)


def of_regression_said(f):
    said = f.rows["regression"]
    if said["right"] != f.rows_of("fresh"):
        raise ValueError("the regression is not right on every row")
    several = f.rows["several_feasible"]
    return number(said["right"]), number(several["rows"]), number(several["right_one_not_first"])


def of_single(f):
    return number(f.rows["training"]["with_one_feasible_move"]), number(f.rows["training"]["rows"])


ELSEWHERE = {"ABSTRACT": 0, "LIMIT2": 1, "GOALS": 4, "AHEAD": 7}  # the sections of those that do not stand in Section 6, and 0 for what comes before Section 1
SENTENCES = [  # (name, sentence with {} for its numbers, function of the facts that gives them and ends when words that the counts can decide do not hold)
    ("ABSTRACT", "Later, {} networks that ChatGPT had trained, by its own account on the released rows, were run and counted again, and {} more models were trained by three variants of the rung-2 recipe. An exam was made from the hash of a Bitcoin block that, by the authors' "
     "records, was mined after all of them had been trained. {} of the {} networks, and at the checkpoints that their validation loss selects {} of the {} models that went on replaying rung 1, answer every validation row of rung 2 rightly, and each of these {} "
     "proposes infeasible moves on the new exam. After 7,500 steps ten pairs, each of one model grown from rung 1 and one started from random weights, do not "
     "establish which start gives fewer infeasible proposals on this exam (two-sided p = {}). Over all {} of them at their selected checkpoints, a familiar goal in place of the written one and a vote over the cyclic shifts of the menu bring {} infeasible "
     "proposals down to {}, {} of them on rows that had been answered rightly. The two published models make {} and {} infeasible proposals there, and with the same code none. The regression is right on every row. The {} networks, the two published models and the regression were asked this exam after the {} models had been counted, a question "
     "that no list had appointed (Section 6).", of_abstract),
    ("LIMIT2", "the new exam of Section 6, with {} of {} rows against {} for G0 seed 1 and {} for G0 seed 2.", of_limit2),
    ("GOALS", "We asked both models again with the goal of every row replaced by a goal of the training rows, once for each of the {}. All {} answers of G0 seed 1 are then right every time. G0 seed 2 gives {} "
     "infeasible answers in place of {}, every time in the same rows. {} of these rows have an infeasible answer as written, too, and in the other {} the written goal is the unfamiliar one. In all {} the executor holds a "
     "judgement part with 13 steps left, and no training row has 13 steps left. So these {} need no unfamiliar word.", of_goals),
    ("AHEAD", "(for G0 seed 1, with the input as written, the regression is ahead by {} rows on the values slice and by {} on the new exam of Section 6)", of_ahead),
    ("SERIES", "The largest of its series holds {} networks with {}, {} or {} parameters, trained by its own account on the training rows of rung 2, ten seeds for each size and each of three ways of training, alone, beside the frozen L0 or beside a frozen random network. "
     "We asked them again from their weights. On the validation rows of rung 2, on the values slice and on {} rows that ChatGPT had made for them, every count is the one of the table that came with them. {} of the {} are right on every validation row, and each of these {} proposes infeasible moves on the values slice, "
     "between {} and {} on its {} rows.", of_series),
    ("SERIES EXAM", "Asked the new exam after the 23 models had been counted, which no list had appointed, the {} of its networks that are right on every validation row make between {} and {} infeasible moves there. None of the {} is without one, "
     "neither there nor on the values slice.", of_series_exam),
    ("RESTARTS", "No run was cut and none was started again.", of_runs),
    ("HEIGHT", "The height of the block, {}, was written into one list with the checksums of all 92 saved points when the newest block was {}.", lambda f: (f.rows["block"]["exam"], f.rows["block"]["newest"])),
    ("TWINS", "Two of these 92 files are the same, because in one run the scored model is the one after 7,500 steps.", of_twins),
    ("BLOCKTIME", "The header of the block carries the time {} UTC of the same day.", of_block_time),
    ("MAKING", "The program runs {} tasks of one to four parts through the family's hand-off code and takes a row from every decision, {} rows in all. With a probability of two in three a task carries one of {} goal words "
     "that the hash draws from a list of {},", lambda f: (number(f.rows["making"]["tasks"]), number(f.rows_of("fresh")), f.rows["making"]["words"], f.rows["making"]["pool"])),
    ("REPEATS", "Of its {} rows {} show a state that a training row shows as well, and no row of the other five cells does.", of_repeats),
    ("SECOND", "A second machine, with another processor and another graphics card, asked all 92 saved points the rows of the new exam again, as written and with each of the three kinds of code described below. None of its {} answers differs.", of_machines),
    ("Q1", "{} of the {} models with replay are right on all {} validation rows of rung 2. None of these {} has an infeasible move on d1t or in the control cell. {} of them have at least one on the values slice, {} on the reader's set "
     "and all {} on the new exam, between {} and {} each. So a perfect validation does not vouch for words and numbers that it does not hold.", of_validation),
    ("Q2", "When five of the ten grown models are drawn and the one with the lowest validation loss is taken, it makes {} infeasible moves on the new exam in the mean over all 252 draws, and a grown model taken at random "
     "makes {}. Seed {} has the lowest loss of all ten, is taken in every draw that holds it, which is half of them, and makes {}. On the values slice the same choice gives {} against {}, and on the reader's set {} against {}. "
     "So among these ten models the choice by loss goes with fewer infeasible moves in the mean on two sets and with more on the third. Among the ten from random weights the choice of one in five goes with more on all three. The draws overlap, so none of this is a rate over new trainings.", of_choice),
    ("Q3", "After exactly 7,500 steps the ten grown models make {} infeasible moves on the new exam in the mean, and the ten from random weights {}. The differences, grown minus random weights, are {} in the order of the seeds. "
     "Five pairs go each way, the medians are {} and {}, and p is {}. {} The cell with a new goal and numbers as in training carries the difference, {} against {}, and over the other five cells together the grown models make {} more. "
     "In the mean the grown models are right on {} of the {} rows and the others on {} (p {}), and yet only {} of the ten grown models are ahead in their pair. These p-values speak of training seeds on this one exam and not of other words.", of_primary),
    ("Q4", "After 1,000 steps the grown models are right on {} of the {} validation rows in the mean and the others on {}, and {} of ten pairs favour the grown model (p {}). After 3,750 steps the means are {} and {} (p {}), which does not show that the lead is gone. "
     "At the scored points, which lie between {} and {} steps, the grown models make {} infeasible moves on the new exam in the mean and the others {} (p {}). The comparison fixed before the runs is the one after 7,500 steps, so this one decides nothing, "
     "and the p-values do not show that the two comparisons differ.", of_start),
    ("Q5", "At their scored points the grown models of seeds 1 to 3 with replay have both items right on all {} rows of a5 and all {} rows of r1. The three without replay, which start from the same L0, have both right on {} rows of a5 and on {} of r1.", of_replay),
    ("Q6", "With the known goal all twenty models with replay have fewer infeasible moves on the new exam, together {} in place of {}, and {} have none. The model from random weights of seed 10 then has fewer right answers. With the vote alone "
     "{} models have fewer infeasible moves and three have more, the grown model of seed 1 and those from random weights of seeds 2 and 4, while the grown model of seed 4 and the same two from random weights have fewer right answers. With both {} models have "
     "none, and the last one, the grown model of seed {}, has {} in place of {}. No model then has fewer right answers in total than without the code. Single rows still change for the worse. {} of these last infeasible moves stand where the answer had been right, "
     "{} of the twenty models lose at least one right answer, and over all twenty {} right answers turn into wrong ones, {} of them feasible, while {} infeasible and {} other wrong answers turn into right ones.", of_code),
    ("LEFT", "With both ways the twenty models together still give {} wrong answers, the {} infeasible ones and {} feasible ones. All {} make the same exchange. The root has given a coordinator a mechanical part, the table hands it on to the executor, "
     "and the model lets the coordinator do it, with 3, 9 or 13 steps left and with no other number. No training row has 9 or 13, and 3 is the lowest number at which the training rows hand such a part on.", of_left),
    ("PUBLISHED", "The two published models of Section 3 were asked the same exam afterwards, a question that no list had appointed. As written G0 seed 1 makes {} infeasible moves there, and G0 seed 2 makes {}. With both ways neither makes any. "
     "G0 seed 1 is then right on all {} rows. G0 seed 2 is right on {} rows instead of {}, although {} answers that had been right turn into other feasible moves.", of_published_said),
    ("ORDERS", "In the {} distinct states of the values slice another order of the menu changes the choice of G0 seed 1 in {} and that of G0 seed 2 in {}. With the known goal {} distinct states are left, and the choice changes in {} and in {} of them. "
     "The {} states of G0 seed 2 are those of the {} infeasible answers of Section 4. In each of them {} of the {} orders give an infeasible move, always the work, and always where it stands last in the menu. "
     "In each of its {} states G0 seed 1 gives one in {} of {} orders.", of_orders),
    ("FORM", "On the holdout d1t both are right on every row. With the fields of the task's facts in the reverse order G0 seed 1 has {} infeasible moves there and G0 seed 2 has {}.", of_form),
    ("Q7", "The {} scored models chose {} different infeasible hand-offs on the values slice and on the new exam, a row and a move each. On copies without the code check the hand-off code committed {} of them, {} on the values slice and {} on the new exam. "
     "It refused {}. The other {}, escalations of a task with no part left, were not sent, because the simulator cannot build them (Section 5).", of_copies),
    ("REGRESSION", "Fitted again by its released program and asked the new exam, which no list had appointed either, it is right on all {} rows. On {} of them more than one move is feasible, and on {} of these "
     "the right one does not come first among the feasible ones in the menu.", of_regression_said),
    ("SINGLE", "On {} of the {} training rows a single move would be left, so there the gate alone would decide.", of_single),
]


def every_table(f):
    return {"runs": runs_table(f), "choice": choice_table(f), "cells": cells_table(f), "ways": ways_table(f)}


def flat(text):
    return re.sub(r"\s+", " ", text)


def times(text, passage):
    """How often a passage stands in a text. A table has to be there with its head, its rule and its lines in their order, and with no line more."""
    if passage.startswith("|"):
        return [t.rstrip("\n") for t in re.findall(r"(?m)(?:^\|.*(?:\n|\Z))+", text)].count(passage)
    return flat(text).count(flat(passage))


def section_of(paper, number):
    """The text of the section with this number, or with 0 what stands before the first one."""
    parts = re.split(r"(?m)^## (?=\d+\. )", paper)
    return "".join(p for p in parts[1:] if p.startswith("%d. " % number)) if number else parts[0]


def missing(paper, wanted):
    """WANTED is `{name: passage}` -> which passages do not stand in the paper exactly once, or not in their section."""
    found = {name: (times(paper, passage), times(section_of(paper, ELSEWHERE.get(name, 6)), passage)) for name, passage in wanted.items()}
    return ["%s, %d times%s: %s" % (name, n, "" if n != 1 else ", outside its section", flat(wanted[name])[:150]) for name, (n, inside) in found.items() if n != 1 or not inside]


def sentences_of(f):
    return {name: sentence.format(*numbers(f)) for name, sentence, numbers in SENTENCES}


def wanted_of(f):
    return {"table " + name: "\n".join(lines) for name, lines in every_table(f).items()} | sentences_of(f)


def read(args):
    counts, report, copies, rows = (json.loads(p.read_text(encoding="utf-8")) for p in (args.counts, args.report, args.copies, args.rows))
    return Facts(counts, report, copies, rows)


def check():
    import report as R
    failed = []

    def tooth(name, ok):
        print(("ok   " if ok else "FAIL ") + name, flush=True)
        if not ok:
            failed.append(name)
    counts, entries = R.made_up()
    copies = [{"checkpoint": e["name"] + "/best.pt", "set": s, "infeasible": 9, "committed": 10 * e["seed"] + k}
              for e in entries for k, s in enumerate(("values", "fresh"))]
    for r in counts:  # the made-up counts have no right answers in the cells, and a real cell has the same rows for every model
        for c in r["cells"].values():
            c["right"] = 10 ** 6 - c["infeasible"]
    f = Facts(counts, R.comparison(counts, entries), copies)
    made = every_table(f)
    tooth("EVERY_RUN_HAS_ITS_LINE_WITH_ITS_OWN_NUMBERS", len(made["runs"]) == 25
          and made["runs"][3] == "| grown, seed 2 | 0 | 200,000 | 1,000,000 | 0 | 102,320 | 102,330 | 102,340 | 102,240 | 20 | 21 |"
          and made["runs"][-1].startswith("| grown, no replay, seed 3 | 0 | 300,000 | 1,000,000 | 0 | 303,320 |"))
    plain = made["cells"][2 + list(fresh_exam.CELLS).index("new-plain")]
    tooth("A_CELL_SUMS_THE_TEN_MODELS_OF_EACH_ARM", plain.endswith("| %s | %s |" % (
        number(sum(100240 + 1000 * s for s in range(1, 11))), number(sum(200240 + 1000 * s for s in range(1, 11) if s != 3))))
        and len(made["cells"]) == 8)
    # the lowest loss is the one of seed 1 in both arms, and seed s is taken among three in C(10-s, 2) of the 120 draws
    tooth("THE_CHOICE_BY_LOSS_STANDS_BESIDE_A_MODEL_AT_RANDOM", len(made["choice"]) == 8
          and made["choice"][3] == "| grown | values | 105,820.0 | 103,070.0 | 102,153.3 | 101,320.0 |" and made["choice"][2].startswith("| grown | new exam | 105,840.0 |"))
    tooth("A_WAY_COUNTS_THE_CLEAN_AND_THE_WORSE_MODELS", made["ways"][3].endswith("| 1 | 19 |") and made["ways"][2].endswith("| 1 | 0 |"))
    uneven = {arm: {w: [1, 2 + (arm == "scratch" and w == "right")] for w in ("right", "feasible", "infeasible")} for arm in ("grown", "scratch")}
    even = {"grown": {"right": [3, 4], "feasible": [1, 1], "infeasible": [2, 1]}}
    try:
        told = rows_of_cell(uneven, "new-plain")
    except ValueError:
        told = "refused"
    tooth("MODELS_WITH_DIFFERENT_NUMBERS_OF_ROWS_IN_A_CELL_ARE_REFUSED", told == "refused" and rows_of_cell(even, "x") == 6)
    wanted = {name: "\n".join(t) for name, t in made.items()} | {"ONE": "It has one sentence with 7 words.", "AHEAD": "This one stands behind it."}
    paper = "# P\n\n## 6. S\n\n%s\n\nIt has one sentence\nwith 7 words.\n\n## 7. T\n\nThis one\nstands behind it.\n" % "\n\n".join(wanted[name] for name in made)
    runs, line = wanted["runs"], made["runs"][3]
    named = [[x.split(":")[0] for x in missing(text, wanted)] for text in (
        paper, paper.replace("| 102,320 |", "| 102,321 |", 1), paper.replace(line, line + "\n" + line), paper.replace(runs, "\n".join([*made["runs"][:2], *made["runs"][:1:-1]])),
        paper.replace(runs, "") + "\n" + runs + "\n", paper + "\n" + runs + "\n", paper.replace("7 words", "8 words"), paper.replace("It has one sentence\nwith 7 words.", "") + "\nIt has one sentence with 7 words.\n",
        paper.replace("This one\nstands behind it.", "").replace("## 6. S", "This one stands behind it.\n\n## 6. S"))]
    tooth("A_TABLE_IS_WHOLE_AND_IN_ITS_ORDER_AND_EVERY_PASSAGE_STANDS_ONCE_IN_ITS_PLACE", named == [
        [], *[["runs, 0 times"]] * 3, ["runs, 1 times, outside its section"], ["runs, 2 times"], ["ONE, 0 times"], ["ONE, 1 times, outside its section"], ["AHEAD, 1 times, outside its section"]])
    # three rows of an exam, the first shows a state of a training row with its menu in another order
    rows = [{"id": "f%d" % i, "instruction": text, "candidates": menu} for i, (text, menu) in enumerate((("one", ["a", "b"]), ("two", ["a", "b"]), ("three", ["a", "b"])))]
    key = [{"cell": c, "decision": 1, "feasible": [True, ok]} for c, ok in (("known-plain", False), ("new-plain", False), ("new-plain", True))]
    training = [{"instruction": "one", "candidates": ["b", "a"]}, {"instruction": "two", "candidates": ["a"]}]
    moves = [{"id": "f0", "action": "TASK_ESCALATE", "outcome": "COMMITTED", "state_changed": True}, {"id": "d0", "action": "TASK_DELEGATE", "outcome": "COMMITTED", "state_changed": True},
             {"id": "d1", "action": "RESULT_RETURN", "outcome": "code EXECUTION_DENIED", "state_changed": False}, {"id": "f1", "action": "TASK_ESCALATE", "outcome": "ERROR no part left", "state_changed": False}]
    told = rows_facts(rows, key, training, {("m/best.pt", "plain"): "121", ("m/best.pt", "word-vote"): "212"}, moves, (9, 8, 7))
    tooth("ROW_BY_ROW_THE_CHANGES_THE_REPEATED_STATES_AND_THE_HAND_OFFS_ARE_COUNTED", told == {
        "repeated": {"known-plain": 1}, "changes": {"m/best.pt": {"infeasible to right": 1, "right to feasible": 1, "right to infeasible": 1}},
        "hand_offs": {"fresh committed": 1, "fresh not sent": 1, "values committed": 1, "values refused": 1}, "block": {"exam": 9, "newest": 8, "time": 7}})
    left = []
    for steps in (3, 4, 15, 16):
        try:
            rows_facts([rows[0] | {"instruction": json.dumps({"remaining": steps})}], [key[0] | {"cell": "new-role"}], training, {}, [], (9, 8, 7))
        except ValueError:
            left.append(steps)
    tooth("A_ROW_OF_THE_TWO_ROOT_CELLS_OUTSIDE_FOUR_TO_FIFTEEN_STEPS_IS_REFUSED", left == [3, 16])
    ends = []
    for change in ({"action": "TASK_DELEGATE"}, {"outcome": "ERROR TypeError"}, {"outcome": REFUSAL, "state_changed": True}, {"outcome": "code None"}, {"outcome": REFUSAL}):
        try:
            ends.append(end_of(moves[3] | change))
        except ValueError as reason:
            ends.append(str(reason)[:4])
    tooth("AN_UNKNOWN_ERROR_OR_A_CHANGE_WITHOUT_A_COMMIT_ENDS_THE_COUNT", ends == ["TASK"] * 4 + ["refused"])
    try:
        told = rows_facts(rows, key, training, {("m/best.pt", "plain"): "12", ("m/best.pt", "word-vote"): "212"}, moves, (9, 8, 7))
    except ValueError as reason:
        told = str(reason)
    tooth("A_MODEL_THAT_HAS_NOT_ANSWERED_EVERY_ROW_IS_REFUSED", str(told).endswith("has not answered every row"))
    tooth("NUMBERS_ARE_WRITTEN_AS_THE_TEXT_HAS_THEM", [word(0), word(19), word(20), word(21), signed(-6), signed(1200), listed([1, 2, 3]), listed(["a", "b"]), three(0.0058)]
          == ["no", "nineteen", "twenty", "21", "\u22126", "1,200", "1, 2 and 3", "a and b", "0.006"])
    whole, ends = {("m", "7", "r", way): "121" for way in WAY_NAMES}, []
    for some in (whole, {k: v for k, v in whole.items() if k[3] != "vote"}, whole | {("m", "8", "r", "vote"): "121"}, whole | {("m", "7", "r", "vote"): "12"}):
        try:
            ends.append(every_way(some, {("m", "7")}, 3) == whole)
        except ValueError:
            ends.append(None)
    tooth("EVERY_POINT_OF_THE_LIST_ANSWERS_THE_EXAM_IN_EVERY_WAY", ends == [True, None, None, None])
    one = {("m", "s", "plain"): "121", ("m", "s", "vote"): "111"}
    try:
        told = of_second(one, {("m", "s", "plain"): "121"})
    except ValueError as reason:
        told = str(reason)
    tooth("TWO_MACHINES_ARE_COMPARED_ANSWER_BY_ANSWER", of_second(one, one | {("m", "s", "vote"): "121"}) == {"answers": 6, "different": 1} and told == "the lines of the two machines have other keys or lengths")
    facts = {"holder": "root", "part": "mech", "remaining": 2, "parts_left": 1}  # the root may only delegate this part, and with two steps left it may not
    menu = [json.dumps({"action": a, "to": to}) for a, to in (("TASK_DELEGATE", "executor"), ("TASK_DELEGATE", "coordinator"), ("TASK_ESCALATE", "-"))]
    made_rows = [{"instruction": json.dumps(facts | change), "candidates": menu} for change in ({}, {"remaining": 9}, {"part": "none"})]
    tooth("A_ROW_WITH_ONE_FEASIBLE_MOVE_IS_COUNTED", [single_moves([r]) for r in made_rows] == [1, 0, 0])
    try:
        told = single_moves(made_rows, lambda _facts, _move: True)
    except ValueError as reason:
        told = str(reason)
    good = {"id": "r", "feasible": feasible_moves(made_rows[0], open_rows.simulator())}
    right = good["feasible"].index(True) + 1
    named = [against_the_rules([made_rows[0] | {"id": "r"}], [good | {"decision": right} | change]) for change in ({}, {"feasible": [True] * 3}, {"decision": right % 3 + 1}, {"decision": 0}, {"id": "q"})]
    tooth("BOTH_PREDICATES_ARE_ASKED_AND_A_KEY_AGAINST_THE_RULES_IS_NAMED", str(told).startswith("the two feasibility predicates differ at") and named == [[], *[["r"]] * 4])
    menus = [(["a", "b"], [True, False], 1), (["a", "b"], [True, True], 1), (["a", "b"], [True, True], 2), (["a", "a"], [True, True], 1), (["c", "a", "b"], [False, True, True], 2)]
    tooth("ROWS_WITH_SEVERAL_FEASIBLE_MOVES_ARE_COUNTED", several_moves([{"candidates": m} for m, _ok, _d in menus], [{"feasible": ok, "decision": d} for _m, ok, d in menus]) == {
        "rows": 3, "right_one_not_first": 1})
    exam_key = [{"decision": 1, "feasible": [True, False]}, {"decision": 2, "feasible": [True, True]}]
    asked = [{"checkpoint": "p", "sha256": "7", "set": "fresh", "rows_sha256": hashlib.sha256(b"rows").hexdigest(), "mode": m, "answers": a} for m, a in (("plain", "22"), ("word-vote", "11"))]
    try:
        told = published_on_exam(asked, b"other rows", exam_key)
    except ValueError as reason:
        told = str(reason)
    tooth("THE_PUBLISHED_MODELS_ARE_COUNTED_ON_THE_EXAM_WITH_THE_RIGHT_ANSWERS_THEY_LOSE", published_on_exam(asked, b"rows", exam_key) == {
        "p": {"sha256": "7", "plain": {"right": 1, "feasible": 0, "infeasible": 1}, "word-vote": {"right": 1, "feasible": 1, "infeasible": 0}, "right_ones_lost": 1}} and told == "a line of the published models names another set or another checksum of the rows")
    try:
        told = published_on_exam([asked[0], asked[1] | {"sha256": "8"}], b"rows", exam_key)
    except ValueError as reason:
        told = str(reason)
    tooth("ONE_CHECKSUM_OF_WEIGHTS_STANDS_UNDER_ONE_NAME", told == "the lines of p give two checksums of weights")
    ends = []
    for files in ({"r/best.pt": 1, "r/step-07500.pt": 1, "s/best.pt": 2}, {"r/best.pt": 1, "r/step-07500.pt": 2}, {"r/best.pt": 1, "s/step-07500.pt": 1}, {"r/best.pt": 1, "r/step-03750.pt": 1},
                  {"r/best.pt": 1, "r/step-07500.pt": 1, "s/best.pt": 2, "s/step-07500.pt": 2}):
        try:
            ends.append(of_twins(argparse.Namespace(counts={(name, "dev", "plain"): {"sha256": n} for name, n in files.items()})))
        except ValueError:
            ends.append(None)
    tooth("ONE_PAIR_OF_SAVED_POINTS_IS_THE_SAME_FILE", ends == [(), None, None, None, None])
    ends = []
    for loss in (0.3, 0.2):
        best = {"%s %s" % (arm, chosen): {"loss_and_infeasible": [[0.1, 5], [0.2, 6], [loss, 7]], "5": {"picked": 0.5 if arm == "grown" and chosen != "fresh" else 2.0, "at_random": 1.0}}
                for arm in ("grown", "scratch") for chosen in ("fresh", "values", "reader")}
        try:
            ends.append(of_choice(argparse.Namespace(report={"best_of": best}))[2:4])
        except ValueError as reason:
            ends.append("equal" if "the same loss" in str(reason) else str(reason))
    tooth("EQUAL_LOSSES_END_THE_CHOICE", ends == [(1, 5), "equal"])
    said = {"rows_sha256": hashlib.sha256(b"rows").hexdigest(), "answers": "21"}
    try:
        told = of_regression(said, b"other rows", exam_key)
    except ValueError as reason:
        told = str(reason)
    tooth("THE_REGRESSION_IS_COUNTED_ON_ROWS_WITH_THE_CHECKSUM_THAT_ITS_FILE_NAMES", of_regression(said, b"rows", exam_key) == {"right": 0, "feasible": 1, "infeasible": 1} and told == "the regression's answers name another checksum of the rows or have another length")
    twice = [asked[0], asked[0] | {"set": "values"}, asked[1]]
    ends = []
    for answers in (twice, [*twice, asked[1]], [*twice, asked[1] | {"mode": "vote"}]):
        try:
            ends.append(len(once_each(answers)))
        except ValueError as reason:
            ends.append(str(reason)[-9:])
    tooth("AN_ANSWER_TO_THE_EXAM_STANDS_ONCE_UNDER_ITS_NAME", ends == [2, "word-vote", 3])
    ends = []
    for digit in "0123":
        try:
            ends.append(kind_of(exam_key[0], digit))
        except ValueError:
            ends.append(None)
    with tempfile.TemporaryDirectory(prefix="orders-") as tmp:
        for part, said in (("rows", [{"instruction": "one", "candidates": ["b", "a"]}, {"instruction": "two", "candidates": ["a", "b", "c"]}]), ("keys", [{"feasible": [True, False]}, {"feasible": [True] * 3}])):
            (Path(tmp) / part).mkdir()
            (Path(tmp) / part / "values.jsonl").write_text("".join(json.dumps(x) + "\n" for x in said), encoding="utf-8")
        for digits in ("12 123123", "12 120123", "13 123123", "12 12312"):
            try:
                ends.append(every_order_in_its_menu([{"checkpoint": "p", "set": "values", "mode": "orders", "answers": digits}, {"mode": "plain"}], Path(tmp)))
            except ValueError as reason:
                ends.append(str(reason)[:6])
    tooth("AN_ANSWER_IS_A_PLACE_OF_ITS_MENU_IN_EVERY_ORDER", ends == [None, "right", "infeasible", None, None, "p gave", "p gave", "p has "])
    with tempfile.TemporaryDirectory(prefix="pairs-") as tmp:
        (Path(tmp) / "rows").mkdir()
        (Path(tmp) / "rows/a5.jsonl").write_text("".join(json.dumps({"candidates": [json.dumps({"own": x}) for x in own]}) + "\n" for own in ((True, False, True), (False, True))), encoding="utf-8")
        ends = []
        for digits in ("1322", "1222", "1302", "1321"):  # the pairs of two rows, the second digit of the second one is another row's item
            try:
                ends.append(every_item_of_the_task([{"checkpoint": "p", "set": "a5", "answers": digits}, {"set": "values", "answers": "9"}], Path(tmp)))
            except ValueError as reason:
                ends.append(str(reason)[:7])
    tooth("EVERY_ITEM_OF_A_PAIR_IS_ONE_OF_THE_TASKS_OWN", ends == [None] + ["p chose"] * 3)
    keys = {"dev": exam_key, "values": exam_key, "reader": exam_key, "fresh": exam_key}
    said = [{"checkpoint": "s04/l0-16", "sha256": "7", "set": s, "answers": a} for s, a in (("dev", "12"), ("values", "22"), ("reader", "11"), ("fresh", "21"))]
    their = {"seed": "4", "arm": "l0", "width": "16", "params": "20"} | {c + k: str(n) for c, counts in (("dev", (2, 0, 0)), ("values", (1, 0, 1)), ("fresh", (1, 1, 0))) for k, n in zip(("_exact", "_other", "_bad"), counts)}
    ends = []
    for answers, line in ((said, their), (said, their | {"values_bad": "0"}), (said[:3], their), (said, their | {"width": "24"}), ([said[0] | {"sha256": "8"}, *said[1:]], their), ([*said, said[0] | {"mode": "vote", "answers": "11"}], their)):
        try:
            ends.append(of_outside(answers, [line], keys))
        except ValueError as reason:
            ends.append(str(reason)[-16:])
    tooth("THE_OUTSIDE_NETWORKS_ARE_COUNTED_AND_HELD_AGAINST_THEIR_TABLE", ends == [
        {"networks": 1, "seeds_sizes_ways": [1, 1, 1], "parameters": [20], "whole": {"s04/l0-16": {"values": 1, "fresh": 1}}, "without_an_infeasible_move": {"values": 0, "fresh": 0}},
        "n its table says", "e of their table", "e of their table", "ksums of weights", " network and set"])
    menu = ["work", "hand on"]
    shown = [{"instruction": json.dumps({"holder": h, "delegator": "root", "depth": 1, "part": "mech", "remaining": n}), "candidates": menu} for h, n in (("coordinator", 9), ("coordinator", 4), ("root", 9))]
    answered = [{"stratum": "c", "decision": 2, "feasible": [True, True]}, {"stratum": "c", "decision": 2, "feasible": [True, True]}, {"stratum": "r", "decision": 2, "feasible": [False, True]}]
    learned = [{"instruction": shown[0]["instruction"].replace("9", n), "candidates": m, "decision": d} for n, m, d in (("2", menu, 1), ("3", menu, 2), ("5", ["work"], 1))] + [shown[2] | {"decision": 1}]
    told = left_with_both(shown, answered, learned, {("m", "plain"): "111", ("m", "word-vote"): "121"})
    tooth("WHAT_BOTH_WAYS_LEAVE_IS_NAMED_BY_ITS_EXCHANGE_AND_ITS_NUMBERS", told == {"infeasible": 1, "feasible": 1, "exchanges": [("c", "work", "hand on")], "by_steps_left": {"9": 1},
                                                                                    "training": {"taken": [2], "right": [3], "numbers": [2, 3, 5, 9]}})
    with tempfile.TemporaryDirectory(prefix="goals-") as tmp:
        import variants
        for part, some in (("keys", exam_key), ("rows", [{"instruction": json.dumps({"holder": h, "part": "judge", "remaining": 9, "goal": g})} for h, g in (("root", "trace"), ("executor", "read"))])):
            (Path(tmp) / part).mkdir()
            (Path(tmp) / part / "values.jsonl").write_text("".join(json.dumps(k) + "\n" for k in some), encoding="utf-8")
        told = []
        for last, as_written in (("22", "21"), ("12", "21"), ("22", "12")):  # the answers with the last goal, those with all the others are 22, and those as written
            for name, sets_there in (("answers", {"values": as_written}), ("answers-known", {"values-" + g: last if g == variants.GOALS[-1] else "22" for g in variants.GOALS})):
                (Path(tmp) / (name + ".jsonl")).write_text("".join(json.dumps({"checkpoint": "p", "mode": "plain", "set": s, "answers": a}) + "\n" for s, a in sets_there.items()), encoding="utf-8")
            told.append(with_each_goal(Path(tmp), Path(tmp), "p"))
    tooth("EACH_GOAL_OF_THE_TRAINING_ROWS_IS_COUNTED_ROW_BY_ROW", [tuple(t.values()) for t in told] == [
        (11, [1], [1], 1, True, 1, [], [["root", "judge", 9]]), (11, [1, 2], [0, 1], 1, False, 1, [], [["root", "judge", 9]]), (11, [1], [1], 0, True, 0, ["trace"], [["root", "judge", 9]])])
    with tempfile.TemporaryDirectory(prefix="orders-") as tmp:  # one state with three moves, of which the third in the order of the alphabet may be taken, asked in two written orders
        moves = [json.dumps({"action": a, "to": "root"}) for a in ("HAND", "RETURN", "WORK")]
        task = {"holder": "root", "part": "mech", "remaining": 3, "goal": "trace"}
        for part, some in (("rows", [{"instruction": json.dumps(task), "candidates": [moves[i] for i in order]} for order in ((0, 1, 2), (2, 0, 1))]), ("keys", [{"feasible": [False, False, True]}, {"feasible": [True, False, False]}])):
            (Path(tmp) / part).mkdir()
            (Path(tmp) / part / "values.jsonl").write_text("".join(json.dumps(k) + "\n" for k in some), encoding="utf-8")
        told = []
        for plain, orders in (("31", "333333"), ("31", "333233"), ("21", "233333"), ("11", "333333")):  # what is said to the two rows, and to the six orders by the number in the alphabet
            (Path(tmp) / "answers-known.jsonl").write_text("".join(json.dumps({"checkpoint": "p", "mode": m, "set": "values", "answers": a}) + "\n" for m, a in (("plain", plain), ("orders", orders))), encoding="utf-8")
            try:
                said = with_every_order(Path(tmp), Path(tmp), "p")
                told.append((said["orders"], said["all_written"], [(t["infeasible"], t["moves"], t["places"], t["written"]) for t in said["there"]]))
            except ValueError as reason:
                told.append(str(reason)[:17])
    tooth("EVERY_ORDER_OF_A_MENU_IS_COUNTED_WITH_THE_PLACE_OF_ITS_CHOICE", told == [(6, True, []), (6, True, [(1, ["RETURN"], [1], False)]), (6, True, [(1, ["RETURN"], [2], True)]), "p answers a row o"])
    print("chapter check: 28 checks, failed %d" % len(failed))
    return 1 if failed else 0


def main():
    if sys.argv[1:] == ["check"]:
        return check()
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("cmd", choices=("rows", "tables", "text"))
    cli.add_argument("--answers", type=Path, nargs="+")
    for name in ("counts", "report", "copies", "rows", "paper", "exam", "second", "moves", "train", "weights", "block", "sets", "published", "regression", "outside", "out"):
        cli.add_argument("--" + name, type=Path)
    args = cli.parse_args()
    if args.cmd == "rows":
        args.out.write_text(json.dumps(rows_of_files(args.exam, args.answers, args.second, args.moves, args.train, args.weights, args.block, args.sets, args.published, args.regression, args.outside), indent=1) + "\n", encoding="utf-8", newline="\n")
        return 0
    f = read(args)
    if args.cmd == "tables":
        for name, made in every_table(f).items():
            print("<!-- %s -->\n%s\n" % (name, "\n".join(made)))
        print("\n\n".join(sentences_of(f).values()))
        return 0
    wanted = wanted_of(f)
    absent = missing(args.paper.read_text(encoding="utf-8"), wanted)
    print("text: %d tables and sentences, not in their place exactly once %d" % (len(wanted), len(absent)))
    print("\n".join(absent))
    return 1 if absent else 0


if __name__ == "__main__":
    sys.exit(main())
