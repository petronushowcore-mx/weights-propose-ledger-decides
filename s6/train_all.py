"""The series of trainings of the repeat, 23 runs of one recipe that differ only in the arm and the seed.

    python -B s4/train_all.py --home DIR --data DIR --rung1 DIR --exam1 FILE --parent best.pt [--jobs 3] [--only ARM-SEED ...]
    python -B s4/train_all.py check

Arms. "grown" starts from L0 grown to the shape G0, "scratch" from random weights of the same shape; both replay rung 1. The arm
"noreplay" starts as "grown" and sees no row of rung 1. Seeds are 1 to 10, and 1 to 3 for "noreplay". Runs of one seed share one
grown file, the data, the settings and the budget. "grown" and "scratch" also share the order of the batches and the variation of
the rows. Without rung 1 both are drawn otherwise from the second epoch on.

The record of a run has to name the trainer, the four files of data, the grown file and the settings of RECIPE, or the series
stops. A finished run is not started again. A run that ended by itself without all its models, because a gradient was not finite or
the time ran out, is the result of its seed and is not started again either. Only a run that was killed is moved aside and started
from its beginning, and DIR/runs.json, with one entry per finished run, counts how often.
"""
# measured: exempt -- the program starts trainings and copies the numbers that they recorded
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

CODE = Path(__file__).resolve().parent.parent / "family/ledger_pilot/handoff_evidence/ladder2.py"
PARENT_SHA = "8211c74549b35d2657bf0f5fb6782ee04daee9186a56cb1a58bb3dc30c09158c"
MARKS = ("1000", "3750", "7500")
FLAGS = {"grown": [], "scratch": ["--scratch"], "noreplay": ["--no-replay"]}
SEEDS = {"grown": range(1, 11), "scratch": range(1, 11), "noreplay": range(1, 4)}
SECONDS = "3600"
RECIPE = {  # what the released G0 recorded about its training, and the marks
    "size": "G0", "parameters": 61728, "vocab": 363, "lr": 0.001, "warmup": 100, "batch_size": 64, "epochs": 100, "check_every": 250,
    "patience": 8, "seconds": 3600, "marks": [1000, 3750, 7500],
    "vary": {"keep": 0.5, "sep": [0.25, 3], "lead": [0.25, 4], "spell": 0.1},
    "pieces_sha256": "6290f0ea12819a90e6aa69b882a711bbdfe16258575f5995b0304fa06b2e4c0d",
    "train1_sha256": "97bffde55a4075c05d2f8aabef6aeb445c9783d9bea2f83d873df31b95a12d2e",
    "dev1_sha256": "8147ecd63000d177fc500a4a6c3df110852ca94eaf6482112b324412c4f7371a",
    "train2_sha256": "615cf36e5dbf28d73cb80ada97cda31edb8c6fb909fa6ff767e76ab672ae816c",
    "dev2_sha256": "d497cd24aad663eb8dd3f537ca316d6ffa84f71b8265472e6fb0a833fd7aa6a5"}
OWN_END = ("is non-finite", "wall clock budget exceeded")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan(only=()):
    """Every run once, the arms of one seed side by side, so that a stopped series still has whole pairs."""
    runs = [(arm, seed) for seed in range(1, 11) for arm in FLAGS if seed in SEEDS[arm]]
    unknown = set(only) - {"%s-%d" % r for r in runs}
    if unknown:
        raise SystemExit("REFUSED: no such run, %s" % sorted(unknown))
    return [r for r in runs if not only or "%s-%d" % r in only]


def stage(arm, seed):
    return "ledger-ladder-r2-s4-G0-s%d%s" % (seed, "" if arm == "grown" else "-" + arm)


def train_command(args, arm, seed):
    return ["train", "--init", args.home / ("init/G0-s%d.pt" % seed), *FLAGS[arm], "--vary", "--marks", *MARKS, "--seed", seed,
            "--train1", args.rung1 / "train.jsonl", "--dev1", args.rung1 / "dev.jsonl", "--train2", args.data / "train.jsonl",
            "--dev2", args.data / "dev.jsonl", "--out", args.home / "runs" / stage(arm, seed), "--seconds", SECONDS]


def grow_command(args, seed):
    blind = [args.rung1 / "holdout-blind.jsonl", args.exam1]
    return ["grow", "--parent", args.parent, "--parent-sha256", PARENT_SHA, "--size", "G0", "--seed", seed, "--train2",
            args.data / "train.jsonl", "--rung1", args.rung1 / "train.jsonl", args.rung1 / "dev.jsonl", *blind, "--keep", *blind,
            "--out", args.home / ("init/G0-s%d.pt" % seed)]


def entry(args, arm, seed):
    """What the run recorded about itself, or None when it has no result with all its models."""
    folder = args.home / "runs" / stage(arm, seed)
    if not (folder / "result.json").is_file():
        return None
    run, result = (json.loads((folder / n).read_text(encoding="utf-8")) for n in ("run.json", "result.json"))
    want = dict(RECIPE, stage=folder.name, seed=seed, replay=arm != "noreplay", source_sha256=digest(CODE),
                init="random-initialization" if arm == "scratch" else "grown", parent_sha256=None if arm == "scratch" else PARENT_SHA,
                init_sha256=digest(args.home / ("init/G0-s%d.pt" % seed)))
    other = sorted(k for k, v in want.items() if run.get(k) != v)
    if other:
        raise SystemExit("REFUSED: %s was made with another %s" % (folder.name, ", ".join(other)))
    best = result["best"]
    if best is None or sorted(result["marks"], key=int) != list(MARKS):
        return None
    return {"name": stage(arm, seed), "arm": arm, "seed": seed, "parameters": result["parameters"], "steps": result["steps"],
            "termination": result["termination"], "elapsed_s": result["elapsed_s"], "best_step": best["step"],
            "restarts": len(list(folder.parent.glob(folder.name + ".stopped-*"))),
            "dev_loss": best["score"], "dev_right": best["decision"]["all"], "source_sha256": run["source_sha256"],
            "init_sha256": run["init_sha256"], "train1_sha256": run["train1_sha256"], "train2_sha256": run["train2_sha256"],
            "weights": {"best.pt": best["sha256"], **{"step-%05d.pt" % int(k): v["sha256"] for k, v in result["marks"].items()}}}


def ended_by_itself(args, arm, seed):
    """Did a run without all its models come to its own end? A killed run leaves neither a result nor one of these words."""
    out = args.home / "runs" / (stage(arm, seed) + ".out")
    text = out.read_text(encoding="utf-8", errors="replace") if out.is_file() else ""
    return (args.home / "runs" / stage(arm, seed) / "result.json").is_file() or any(w in text for w in OWN_END)


def series(args):
    (args.home / "init").mkdir(parents=True, exist_ok=True)
    (args.home / "runs").mkdir(exist_ok=True)
    lock, log = threading.Lock(), args.home / "series.log"

    def note(text):
        with lock, log.open("a", encoding="utf-8") as file:
            file.write("%s %s\n" % (time.strftime("%FT%TZ", time.gmtime()), text))
            print(text, flush=True)

    def call(command, name):
        with (args.home / ("runs/%s.out" % name)).open("ab") as out:
            return subprocess.run([sys.executable, "-B", str(CODE), *map(str, command)], stdout=out, stderr=subprocess.STDOUT,
                                  env=dict(os.environ, OMP_NUM_THREADS="2"), check=False).returncode
    todo = plan(args.only)
    grown = {seed: threading.Lock() for _, seed in todo}

    def one(job):
        arm, seed = job
        name, folder = stage(arm, seed), args.home / "runs" / stage(arm, seed)
        if entry(args, arm, seed):
            note("%s was finished before" % name)
            return True
        if folder.exists() and ended_by_itself(args, arm, seed):
            note("%s ended by itself without all its models, which is the result of its seed" % name)
            return False
        with grown[seed]:
            if not (args.home / ("init/G0-s%d.json" % seed)).is_file() and call(grow_command(args, seed), "grow-s%d" % seed):
                note("%s STOPPED in the growth of its seed" % name)
                return False
        if folder.exists():
            aside = args.home / "runs" / ("%s.stopped-%d" % (name, time.time()))
            folder.rename(aside)
            note("%s had stopped without a result, moved to %s" % (name, aside.name))
        started = time.time()
        code = call(train_command(args, arm, seed), name)
        done = entry(args, arm, seed)
        how = "finished" if done else "ENDED BY ITSELF without all its models" if ended_by_itself(args, arm, seed) else "STOPPED"
        note("%s %s, code %d, %d s" % (name, how, code, time.time() - started))
        return bool(done)
    with ThreadPoolExecutor(args.jobs) as pool:
        ok = list(pool.map(one, todo))
    entries = [e for e in (entry(args, *r) for r in plan()) if e]
    (args.home / "runs.json").write_text(json.dumps(entries, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    note("series: %d of %d runs of this call finished, %d entries in runs.json" % (sum(ok), len(todo), len(entries)))
    return 0 if all(ok) else 1


def check():
    failed = []

    def tooth(name, ok):
        print(("ok   " if ok else "FAIL ") + name, flush=True)
        if not ok:
            failed.append(name)
    runs = plan()
    tooth("THE_SERIES_HAS_23_RUNS_WITH_WHOLE_PAIRS_FIRST", len(runs) == len(set(runs)) == 23
          and [r for r in runs if r[0] == "noreplay"] == [("noreplay", s) for s in (1, 2, 3)]
          and all({("grown", s), ("scratch", s)} <= set(runs[:3 * min(s, 3) + 2 * max(0, s - 3)]) for s in range(1, 11)))
    home = Path("/h")
    args = argparse.Namespace(home=home, data=Path("/d"), rung1=Path("/r"), exam1=Path("/e"), parent=Path("/p"))
    commands = {arm: [str(x) for x in train_command(args, arm, 4)] for arm in FLAGS}
    strip = {arm: [x for x in c if x not in ("--scratch", "--no-replay") and "runs" not in Path(x).parts] for arm, c in commands.items()}
    tooth("THE_ARMS_OF_A_SEED_DIFFER_ONLY_IN_THEIR_OWN_FLAG", strip["grown"] == strip["scratch"] == strip["noreplay"]
          and "--scratch" in commands["scratch"] and "--no-replay" in commands["noreplay"]
          and not {"--scratch", "--no-replay"} & set(commands["grown"]) and "--vary" in strip["grown"])
    tooth("EVERY_RUN_HAS_ITS_OWN_FOLDER", len({stage(*r) for r in runs}) == 23)
    own = []
    for arm, seed in runs:
        c = train_command(args, arm, seed)
        own.append(c[c.index("--seed") + 1] == seed and Path(c[c.index("--init") + 1]).name == "G0-s%d.pt" % seed
                   and Path(c[c.index("--out") + 1]).name == stage(arm, seed) and grow_command(args, seed)[8] == seed)
    tooth("EVERY_RUN_TRAINS_WITH_ITS_OWN_SEED_AND_FILES", all(own))

    def refused(call):
        try:
            call()
        except SystemExit:
            return True
        return False
    tooth("AN_UNKNOWN_RUN_IS_REFUSED", refused(lambda: plan(["grown_5"])) and plan(["grown-5"]) == [("grown", 5)])
    with tempfile.TemporaryDirectory(prefix="train-all-") as tmp:
        args = argparse.Namespace(home=Path(tmp))
        name = stage("scratch", 2)
        folder = args.home / "runs" / name
        folder.mkdir(parents=True)
        (args.home / "init").mkdir()
        (args.home / "init/G0-s2.pt").write_bytes(b"grown")
        run = dict(RECIPE, stage=name, seed=2, replay=True, source_sha256=digest(CODE), init="random-initialization", parent_sha256=None,
                   init_sha256=hashlib.sha256(b"grown").hexdigest())
        best = {"step": 7750, "score": 0.5, "sha256": "b", "decision": {"all": 14299}}
        whole = {"best": best, "marks": {m: {"sha256": m} for m in MARKS}, "parameters": 61728, "steps": 9750,
                 "termination": "saturated", "elapsed_s": 1.0}

        def record(result=None, **other):
            (folder / "run.json").write_text(json.dumps(dict(run, **other)), encoding="utf-8")
            (folder / "result.json").unlink(missing_ok=True)
            if result:
                (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
            return entry(args, "scratch", 2)
        good = record(whole)
        tooth("A_FINISHED_RUN_GIVES_ITS_FOUR_MODELS", bool(good) and good["seed"] == 2 and good["restarts"] == 0 and good["weights"] == {
            "best.pt": "b", "step-01000.pt": "1000", "step-03750.pt": "3750", "step-07500.pt": "7500"})
        tooth("A_RECORD_WITH_OTHER_DATA_SETTINGS_OR_TRAINER_STOPS_THE_SERIES", all(refused(lambda o=o: record(whole, **o)) for o in (
            {"source_sha256": "another trainer"}, {"train2_sha256": "other rows"}, {"init_sha256": "another start"}, {"lr": 0.002},
            {"seed": 3}, {"init": "grown"})))
        cut = dict(whole, marks={m: {"sha256": m} for m in MARKS[:2]})
        tooth("A_RUN_WITHOUT_ALL_ITS_MODELS_IS_NOT_FINISHED", record(cut) is None and record(dict(whole, best=None)) is None)
        ends = []
        for result, text in ((cut, ""), (None, "RuntimeError: the total norm is non-finite, so"), (None, "Killed")):
            record(result)
            (args.home / "runs" / (name + ".out")).write_text(text, encoding="utf-8")
            ends.append(ended_by_itself(args, "scratch", 2))
        (args.home / "runs" / (name + ".stopped-1")).mkdir()
        tooth("A_RUN_THAT_ENDED_BY_ITSELF_IS_KNOWN_FROM_A_KILLED_ONE", ends == [True, True, False] and record(whole)["restarts"] == 1)
    print("train_all check: 9 checks, failed %d" % len(failed))
    return 1 if failed else 0


def main():
    if sys.argv[1:] == ["check"]:
        return check()
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("home", "data", "rung1", "exam1", "parent"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=3)
    cli.add_argument("--only", nargs="*", default=[])
    return series(cli.parse_args())


if __name__ == "__main__":
    sys.exit(main())
