"""Repeats the recount of the run of Section 5 and the harness with one command, in a new copy of the run's folder.

    NC25OL_ROOT=... COURA_ROOT=... python3 -B wp/reproduce_numbers.py --input wp/reproduce_numbers.json --out OUT

The input file names the folder of the run, the SHA-256 that its recount must have and the line with which the harness
must close. The program copies that folder into OUT without the stored recount, has s3/s3_report.py write the recount
anew there and runs wp/harness_wp.py on the copy. No file of the release is written.

It exits with 0 when the new recount has that SHA-256 and the harness exits with 0 and closes with that line, and with
1 when one of these does not hold. It ends with INPUT_ERROR and exit code 2, before anything is copied, when the input
has another form, when the folder of the run lies outside this release or holds no result, and when OUT exists, cannot
be made or lies inside the folder of the run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
RECOUNT = "s3-report-12.json"
KEYS = ("harness_closes_with", "recount_sha256", "run_folder")


class InputError(Exception):
    pass


def read_input(path):
    """Returns what the input file asks for and the folder of the run."""
    try:
        asked = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as failure:
        raise InputError("%s is not a readable JSON file (%s)" % (path, type(failure).__name__)) from failure
    if not isinstance(asked, dict) or sorted(asked) != list(KEYS):
        raise InputError("the input must hold exactly the keys " + ", ".join(KEYS))
    for key in KEYS:
        if not isinstance(asked[key], str) or not asked[key]:
            raise InputError(key + " must be a string that is not empty")
    if not re.fullmatch("[0-9a-f]{64}", asked["recount_sha256"]):
        raise InputError("recount_sha256 must be 64 hexadecimal digits in lower case")
    try:
        folder = (ROOT / asked["run_folder"]).resolve()
        usable = folder.is_relative_to(ROOT) and (folder / "s3-result.json").is_file()
    except (OSError, ValueError, RuntimeError):  # a name with a NUL, or a circle of links
        usable = False
    if not usable:
        raise InputError("run_folder must name a folder of this release that holds s3-result.json")
    return asked, folder


def make_folder(path, folder):
    """Makes the new folder and returns it."""
    out = Path(path).absolute()
    if out.resolve().is_relative_to(folder):
        raise InputError("%s lies inside the folder of the run" % out)
    try:
        out.mkdir(parents=True)
    except OSError as failure:
        raise InputError("%s cannot be made (%s)" % (out, type(failure).__name__)) from failure
    return out


def run(script, *arguments):
    """Runs a script of the release, prints what it prints and returns its exit code and its last line."""
    done = subprocess.run([sys.executable, "-B", str(ROOT / script), *arguments], stdout=subprocess.PIPE, text=True,
                          encoding="utf-8", errors="replace", check=False)
    print(done.stdout, end="", flush=True)
    return done.returncode, (done.stdout.strip().splitlines() or [""])[-1]


def main():
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--input", required=True)
    cli.add_argument("--out", required=True)
    args = cli.parse_args()
    try:
        asked, folder = read_input(args.input)
        out = make_folder(args.out, folder)
    except InputError as failure:
        print("INPUT_ERROR %s" % failure, file=sys.stderr)
        return 2
    shutil.copytree(folder, out, ignore=shutil.ignore_patterns(RECOUNT), dirs_exist_ok=True)
    out.chmod(0o755)  # the copy took the mode of the run's folder, and the recount has to write here
    code, _line = run("s3/s3_report.py", str(out))
    if code:
        print("the recount ended with exit code %d" % code)
        return 1
    found = hashlib.sha256((out / RECOUNT).read_bytes()).hexdigest()
    if found != asked["recount_sha256"]:
        print("the recount has the SHA-256 %s, which is not the one that the input names" % found)
        return 1
    print("the recount has the SHA-256 that the input names", flush=True)
    code, line = run("wp/harness_wp.py", "--s3", str(out))
    if code or line != asked["harness_closes_with"]:
        print("the harness ended with exit code %d and the line %r" % (code, line))
        return 1
    print("the harness closed with the line that the input names")
    return 0


if __name__ == "__main__":
    sys.exit(main())
