"""Released weights + released code reproduce the archived answers. Run from the package root in an environment with
torch, safetensors and NumPy. It makes three answer comparisons, of L0 seed 1 on the a5 exam (ladder.py predict) against
the archived L0 predictions and of G0 seed 1 and G0 seed 2 on the values slice (ladder2.py predict --task decision)
against their archived values predictions. Blind inputs are the a5 exam rows and the values rows, both labelled, reduced
to id, instruction and candidates.

On a5 the archived L0 answers are all correct and identical to G0's, so that comparison shows only that the released
L0 weights answer every row correctly; it does not tell them from another model without errors. On the values slice
G0 seed 1 and G0 seed 2 are each wrong on some rows and disagree with each other on others, and those answers must
match as well. Each comparison line also counts the new answers that differ from the label.

It prints the device and the versions of Python, torch, safetensors, NumPy, CUDA and cuDNN, one line per answer
comparison, the number of values rows on which the new answers of G0 seeds 1 and 2 differ, one line per model comparing
every tensor of model.safetensors with the tensor of the same name in best.pt (names, dtype, shape and bytes), then four
controls, each a header line and a comparison line that must begin with FAIL. They are the a5 comparison against a copy
of the archived answers with one answer changed, two a5 comparisons of copies of both answer files, one with one row
removed and one with one field of one row removed, and the L0 tensor comparison against a copy of the safetensors
tensors with one element changed in memory. An answer comparison holds only when both files have the same ids, each
once, every compared field is present and, against the labelled inputs, the ids are theirs. Only when the three answer
comparisons and the three tensor comparisons are equal and all four controls failed does it print the closing line and
exit 0; otherwise it exits 1. WORK_DIR receives the blind inputs, the new predictions (earlier files of the same name
are replaced), the planted copy of the answers and the four copies of the controls with one row or one field removed
(L0-a5-short-new.jsonl, L0-a5-short-archived.jsonl, L0-a5-field-new.jsonl and L0-a5-field-archived.jsonl).

    python3 -B wp/reproduce_weights.py . WORK_DIR [--device cpu|cuda]      (default: cpu)
"""
import gzip
import json
import subprocess
import sys
from pathlib import Path

root, work = Path(sys.argv[1]), Path(sys.argv[2])
device = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"
work.mkdir(parents=True, exist_ok=True)
CODE = root / "family/ledger_pilot/handoff_evidence"
_v = subprocess.run([sys.executable, "-c", "import platform, torch, safetensors, numpy; print('Python %s, torch %s, "
                     "safetensors %s, NumPy %s, CUDA %s, cuDNN %s' % (platform.python_version(), torch.__version__, "
                     "safetensors.__version__, numpy.__version__, torch.version.cuda, "
                     "torch.backends.cudnn.version()))"], capture_output=True, text=True)
print("device: %s, %s" % (device, _v.stdout.strip() or "torch, safetensors or NumPy not found"), flush=True)


def lines(p):
    raw = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
    return [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]


def blind(rows, path):
    path.write_text("".join(json.dumps({k: r[k] for k in ("id", "instruction", "candidates")}, ensure_ascii=False)
                            + "\n" for r in rows), encoding="utf-8", newline="\n")


def run(args):
    r = subprocess.run([sys.executable, "-B"] + [str(a) for a in args], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("REFUSED: %s failed: %s" % (args[0], (r.stderr or r.stdout)[-600:]))
    return r.stdout


def compare(name, ours, theirs, fields, labelled=None):
    """Compares the new answers with the archived ones. The comparison holds only when both files have the same ids,
    each once, every compared field is present and the answers are equal; given the labelled inputs, the ids must
    also be exactly theirs."""
    a, b = lines(ours), lines(theirs)
    mine = {r["id"]: tuple(r.get(f) for f in fields) for r in a}
    ref = {r["id"]: tuple(r.get(f) for f in fields) for r in b}
    once = len(mine) == len(a) and len(ref) == len(b)
    present = all(v is not None for d in (mine, ref) for t in d.values() for v in t)
    inputs = set(mine) == {r["id"] for r in labelled} if labelled is not None else True
    same = sum(mine.get(i) == v for i, v in ref.items())
    ok = set(mine) == set(ref) and same == len(ref) and once and present and inputs
    wrong = ""
    if labelled is not None:
        label = {r["id"]: tuple(r.get(f) for f in fields) for r in labelled}
        wrong = "; differ from the label: %d" % sum(mine.get(i) != v for i, v in label.items())
    print("%s %s: %d of %d answers equal to %s (ids equal: %s; ids once: %s; fields present: %s; "
          "ids of the inputs: %s%s)"
          % ("ok  " if ok else "FAIL", name, same, len(ref), theirs.name, set(mine) == set(ref), once, present,
             inputs if labelled is not None else "not checked",
             wrong))
    return ok


def predict(script, checkpoint, inputs, out, *extra):
    out.unlink(missing_ok=True)
    run([CODE / script, "predict", "--checkpoint", checkpoint, *extra, "--inputs", inputs, "--out", out,
         "--device", device])
    return out


results = []
a5 = lines(root / "s3/s1/data/a5-exam.jsonl.gz")
blind(a5, work / "a5-blind.jsonl")
out1 = predict("ladder.py", root / "weights/L0-s1/best.pt", work / "a5-blind.jsonl", work / "L0-a5-pred.jsonl")
results.append(compare("L0 seed 1 on a5", out1, root / "s3/s1/data/L0-a5.jsonl.gz", ("evidence_a", "evidence_b"), a5))
values = lines(root / "archive/5-data/data-d1/merged/values.jsonl")
blind(values, work / "values-blind.jsonl")
out2 = predict("ladder2.py", root / "weights/G0-s1/best.pt", work / "values-blind.jsonl", work / "G0-values-pred.jsonl",
               "--task", "decision")
results.append(compare("G0 seed 1 on values", out2,
                       root / "archive/2-runs/host/arms2/ledger-ladder-r2-d1t-G0-s1/decisions/values-pred.jsonl",
                       ("decision",), values))
out3 = predict("ladder2.py", root / "weights/G0-s2/best.pt", work / "values-blind.jsonl",
               work / "G0s2-values-pred.jsonl", "--task", "decision")
results.append(compare("G0 seed 2 on values", out3, root / "s3/g0s2/values-pred.jsonl", ("decision",), values))
s1 = {r["id"]: r["decision"] for r in lines(out2)}
s2 = {r["id"]: r["decision"] for r in lines(out3)}
print("G0 seed 1 and seed 2: the new answers differ on %d of %d values rows" % (sum(s1[i] != s2.get(i) for i in s1),
                                                                               len(s1)))


def load_tensors(model):
    import torch
    from safetensors.torch import load_file
    st = load_file(str(root / "weights" / model / "model.safetensors"))
    pt = torch.load(str(root / "weights" / model / "best.pt"), map_location="cpu", weights_only=True)["model"]
    return st, pt


def tensors_equal(name, st, pt):
    """Compares the tensors of model.safetensors with those of best.pt. Both must have the same names and, tensor by
    tensor, the same dtype, shape and bytes."""
    same = sum(1 for k in st if k in pt and st[k].dtype == pt[k].dtype and tuple(st[k].shape) == tuple(pt[k].shape)
               and st[k].cpu().contiguous().numpy().tobytes() == pt[k].cpu().contiguous().numpy().tobytes())
    ok = set(st) == set(pt) and same == len(pt)
    print("%s tensors %s: %d of %d equal to best.pt (names equal: %s)" % ("ok  " if ok else "FAIL", name, same, len(pt),
                                                                         set(st) == set(pt)))
    return ok


tensor_results, loaded = [], {}
for model, name in (("L0-s1", "L0 seed 1"), ("G0-s1", "G0 seed 1"), ("G0-s2", "G0 seed 2")):
    loaded[model] = load_tensors(model)
    tensor_results.append(tensors_equal(name, *loaded[model]))
# a control, the same comparison against an archived file with one answer changed, must not pass
planted = [dict(r) for r in lines(root / "s3/s1/data/L0-a5.jsonl.gz")]
planted[0]["evidence_a"] = planted[0]["evidence_a"] % 7 + 1
(work / "L0-a5-planted.jsonl").write_text("".join(json.dumps(r) + "\n" for r in planted), encoding="utf-8",
                                          newline="\n")
print("control (one archived answer changed), expected FAIL:")
control_failed = not compare("  L0 seed 1 on a5 vs planted", out1, work / "L0-a5-planted.jsonl",
                             ("evidence_a", "evidence_b"), a5)
# two controls, with one row removed from both answer files and with one field of one row removed from both; the first
# must fail because the ids are not those of the inputs, the second because a compared field is missing
gone = lines(root / "s3/s1/data/L0-a5.jsonl.gz")[0]["id"]
for src, dst in ((out1, "L0-a5-short-new.jsonl"), (root / "s3/s1/data/L0-a5.jsonl.gz", "L0-a5-short-archived.jsonl")):
    (work / dst).write_text("".join(json.dumps(r) + "\n" for r in lines(src) if r["id"] != gone), encoding="utf-8",
                            newline="\n")
print("control (one row removed from both answer files), expected FAIL:")
short_failed = not compare("  L0 seed 1 on a5, one row removed", work / "L0-a5-short-new.jsonl",
                           work / "L0-a5-short-archived.jsonl", ("evidence_a", "evidence_b"), a5)
for src, dst in ((out1, "L0-a5-field-new.jsonl"), (root / "s3/s1/data/L0-a5.jsonl.gz", "L0-a5-field-archived.jsonl")):
    (work / dst).write_text("".join(json.dumps({k: v for k, v in r.items() if r["id"] != gone or k != "evidence_b"})
                                    + "\n" for r in lines(src)), encoding="utf-8", newline="\n")
print("control (one field removed from both answer files), expected FAIL:")
field_failed = not compare("  L0 seed 1 on a5, one field removed", work / "L0-a5-field-new.jsonl",
                           work / "L0-a5-field-archived.jsonl", ("evidence_a", "evidence_b"), a5)
# a control with one element of one tensor of a copy changed in memory; the tensor comparison must not pass
st, pt = loaded["L0-s1"]
changed = dict(st)
first = sorted(changed)[0]
changed[first] = changed[first].clone()
changed[first].view(-1)[0] += 1
print("control (one tensor element changed), expected FAIL:")
tensor_control_failed = not tensors_equal("  L0 seed 1 with one element changed", changed, pt)
done = (all(results) and all(tensor_results) and control_failed and tensor_control_failed and short_failed
        and field_failed)
if done:
    print("reproduced: %d of %d answer comparisons and %d of %d tensor comparisons; all four controls failed as "
          "required"
          % (len(results), len(results), len(tensor_results), len(tensor_results)))
sys.exit(0 if done else 1)
