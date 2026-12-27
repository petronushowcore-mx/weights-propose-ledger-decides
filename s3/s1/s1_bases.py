"""Simple bases against the weights on a5, r1, d1t and values.

Bases: a conditional logistic regression (softmax over the admissible candidates of a row) and a naive Bayes over
"chosen / not chosen" candidates, both on the same visible fields the weights see (the instruction after model_row of
ladder.py, the candidate texts and their positions), ranking only inside the same code mask (ladder.py admissible for
rung 1, ladder2.py menu_mask for rung 2). Tuning uses only the training and the selection (dev) rows.

    python3 -B s1_bases.py DATA_DIR OUT_DIR

DATA_DIR holds the gzipped inputs named in PINS (their uncompressed bytes are checked against the pins) and the two
ladder sources. Stdlib only.
"""
import ast
import gzip
import hashlib
import json
import math
import os
import random
import sys
import time

PINS = {  # name -> sha256 of the uncompressed bytes
    "r1-train": "97bffde55a4075c05d2f8aabef6aeb445c9783d9bea2f83d873df31b95a12d2e",
    "r1-dev": "8147ecd63000d177fc500a4a6c3df110852ca94eaf6482112b324412c4f7371a",
    "d1-train": "615cf36e5dbf28d73cb80ada97cda31edb8c6fb909fa6ff767e76ab672ae816c",
    "d1-dev": "d497cd24aad663eb8dd3f537ca316d6ffa84f71b8265472e6fb0a833fd7aa6a5",
    "a5-exam": "3f1753cba4d5d52fa3ab5277f737483508d8486b76e95a62f235130fc4c274b5",
    "r1-holdout": "c2b3407be6c517be67f54401b164ca2245bccd8f5357413485c69ea97a637d92",
    "d1t-holdout": "9f482125083195458e1ff0f3b67a53ba4f12b674880688b2e00a0f0c9799e791",
    "values": "936833f6d3659f1d9d76417ea85d3208006edb3fe5279d7dd77d3e0c65977d0f",
    "L0-a5": "42d7c997d54d5d83c11b8e6830c9af2799a13257bc99354ce8e08ecbf6647367",
    "L0-r1": "d618c86ef1415ee346e05c1ad6854b33cbebe4e68317f266bfb30914212ebc8f",
    "G0-a5": "42d7c997d54d5d83c11b8e6830c9af2799a13257bc99354ce8e08ecbf6647367",
    "G0-r1": "d618c86ef1415ee346e05c1ad6854b33cbebe4e68317f266bfb30914212ebc8f",
    "G0-d1t-holdout": "572f498d6acdedb0fe080c111924ad726262401ef9b673a3c7cb9d16abd7a00e",
    "G0-values": "79478ca49150ad66fc70ce782360b7ea8a8c5f817a1328602048d41c93b7315a",
}
LADDER = "86363e8000fa6d2ca7ce6d556ecf0cd28a04907370799028e0dc6b12002c0e4c"   # ladder.py: model_row, admissible
LADDER2 = "350d2b3fda614dfd2d24ae841e907e93bc8256ae7ecba3c40522ee6088fac2cf"  # ladder2.py of G0: menu_mask
TESTS = {"a5": ("rung1", "a5-exam", {"L0": "L0-a5", "G0": "G0-a5"}),
         "r1": ("rung1", "r1-holdout", {"L0": "L0-r1", "G0": "G0-r1"}),
         "d1t": ("rung2", "d1t-holdout", {"G0": "G0-d1t-holdout"}),
         "values": ("rung2", "values", {"G0": "G0-values"})}
FIT = {"rung1": ("r1-train", "r1-dev", ("evidence_a", "evidence_b")), "rung2": ("d1-train", "d1-dev", ("decision",))}
THRESHOLD = 0.95
LR_EPOCHS = (1, 2, 4, 8)
LR_RATE, LR_L2, SEED = 0.1, 1e-6, 1213
NB_ALPHA = (0.1, 1.0)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(data_dir, name):
    raw = gzip.open(os.path.join(data_dir, name + ".jsonl.gz"), "rb").read()
    if sha(raw) != PINS[name]:
        raise SystemExit("REFUSED: %s differs from its pin" % name)
    return [json.loads(line) for line in raw.decode("utf-8").splitlines()]


def functions(path, digest, names, env):
    """The named functions of a pinned source, executed alone (no torch import): the mask and normalization are
    executed from the ladder sources in DATA_DIR, not reimplemented here."""
    text = open(path, "rb").read()
    if sha(text) != digest:
        raise SystemExit("REFUSED: %s differs from its pin" % path)
    tree = ast.parse(text.decode("utf-8"))
    found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if sorted(n.name for n in found) != sorted(names):
        raise SystemExit("REFUSED: %s lacks %s" % (path, names))
    exec(compile(ast.Module(body=found, type_ignores=[]), path, "exec"), env)
    return env


def flat(text):
    value = json.loads(text)
    return {k: v if isinstance(v, str) else json.dumps(v, sort_keys=True) for k, v in value.items()}


def candidate_features(inst, cands, i):
    c = cands[i - 1]
    dup = sum(1 for j in range(i - 1) if cands[j][1] == c[1])
    f = ["p=%d" % i, "d=%d" % dup, "p=%d|d=%d" % (i, dup)]
    for ck, cv in c[0].items():
        f.append("c:%s=%s" % (ck, cv))
        for ik, iv in inst.items():
            f.append("x:%s=%s|%s=%s" % (ik, iv, ck, cv))
            if iv == cv:
                f.append("e:%s~%s" % (ik, ck))
    return f


def prepare(rows, mask_of, model_row):
    """Per row: (id, labels dict, [(index, features)] over the admissible candidates, mask)."""
    out = []
    for r in rows:
        inst = flat(model_row(r)["instruction"])
        cands = [(flat(t), t) for t in r["candidates"]]
        mask = mask_of(r)
        slots = [i for i in range(1, len(mask)) if mask[i]]
        out.append((r["id"], {k: r.get(k) for k in ("evidence_a", "evidence_b", "decision")},
                    [(i, candidate_features(inst, cands, i)) for i in slots], mask))
    return out


def fit_lr(rows, field, dev, epochs=LR_EPOCHS, labels=None):
    rng = random.Random(SEED)
    w, best = {}, None
    order = list(range(len(rows)))
    for epoch in range(1, max(epochs) + 1):
        rng.shuffle(order)
        for k in order:
            slots = rows[k][2]
            y = labels[k] if labels is not None else rows[k][1][field]
            z = [sum(w.get(x, 0.0) for x in f) for _, f in slots]
            top = max(z)
            e = [math.exp(v - top) for v in z]
            s = sum(e)
            for (i, f), ei in zip(slots, e):
                g = ei / s - (1.0 if i == y else 0.0)
                if g:
                    for x in f:
                        w[x] = w.get(x, 0.0) * (1 - LR_RATE * LR_L2) - LR_RATE * g
        if epoch in epochs:
            right = sum(predict_lr(w, r) == r[1][field] for r in dev)
            if best is None or right > best[1]:
                best = (epoch, right, dict(w))
    return {"epoch": best[0], "dev_right": best[1], "dev_total": len(dev), "w": best[2]}


def predict_lr(w, row):
    best = None
    for i, f in row[2]:
        v = sum(w.get(x, 0.0) for x in f)
        if best is None or v > best[0]:
            best = (v, i)
    return best[1]


def fit_nb(rows, field, dev, labels=None):
    count = {True: {}, False: {}}
    total = {True: 0, False: 0}
    n = {True: 0, False: 0}
    for k, r in enumerate(rows):
        y = labels[k] if labels is not None else r[1][field]
        for i, f in r[2]:
            c = i == y
            n[c] += 1
            for x in f:
                count[c][x] = count[c].get(x, 0) + 1
                total[c] += 1
    vocab = len(set(count[True]) | set(count[False]))
    best = None
    for alpha in NB_ALPHA:
        m = {"count": count, "total": total, "n": n, "vocab": vocab, "alpha": alpha}
        right = sum(predict_nb(m, r) == r[1][field] for r in dev)
        if best is None or right > best[1]:
            best = (alpha, right)
    return {"count": count, "total": total, "n": n, "vocab": vocab, "alpha": best[0], "dev_right": best[1],
            "dev_total": len(dev)}


def predict_nb(m, row):
    a, v = m["alpha"], m["vocab"]
    prior = math.log(m["n"][True] / m["n"][False])
    best = None
    for i, f in row[2]:
        s = prior
        for x in f:
            s += math.log((m["count"][True].get(x, 0) + a) / (m["total"][True] + a * v))
            s -= math.log((m["count"][False].get(x, 0) + a) / (m["total"][False] + a * v))
        if best is None or s > best[0]:
            best = (s, i)
    return best[1]


def score(rows, answers, fields):
    """answers: id -> {field: index}. Whole = every field right. Also counts the field values outside the code mask."""
    by_id = {r[0]: r for r in rows}
    if set(answers) != set(by_id):
        raise SystemExit("REFUSED: answer ids differ from the test ids")
    whole = outside = 0
    per = {f: 0 for f in fields}
    for i, r in by_id.items():
        ok = True
        for f in fields:
            got = answers[i][f]
            per[f] += got == r[1][f]
            ok &= got == r[1][f]
            outside += not (isinstance(got, int) and 0 < got < len(r[3]) and r[3][got])
        whole += ok
    return {"right": whole, "total": len(by_id), "share": round(whole / len(by_id), 6),
            "passes_0_95": whole / len(by_id) >= THRESHOLD, "fields": per, "outside_mask": outside}


def no_label_leak(rows, mask_of, model_row, fields):
    """C2: features and masks of a row do not depend on its label (labels moved to another admissible slot)."""
    base = prepare(rows, mask_of, model_row)
    moved = []
    for r, b in zip(rows, base):
        slots = [i for i, _ in b[2]]
        moved.append(dict(r, **{f: slots[(slots.index(r[f]) + 1) % len(slots)] for f in fields}))
    other = prepare(moved, mask_of, model_row)
    changed = sum(a[1] != b[1] for a, b in zip(base, other))
    same = sum(a[2] == b[2] for a, b in zip(base, other))
    return same == len(rows) and changed == sum(len(b[2]) > 1 for b in base), same, changed, len(rows)


def controls(model_row):
    """C1 toy separation (both bases), C5 scorer on truth and one flip. C2 (no label leak) runs on real rows in main.
    C3 (inputs checked against their pins, answer ids equal to the test ids) and C4 (answers outside the code mask
    counted) are the refusals of load, functions and score and the outside_mask count, not entries of the controls."""
    rng = random.Random(7)

    def toy(n):
        rows = []
        for t in range(n):
            key = "v%d" % rng.randrange(40)
            cands = [json.dumps({"tag": "v%d" % rng.randrange(40)}) for _ in range(4)]
            y = rng.randrange(1, 5)
            cands[y - 1] = json.dumps({"tag": key})
            rows.append({"id": "toy%d" % t, "instruction": json.dumps({"tag": key}), "candidates": cands, "decision": y})
        return rows

    menu = lambda r: [False] + [True] * len(r["candidates"])  # noqa: E731
    train, test = prepare(toy(600), menu, model_row), prepare(toy(200), menu, model_row)
    lr = fit_lr(train, "decision", test)
    nb = fit_nb(train, "decision", test)
    c1 = lr["dev_right"] >= 0.9 * len(test) and nb["dev_right"] >= 0.9 * len(test)
    truth = {r[0]: {"decision": r[1]["decision"]} for r in test}
    flip = dict(truth)
    first = test[0][0]
    flip[first] = {"decision": test[0][1]["decision"] % 4 + 1}
    c5 = score(test, truth, ("decision",))["right"] == len(test) and \
        score(test, flip, ("decision",))["right"] == len(test) - 1
    return {"C1_toy_separation": [c1, lr["dev_right"], nb["dev_right"], len(test)], "C5_scorer": [c5]}


def main():
    data, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=False)
    started = time.time()
    l1 = functions(os.path.join(data, "ladder.py"), LADDER, ("model_row", "admissible"),
                   {"json": json, "FIELDS": ("evidence_a", "evidence_b")})
    l2 = functions(os.path.join(data, "ladder2.py"), LADDER2, ("menu_mask",), {})
    model_row = l1["model_row"]
    masks = {"rung1": l1["admissible"], "rung2": l2["menu_mask"]}
    result = {"controls": controls(model_row), "pins": PINS, "ladder_sha256": LADDER, "ladder2_sha256": LADDER2,
              "lr": {"epochs_grid": LR_EPOCHS, "rate": LR_RATE, "l2": LR_L2, "seed": SEED}, "nb_alpha_grid": NB_ALPHA,
              "fits": {}, "tests": {}}
    fitted = {}
    for rung, (tr, dv, fields) in FIT.items():
        raw = load(data, tr)
        result["controls"]["C2_no_label_leak_" + rung] = list(no_label_leak(raw[:2000], masks[rung], model_row, fields))
        train = prepare(raw, masks[rung], model_row)
        dev = prepare(load(data, dv), masks[rung], model_row)
        for f in fields:
            lr = fit_lr(train, f, dev)
            nb = fit_nb(train, f, dev)
            fitted[(rung, f)] = (lr, nb)
            result["fits"]["%s/%s" % (rung, f)] = {
                "train": len(train), "dev": len(dev),
                "lr": {k: lr[k] for k in ("epoch", "dev_right", "dev_total")},
                "nb": {k: nb[k] for k in ("alpha", "dev_right", "dev_total", "vocab")}}
            print("fit %s/%s lr epoch %d dev %d/%d · nb alpha %s dev %d/%d" % (
                rung, f, lr["epoch"], lr["dev_right"], len(dev), nb["alpha"], nb["dev_right"], len(dev)), flush=True)
    for name, (rung, test_name, weights) in TESTS.items():
        fields = FIT[rung][2]
        rows = prepare(load(data, test_name), masks[rung], model_row)
        table = {}
        table["lr"] = score(rows, {r[0]: {f: predict_lr(fitted[(rung, f)][0]["w"], r) for f in fields} for r in rows},
                            fields)
        table["nb"] = score(rows, {r[0]: {f: predict_nb(fitted[(rung, f)][1], r) for f in fields} for r in rows},
                            fields)
        for label, pin in weights.items():
            table[label] = score(rows, {a["id"]: {f: a[f] for f in fields} for a in load(data, pin)}, fields)
        result["tests"][name] = table
        print("%s: %s" % (name, " · ".join("%s %d/%d" % (k, v["right"], v["total"]) for k, v in table.items())),
              flush=True)
    passed = sum(v[0] for v in result["controls"].values())
    result["controls_passed"] = "%d/%d" % (passed, len(result["controls"]))
    result["seconds"] = round(time.time() - started, 1)
    with open(os.path.join(out, "s1-result.json"), "w", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=1, sort_keys=True)
    print("controls %s" % result["controls_passed"])
    if passed == len(result["controls"]):
        print("s1 bases: %d/%d" % (len(TESTS), len(TESTS)))  # closing line; numbers in s1-result.json
    return 0 if passed == len(result["controls"]) else 1


if __name__ == "__main__":
    sys.exit(main())
