# measured: exempt -- the program writes answers and counts nothing; chapter.py counts them and holds the counts against the table that came with the networks
"""The 90 networks of the outside series, asked again from their weights.

    python -B outside.py run --weights DIR --rows DIR --like CHECKPOINT --out FILE [--device cpu|cuda]        on the CPU when nothing is said
    python -B outside.py check                               the program's own checks, on the CPU

DIR of --weights holds the networks as they came, sNN/WAY-WIDTH.safetensors with the seeds 4 to 13, the ways l0, random and none and the widths 16, 24 and 32.
A network is one block of the family's decoder with two heads and one head for the decision, which works in four times the width. Whatever stood beside it
while it was trained is not in its file. It has the vocabulary of G0, and CHECKPOINT is a model of G0 that holds it. DIR of --rows holds
blind rows of rung 2, and every file NAME.jsonl there is asked. The lines of FILE are those of sweep.py without the step.
scores.csv, the table that came with the networks, gives the step 3750 for each of them. chapter.py counts the answers.
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
for place in (HERE, HERE.parent / "s4"):
    if (place / "sweep.py").is_file():
        sys.path.insert(0, str(place))
        break
import sweep  # noqa: E402  it puts the family's programs on the path

SEEDS, WIDTHS, WAYS = range(4, 14), (16, 24, 32), ("l0", "random", "none")


def names():
    return ["s%02d/%s-%d" % (seed, way, width) for seed in SEEDS for width in WIDTHS for way in WAYS]


def tensors_of(path):
    """The tensors of a safetensors file by name, without the prefix that all of them have."""
    import torch
    raw = Path(path).read_bytes()
    start = 8 + int.from_bytes(raw[:8], "little")
    out = {}
    for name, said in json.loads(raw[8:start]).items():
        if name != "__metadata__":
            if said["dtype"] != "F32" or not name.startswith("side."):
                raise SystemExit("REFUSED: %s in %s is not known here" % (name, path))
            begin, end = said["data_offsets"]
            out[name[5:]] = torch.frombuffer(bytearray(raw[start + begin:start + end]), dtype=torch.float32).reshape(said["shape"])
    return out


def network(tensors):
    """The network of these tensors. It answers in the form that sweep.py expects, the scores of the moves after an empty slot in the place of the decision."""
    import ladder2 as L2
    import torch
    vocab, width = tensors["backbone.token.weight"].shape
    cfg = L2.Config(vocab=vocab, context=len(tensors["backbone.pos.weight"]), width=width, layers=1, heads=2, hidden=len(tensors["backbone.blocks.0.up.weight"]))

    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = L2.Decoder(cfg)
            self.query, self.key = torch.nn.Linear(width, 4 * width), torch.nn.Linear(width, 4 * width, bias=False)

        def forward(self, ids, query_position, end_positions):
            net, row = self.backbone, torch.arange(len(ids), device=ids.device)
            h = net.norm(net.blocks[0](net.token(ids) + net.pos(torch.arange(ids.shape[1], device=ids.device))))
            scores = (self.key(h[row[:, None], end_positions.clamp_min(0)]) @ self.query(h[row, query_position])[:, :, None])[:, :, 0]
            return torch.nn.functional.pad(scores, (1, 0))[:, None].expand(-1, 3, -1)
    model = Network()
    model.load_state_dict(tensors, strict=True)
    return model.eval()


def run(args):
    import ladder2 as L2
    import torch
    L2.strict_fp32()
    device = torch.device(args.device)
    _model, tok = L2.open_best(args.like, "cpu")
    batches = sweep.Batches(device)
    sets = {p.stem: (sweep.load(p), sweep.digest(p)) for p in sorted(args.rows.glob("*.jsonl"))}
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        for name in names():
            path = args.weights / (name + ".safetensors")
            model = network(tensors_of(path)).to(device)
            for chosen, (rows, sha) in sets.items():
                answers = sweep.answers_of(model, tok, batches, "decision", chosen)(rows)
                out.write(json.dumps({"checkpoint": name, "sha256": sweep.digest(path), "set": chosen, "rows_sha256": sha, "mode": "plain", "answers": "".join(map(str, answers))}, sort_keys=True) + "\n")
    print("outside: %d networks on %d sets, answers sha256 %s" % (len(names()), len(sets), sweep.digest(args.out)))
    return 0


def check():
    import torch
    failed = []

    def tooth(name, ok, shown=""):
        print(("ok   " if ok else "FAIL ") + name, shown, flush=True)
        if not ok:
            failed.append(name)
    tooth("NINETY_NETWORKS_HAVE_NAMES_OF_THEIR_OWN", len(set(names())) == 90 and names()[0] == "s04/l0-16" and names()[-1] == "s13/none-32")
    torch.manual_seed(7)
    shapes = {"backbone.token.weight": (11, 4), "backbone.pos.weight": (9, 4), "backbone.norm.weight": (4,), "backbone.norm.bias": (4,), "query.weight": (16, 4), "query.bias": (16,), "key.weight": (16, 4)}
    shapes |= {"backbone.blocks.0." + k: v for k, v in {"attn_norm.weight": (4,), "attn_norm.bias": (4,), "ff_norm.weight": (4,), "ff_norm.bias": (4,), "qkv.weight": (12, 4), "proj.weight": (4, 4),
                                                        "up.weight": (5, 4), "down.weight": (4, 5)}.items()}
    made = {name: torch.randn(shape) for name, shape in shapes.items()}
    ids, last, ends = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 0, 0]]), torch.tensor([5, 3]), torch.tensor([[1, 3, 4], [0, 2, -1]])
    with torch.inference_mode():
        scores = network(made)(ids, last, ends)
        x = made["backbone.token.weight"][ids[0]] + made["backbone.pos.weight"][:6]  # the first row by hand, step by step

        def norm(v, name):
            return torch.nn.functional.layer_norm(v, (4,), made[name + ".weight"], made[name + ".bias"])
        q, k, v = (norm(x, "backbone.blocks.0.attn_norm") @ made["backbone.blocks.0.qkv.weight"].T).split(4, dim=1)
        heads = []
        for part in (slice(0, 2), slice(2, 4)):
            seen = (q[:, part] @ k[:, part].T / 2 ** 0.5).masked_fill(torch.ones(6, 6).triu(1).bool(), float("-inf"))
            heads.append(seen.softmax(1) @ v[:, part])
        x = x + torch.cat(heads, 1) @ made["backbone.blocks.0.proj.weight"].T
        x = x + torch.nn.functional.gelu(norm(x, "backbone.blocks.0.ff_norm") @ made["backbone.blocks.0.up.weight"].T, approximate="tanh") @ made["backbone.blocks.0.down.weight"].T
        x = norm(x, "backbone.norm")
        want = (x[ends[0]] @ made["key.weight"].T) @ (made["query.weight"] @ x[5] + made["query.bias"])
    tooth("THE_SCORES_ARE_THOSE_OF_THE_BLOCK_COUNTED_BY_HAND", scores.shape == (2, 3, 4) and torch.allclose(scores[0, 2, 1:], want, atol=1e-4), [round(float(v), 3) for v in want])
    print("outside check: 2 checks, failed %d" % len(failed))
    return 1 if failed else 0


def main():
    if sys.argv[1:] == ["check"]:
        return check()
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("cmd", choices=("run",))
    for name in ("weights", "rows", "like", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--device", default="cpu")
    return run(cli.parse_args())


if __name__ == "__main__":
    sys.exit(main())
