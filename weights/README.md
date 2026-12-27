# Weights

Three small decoder models of the ladder, each in two files with the same tensors. They are under CC BY-NC 4.0, which
does not permit commercial use; see `LICENSE` in the root of the repository.

| folder | model | rung | parameters | `best.pt` SHA-256 | `model.safetensors` SHA-256 |
|---|---|---|---|---|---|
| `L0-s1` | L0, seed 1 | rung 1 | 54 848 | `8211c74549b35d2657bf0f5fb6782ee04daee9186a56cb1a58bb3dc30c09158c` | `04d598d2fb6c1a632cc8c1d3c946c76299589c268ef5ed296d745c8945043476` |
| `G0-s1` | G0, seed 1 | rung 2 | 61 728 | `6a56634bcee763e386fd2d018eb692a9d82fe71eb8bf6cd00a186e0203b505d0` | `c5168ed82c3d1f6a667cdc159b1e0acb1eab5b657c19c428f3d88924735d13a4` |
| `G0-s2` | G0, seed 2 | rung 2 | 61 728 | `51e7015842b599a64b9286845d2ca4227c4122f31d68c35cf01d2abbd1895bd1` | `2d085a1403ad51b364f762c29b97a459212203460e58d9ebd802674a30df0075` |

- `best.pt` of L0 seed 1 is the checkpoint file its training run saved, and its checksum is the `parent_sha256` in the run
  record of G0 seed 1 (`archive/2-runs/guest/ledger-ladder-r2-d1t-G0-s1/run.json`) and in the training records inside
  the `best.pt` files of G0 seeds 1 and 2. For G0 no run record of the release names the checksum of the saved file. Each `best.pt` is a PyTorch pickle. Besides the tensors (key `model`) it holds the
  configuration, the tokenizer pieces and the training record. Loading a pickle can execute code; load it with
  `torch.load(path, map_location="cpu", weights_only=True)`, as `wp/reproduce_weights.py` does, which succeeds for
  all three. The tensors were saved on a GPU, so without `map_location` the call needs CUDA.
- `model.safetensors` holds the same tensors (16 per model, float32) for safe loading. Every tensor has the same name,
  dtype, shape and bytes as in `best.pt`; `wp/reproduce_weights.py` checks this. The configuration and the tokenizer
  pieces are only in `best.pt`.
