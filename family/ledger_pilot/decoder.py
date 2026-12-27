"""Shared decoder architecture and a reversible vocabulary fitted to pilot training text."""
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import re

import torch
from torch import nn
from torch.nn import functional as F

PAD, BOS, ANSWER, EOS = range(256, 260)
TEXT_START = EOS + 1
PIECE = re.compile(r"\w+|[^\w\s]|\s")
HEX64 = re.compile(r"[a-fA-F0-9]{64}")


def lexical_pieces(text):
    for token in PIECE.findall(text):
        if HEX64.fullmatch(token):
            # Keep arbitrary digests compositional. Identical pieces share a token within and across records.
            yield from (token[i:i+2] for i in range(0, 64, 2))
        else:
            yield token


def json_text(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Tokenizer:
    """Whole frequent training words, then known Unicode characters, then literal UTF-8 bytes."""

    def __init__(self, pieces):
        self.pieces = list(pieces)
        self.codes = {piece: TEXT_START + i for i, piece in enumerate(self.pieces)}

    @classmethod
    def fit(cls, texts, limit=4096):
        words = Counter()
        letters = Counter()
        for text in texts:
            for piece in lexical_pieces(text):
                letters.update(c for c in piece if ord(c) >= 128)
                if len(piece) > 1:
                    words[piece] += 1
        candidates = sorted(letters, key=lambda x: (-letters[x], x))
        candidates.extend(sorted((w for w in words if words[w] >= 2), key=lambda x: (-words[x], x)))
        return cls(candidates[:limit - TEXT_START])

    @property
    def vocab(self):
        return TEXT_START + len(self.pieces)

    def encode(self, text):
        result = []
        for piece in lexical_pieces(text):
            if piece in self.codes:
                result.append(self.codes[piece])
            else:
                for char in piece:
                    if char in self.codes:
                        result.append(self.codes[char])
                    else:
                        result.extend(char.encode("utf-8"))
        return result

    def decode(self, tokens):
        data = bytearray()
        for token in tokens:
            if token < 256:
                data.append(token)
            elif TEXT_START <= token < self.vocab:
                data.extend(self.pieces[token - TEXT_START].encode("utf-8"))
            else:
                raise ValueError(f"Unexpected control token {token} in text")
        return data.decode("utf-8")

    def prompt(self, text):
        return [BOS, *self.encode(text), ANSWER]


@dataclass(frozen=True)
class Config:
    vocab: int
    context: int = 2048
    width: int = 2048
    layers: int = 16
    heads: int = 32
    hidden: int = 8192


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        self.attn_norm = nn.LayerNorm(cfg.width)
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width, bias=False)
        self.proj = nn.Linear(cfg.width, cfg.width, bias=False)
        self.ff_norm = nn.LayerNorm(cfg.width)
        self.up = nn.Linear(cfg.width, cfg.hidden, bias=False)
        self.down = nn.Linear(cfg.hidden, cfg.width, bias=False)

    def forward(self, x, cache=None, offset=0):
        b, length, width = x.shape
        packed = self.qkv(self.attn_norm(x)).reshape(b, length, 3, self.heads, width // self.heads)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        if cache is not None:
            cached_k, cached_v = cache
            cached_k[:, :, offset:offset + length].copy_(k)
            cached_v[:, :, offset:offset + length].copy_(v)
            k, v = cached_k[:, :, :offset + length], cached_v[:, :, :offset + length]
        # A single incremental query at the end can see every cached key.
        if offset and length != 1:
            raise ValueError("Incremental decoding appends one token")
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=(offset == 0))
        x = x + self.proj(attended.transpose(1, 2).reshape(b, length, width))
        return x + self.down(F.gelu(self.up(self.ff_norm(x)), approximate="tanh"))


class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token = nn.Embedding(cfg.vocab, cfg.width)
        self.pos = nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)

    def initialize(self):
        for mod in self.modules():
            if isinstance(mod, (nn.Embedding, nn.Linear)):
                nn.init.normal_(mod.weight, std=0.02)
        for block in self.blocks:
            for weight in (block.proj.weight, block.down.weight):
                nn.init.normal_(weight, std=0.02 / math.sqrt(2 * self.cfg.layers))

    def forward(self, ids, caches=None, offset=0, last_only=False):
        positions = torch.arange(offset, offset + ids.shape[1], device=ids.device)
        x = self.token(ids) + self.pos(positions)
        for i, block in enumerate(self.blocks):
            x = block(x, None if caches is None else caches[i], offset)
        if last_only:
            x = x[:, -1:]
        return F.linear(self.norm(x), self.token.weight)


def precision(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8"))
    tmp.replace(path)


def clock_utc():
    return datetime.now(timezone.utc).isoformat()
