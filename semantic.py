"""Local BGE-small-zh-v1.5 inference, adapted from the studio search engine."""
from pathlib import Path
import json
import math
import os
import struct

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from tokenizers import Tokenizer


def weights(path):
    """Read the float32 tensors in the original, trusted BGE checkpoint."""
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError("truncated checkpoint")
    start = 8 + struct.unpack("<Q", raw[:8])[0]
    if not 8 < start <= min(10_000_008, len(raw)):
        raise ValueError("invalid safetensors header length")
    header = json.loads(raw[8:start])
    tensors = {}
    for name, item in header.items():
        if name == "__metadata__":
            continue
        if item["dtype"] != "F32":
            continue
        left, right = item["data_offsets"]
        count = math.prod(item["shape"])
        if not (0 <= left < right <= len(raw) - start and right - left == 4 * count):
            raise ValueError(f"invalid tensor offsets for {name}")
        tensors[name] = np.frombuffer(
            raw, "<f4", count=count, offset=start + left
        ).reshape(item["shape"])
    word = tensors.get("embeddings.word_embeddings.weight")
    if word is None or word.shape != (21128, 512):
        raise ValueError("expected the float32 BAAI/bge-small-zh-v1.5 checkpoint")
    return tensors


class Model:
    def __init__(self, folder):
        folder = Path(folder)
        self.params = weights(folder / "model.safetensors")
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=110)

    def embed(self, text):
        """Return a normalized 512-dimensional CLS vector for one text."""
        w = self.params

        def norm(x, key):
            z = x - x.mean(-1, keepdims=True)
            y = z / np.sqrt((z * z).mean(-1, keepdims=True) + 1e-12)
            return y * w[key + ".weight"] + w[key + ".bias"]

        def linear(x, key):
            return x @ w[key + ".weight"].T + w[key + ".bias"]

        ids = self.tokenizer.encode(text).ids
        n = len(ids)
        x = norm(
            w["embeddings.word_embeddings.weight"][ids]
            + w["embeddings.position_embeddings.weight"][:n]
            + w["embeddings.token_type_embeddings.weight"][0],
            "embeddings.LayerNorm",
        )
        for i in range(4):
            prefix = f"encoder.layer.{i}."
            q, k, v = [
                linear(x, prefix + "attention.self." + name).reshape(n, 8, 64).transpose(1, 0, 2)
                for name in ("query", "key", "value")
            ]
            scores = q @ k.transpose(0, 2, 1) / 8
            attention = np.exp(scores - scores.max(-1, keepdims=True))
            attention /= attention.sum(-1, keepdims=True)
            context = (attention @ v).transpose(1, 0, 2).reshape(n, 512)
            x = norm(x + linear(context, prefix + "attention.output.dense"),
                     prefix + "attention.output.LayerNorm")
            y = linear(x, prefix + "intermediate.dense")
            # GELU approximation used by the original desktop implementation.
            y = 0.5 * y * (1 + np.tanh(0.79788456 * (y + 0.044715 * y * y * y)))
            x = norm(x + linear(y, prefix + "output.dense"), prefix + "output.LayerNorm")
        return x[0] / np.linalg.norm(x[0])
