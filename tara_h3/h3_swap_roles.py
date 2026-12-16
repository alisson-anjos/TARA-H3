"""Experimental single-swap role readout over frozen Qwen word embeddings."""
import json
import re
from pathlib import Path

import torch
from torch.nn import functional as F

FORMAT = "latentflow_h3_swap_roles_v1"
RADIUS = 4
WIDTH = 64


def words(text):
    return re.findall(r"[\w]+(?:-[\w]+)*", text.casefold())


def labels(tokens, old, new):
    result = [0] * len(tokens)
    for role, name in enumerate((old, new), 1):
        span = words(name)
        hits = [i for i in range(len(tokens)) if tokens[i:i+len(span)] == span]
        if not span or len(hits) != 1 or any(result[hits[0]:hits[0]+len(span)]):
            raise ValueError(f"Expected one unambiguous span for {name!r} in {tokens}")
        result[hits[0]:hits[0]+len(span)] = [role] * len(span)
    return result


def dataset(path, limit):
    groups = {"fit": [], "validation": []}
    pairs, prompts = {}, {}
    with Path(path).open(encoding="utf-8") as source:
        for i, line in enumerate(source, 1):
            if i > limit:
                raise ValueError("Increase Calibration Prompts to include the full manifest")
            row = json.loads(line)
            split = row["split"]
            tokens = words(row["instruction"])
            if split not in groups or not 3 <= len(tokens) <= 64:
                raise ValueError(f"Invalid split or instruction length on line {i}")
            a, b = row["old"], row["new"]
            pair = tuple(sorted((tuple(words(a)), tuple(words(b)))))
            if pairs.setdefault(pair, split) != split or prompts.setdefault(tuple(tokens), split) != split:
                raise ValueError("Prompt or role pair crosses splits")
            groups[split].append((tokens, labels(tokens, a, b)))
    if not all(groups.values()):
        raise ValueError("Both fit and validation instructions are required")
    return groups


def initialize(checkpoint):
    from safetensors import safe_open

    # Fixed signed feature folding keeps the exported vocabulary small.
    gen = torch.Generator().manual_seed(9201)
    with safe_open(str(checkpoint), framework="pt", device="cpu") as f:
        name = "model.embed_tokens.weight"
        table = f.get_slice(name)
        size, width = table.get_shape()
        if width != 5120 or table.get_dtype() not in ("I8", "F16", "BF16", "F32"):
            raise ValueError("Expected the H3 Qwen3-VL 5120-wide embedding table")
        signs = torch.randint(0, 2, (width,), generator=gen).float() * 2 - 1
        folded = []
        for start in range(0, size, 2048):
            # One positive quantization scale per row cancels under normalization.
            x = table[start:start+2048].float() * signs
            folded.append(F.normalize(x.reshape(len(x), -1, WIDTH).sum(1)).half())
    depth = WIDTH * (2 * RADIUS + 1)
    return {"vocab": torch.cat(folded), "projection": torch.randn(depth, 512, generator=gen) / 3}


def features(rows, tokenizer, key):
    vocab = key["vocab"]
    unique = list(dict.fromkeys(w for row in rows for w in row))
    vectors = []
    for word in unique:
        ids = tokenizer.encode(" " + word, add_special_tokens=False).ids
        if not ids or max(ids) >= len(vocab):
            raise ValueError("Incompatible tokenizer")
        vectors.append(vocab[ids].float().mean(0))
    lookup = dict(zip(unique, F.normalize(torch.stack(vectors))))
    x = torch.cat([F.pad(torch.stack([lookup[w] for w in row]), (0, 0, RADIUS, RADIUS))
                   .unfold(0, 2 * RADIUS + 1, 1).flatten(1) for row in rows])
    return torch.cat((x, F.relu(x @ key["projection"]), torch.ones(len(x), 1)), 1)


def solve(gram, rhs, ridge):
    if not 0 < ridge < float("inf"):
        raise ValueError("Expected a positive ridge coefficient")
    reg = gram.diagonal().mean() * ridge
    return torch.linalg.solve(gram + torch.eye(len(gram)) * reg, rhs).float().contiguous()


_EDGE_RELATIONS = {
    "with", "into", "for", "to", "by", "look", "like", "become",
    "em", "por", "pelo", "pela", "para",
}
_LEADING_ARTICLES = {"the", "a", "an", "o", "os", "as", "um", "uma"}


def decode(tokens, roles):
    names = []
    for role in (1, 2):
        indices = [i for i, label in enumerate(roles) if label == role]
        if not indices or indices[-1] - indices[0] + 1 != len(indices):
            raise ValueError("Cannot identify a single source and replacement")
        span = [tokens[i] for i in indices]
        while len(span) > 1 and span[-1] in _EDGE_RELATIONS:
            span.pop()
        while len(span) > 1 and span[0] in _LEADING_ARTICLES:
            span.pop(0)
        names.append(" ".join(span))
    if names[0] == names[1]:
        raise ValueError("Source and replacement must differ")
    return tuple(names)


def infer(text, tokenizer, key):
    tokens = words(text)
    if not 3 <= len(tokens) <= 64:
        raise ValueError("Expected a short swap instruction")
    verbs = {
        "turn", "replace", "swap", "change", "transform", "convert", "alter", "put", "use",
        "switch", "substitute", "exchange", "modify", "edit", "make", "morph",
        "trocar", "troque", "substitua", "transforme", "mude", "mudar", "coloque", "colocar",
    }
    if not verbs.intersection(tokens[:5]) or set(tokens) & {"not", "never", "não", "and", "or", "e", "ou"}:
        raise ValueError("Expected one positive swap instruction. Use manual roles for complex edits.")
    relations = {
        "into", "to", "with", "for", "by", "instead", "place", "like", "become",
        "em", "por", "pelo", "pela", "para", "lugar",
    }
    if not set(tokens) & relations:
        raise ValueError("Missing swap relation. Use manual roles.")
    scores = features([tokens], tokenizer, key) @ key["readout"]
    return decode(tokens, scores.argmax(1).tolist())


def instruction(old, new):
    return (f"In <Video 1>, replace the {old} with the {new} from <Picture 1>. "
            "Keep everything else in <Video 1> unchanged.")
