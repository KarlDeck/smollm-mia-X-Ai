from __future__ import annotations

import random
import re
from typing import Iterable

_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


SYNONYM_SWAPS = {
    "big": "large",
    "small": "little",
    "king": "ruler",
    "queen": "monarch",
    "law": "statute",
    "story": "tale",
    "child": "kid",
    "house": "home",
    "forest": "woods",
}


def tokenize_surface(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def detokenize_surface(tokens: list[str]) -> str:
    out = []
    for i, tok in enumerate(tokens):
        if i > 0 and re.match(r"\w", tok) and re.match(r"\w", tokens[i - 1]):
            out.append(" ")
        elif i > 0 and re.match(r"\w", tok) and tokens[i - 1] in [".", ",", ";", ":", "!", "?"]:
            out.append(" ")
        out.append(tok)
    return "".join(out)


def perturb_text(text: str, rng: random.Random) -> str:
    tokens = tokenize_surface(text)
    if not tokens:
        return text

    mode = rng.choice(["drop", "swap", "synonym"])

    if mode == "drop" and len(tokens) >= 8:
        idx = rng.randrange(0, len(tokens))
        tokens.pop(idx)
        return detokenize_surface(tokens)

    if mode == "swap" and len(tokens) >= 10:
        idx = rng.randrange(0, len(tokens) - 1)
        tokens[idx], tokens[idx + 1] = tokens[idx + 1], tokens[idx]
        return detokenize_surface(tokens)

    synonym_indices = [i for i, tok in enumerate(tokens) if tok.lower() in SYNONYM_SWAPS]
    if synonym_indices:
        idx = rng.choice(synonym_indices)
        replacement = SYNONYM_SWAPS[tokens[idx].lower()]
        if tokens[idx][:1].isupper():
            replacement = replacement.capitalize()
        tokens[idx] = replacement
        return detokenize_surface(tokens)

    return text


def make_neighbors(text: str, n: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    return [perturb_text(text, rng) for _ in range(n)]
