"""Tokenize identifiers / display names and rebuild them in another style."""
from __future__ import annotations

import random
import re

_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def detect_style(name: str) -> str:
    if " " in name:
        return "space"
    if "_" in name:
        return "snake"
    if "-" in name:
        return "kebab"
    if re.search(r"[a-z][A-Z]|[A-Z]{2}[a-z]", name):
        return "camel" if name[:1].islower() else "pascal"
    return "single"


def tokenize(name: str) -> list[str]:
    """Split a name into word tokens, keeping original casing of each token."""
    style = detect_style(name)
    if style == "space":
        return name.split(" ")
    if style == "snake":
        return [t for t in name.split("_") if t != ""]
    if style == "kebab":
        return [t for t in name.split("-") if t != ""]
    if style in ("camel", "pascal"):
        return _CAMEL.findall(name) or [name]
    return [name]


def is_identifier_like(name: str) -> bool:
    return re.fullmatch(r"[A-Za-z_][A-Za-z0-9_\-]*", name) is not None


def join(tokens: list[str], style: str) -> str:
    if style == "space":
        return " ".join(tokens)
    low = [t.lower() for t in tokens]
    if style == "snake":
        return "_".join(low)
    if style == "kebab":
        return "-".join(low)
    if style == "camel":
        return low[0] + "".join(t[:1].upper() + t[1:] for t in low[1:])
    if style == "pascal":
        return "".join(t[:1].upper() + t[1:] for t in low)
    if style == "single":
        return "".join(low)
    raise ValueError(style)


def match_case(new: str, like: str) -> str:
    if like.isupper() and len(like) > 1:
        return new.upper()
    if like[:1].isupper():
        return new[:1].upper() + new[1:]
    return new.lower()


IDENTIFIER_STYLES = ("snake", "camel", "pascal", "kebab")


def synonym_rename(
    name: str,
    synonyms: dict[str, list[str]],
    rng: random.Random,
    swap_prob: float = 0.7,
    restyle_prob: float = 0.3,
    allow_kebab: bool = False,
) -> str:
    """Replace tokens with synonyms and optionally change the casing style.

    Always returns a name different from the input (falls back to restyling,
    then to a generic prefix) so the perturbation is never a silent no-op.
    """
    style = detect_style(name)
    tokens = tokenize(name)
    candidates = [i for i, t in enumerate(tokens) if t.lower() in synonyms]
    new_tokens = list(tokens)
    swapped = False
    for i in candidates:
        if rng.random() < swap_prob:
            choice = rng.choice(synonyms[tokens[i].lower()])
            new_tokens[i] = match_case(choice, tokens[i])
            swapped = True
    if candidates and not swapped:  # force at least one swap when possible
        i = rng.choice(candidates)
        new_tokens[i] = match_case(rng.choice(synonyms[tokens[i].lower()]), tokens[i])

    # Multi-word synonyms ("look up") must be re-split for identifier styles.
    if style != "space":
        flat: list[str] = []
        for t in new_tokens:
            flat.extend(re.split(r"[\s_\-]+", t))
        new_tokens = [t for t in flat if t]

    new_style = style
    styles = [s for s in IDENTIFIER_STYLES if allow_kebab or s != "kebab"]
    if style != "space" and len(new_tokens) > 1 and rng.random() < restyle_prob:
        new_style = rng.choice([s for s in styles if s != style] or [style])
    if style == "single" and len(new_tokens) > 1:
        new_style = "snake"

    new = join(new_tokens, new_style) if style != "space" else " ".join(new_tokens)
    if new == name and style != "space" and len(tokens) > 1:
        new = join(tokens, next(s for s in styles if s != style))
    if new == name:
        prefix = rng.choice(["api", "tool", "svc", "fn"])
        new = f"{prefix} {name}" if style == "space" else f"{prefix}_{name}"
    return new


def opaque_name(rng: random.Random, prefix: str = "func") -> str:
    return f"{prefix}_{rng.getrandbits(32):08x}"
