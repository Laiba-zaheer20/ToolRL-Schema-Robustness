"""Schema perturbations that keep the ToolRL reward consistent.

Every perturbation edits the *schema the model sees* and records a Mapping
(old -> new tool names and parameter names). The same Mapping is applied to the
gold answer and to tool calls / tool results in the dialogue history, so the
gold call still gets the maximum reward and any prediction is scored exactly as
its inverse-mapped version would have been on the original example.

Perturbation IDs (see PLAN.md):
    P1 tool_rename_synonym   P2 tool_rename_opaque   P3 param_rename
    P4 shuffle (params + tool order)   P5 paraphrase   P6 distractors
    P8 python render style (held-out, eval only)
    P7 (type/format change) is not implemented yet: it changes gold values.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from . import naming
from .schema import (
    SchemaParseError,
    Tool,
    map_obs_names,
    map_tool_call_blocks,
    parse_tool_prompt,
)

VOCAB_DIR = Path(__file__).parent / "vocab"


# --------------------------------------------------------------------- config

@dataclass(frozen=True)
class PerturbConfig:
    """Probabilities are per example unless noted.

    p_any is the paper's perturbation ratio p: the chance an example is
    perturbed at all. When it is, each perturbation fires independently.
    """

    split: str = "train"                # vocab split: "train" | "heldout"
    p_any: float = 0.5
    p_tool_rename: float = 0.6
    tool_rename_per_tool: float = 0.8   # per tool, once tool renaming fires
    opaque_share: float = 0.25          # share of tool renames that are opaque (P2)
    p_param_rename: float = 0.5
    param_rename_per_param: float = 0.6
    p_shuffle_params: float = 0.5
    p_shuffle_tools: float = 0.5
    p_paraphrase: float = 0.5
    paraphrase_rule_prob: float = 0.6   # per matching phrase rule
    p_distractors: float = 0.3
    n_distractors: tuple[int, int] = (1, 3)
    render_style: str = "native"        # "python" = P8 held-out style
    paraphrase_cache: str | None = None  # JSON {description: [paraphrases]}

    @staticmethod
    def preset(name: str, **overrides: Any) -> "PerturbConfig":
        return replace(PRESETS[name], **overrides)


_OFF = dict(p_tool_rename=0.0, p_param_rename=0.0, p_shuffle_params=0.0,
            p_shuffle_tools=0.0, p_paraphrase=0.0, p_distractors=0.0)

PRESETS: dict[str, PerturbConfig] = {
    # training mix (P1-P6, train vocab); tune p_any in {0.25, 0.5, 0.75}
    "train": PerturbConfig(),
    # evaluation: perturb every example
    "eval_seen": PerturbConfig(p_any=1.0, p_tool_rename=1.0, p_param_rename=1.0,
                               p_shuffle_params=1.0, p_shuffle_tools=1.0,
                               p_paraphrase=1.0, p_distractors=0.5),
    "eval_heldout": PerturbConfig(split="heldout", p_any=1.0, p_tool_rename=1.0,
                                  p_param_rename=1.0, p_shuffle_params=1.0,
                                  p_shuffle_tools=1.0, p_paraphrase=1.0,
                                  p_distractors=0.5, render_style="python"),
    # single-perturbation presets for the per-type robustness breakdown
    "only_tool_synonym": PerturbConfig(p_any=1.0, **{**_OFF, "p_tool_rename": 1.0},
                                       opaque_share=0.0, tool_rename_per_tool=1.0),
    "only_tool_opaque": PerturbConfig(p_any=1.0, **{**_OFF, "p_tool_rename": 1.0},
                                      opaque_share=1.0, tool_rename_per_tool=1.0),
    "only_param_rename": PerturbConfig(p_any=1.0, **{**_OFF, "p_param_rename": 1.0},
                                       param_rename_per_param=1.0),
    "only_shuffle": PerturbConfig(p_any=1.0, **{**_OFF, "p_shuffle_params": 1.0,
                                                "p_shuffle_tools": 1.0}),
    "only_paraphrase": PerturbConfig(p_any=1.0, **{**_OFF, "p_paraphrase": 1.0}),
    "only_distractors": PerturbConfig(p_any=1.0, **{**_OFF, "p_distractors": 1.0}),
    "only_python_style": PerturbConfig(p_any=1.0, **_OFF, render_style="python"),
}


# ---------------------------------------------------------------------- vocab

@lru_cache(maxsize=None)
def load_synonyms(split: str) -> dict[str, list[str]]:
    raw = json.loads((VOCAB_DIR / "synonyms.json").read_text(encoding="utf-8"))
    return {k: v[split] for k, v in raw.items() if not k.startswith("_")}


@lru_cache(maxsize=None)
def load_phrase_rules(split: str) -> list[tuple[re.Pattern, list[str]]]:
    raw = json.loads((VOCAB_DIR / "phrases.json").read_text(encoding="utf-8"))
    idx = 1 if split == "train" else 2
    return [(re.compile(r[0]), r[idx]) for r in raw["rules"]]


@lru_cache(maxsize=None)
def load_paraphrase_cache(path: str) -> dict[str, list[str]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# -------------------------------------------------------------------- mapping

@dataclass
class Mapping:
    tools: dict[str, str] = field(default_factory=dict)                 # old -> new
    params: dict[str, dict[str, str]] = field(default_factory=dict)     # old tool -> {old: new}

    def is_identity(self) -> bool:
        return not self.tools and not any(self.params.values())

    def remap_call(self, call: dict[str, Any]) -> dict[str, Any]:
        old_name = call.get("name")
        new = dict(call)
        new["name"] = self.tools.get(old_name, old_name)
        pmap = self.params.get(old_name, {})
        if pmap and isinstance(call.get("parameters"), dict):
            new["parameters"] = {pmap.get(k, k): v for k, v in call["parameters"].items()}
        return new

    def remap_calls(self, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self.remap_call(c) for c in calls]

    def to_json(self) -> dict[str, Any]:
        return {"tools": self.tools, "params": {k: v for k, v in self.params.items() if v}}


# ------------------------------------------------------- parameter accessors

def _props(params: dict[str, Any]) -> dict[str, Any]:
    """Parameter dict, for both rlla style ({p: spec}) and JSON-schema style."""
    if params.get("type") in ("object", "dict") and isinstance(params.get("properties"), dict):
        return params["properties"]
    return params


def _set_props(params: dict[str, Any], props: dict[str, Any], renames: dict[str, str]) -> dict[str, Any]:
    if params.get("type") in ("object", "dict") and isinstance(params.get("properties"), dict):
        out = dict(params)
        out["properties"] = props
        if isinstance(params.get("required"), list):
            out["required"] = [renames.get(r, r) for r in params["required"]]
        return out
    return props


# ------------------------------------------------------------- perturbations

def _unique(name: str, taken: set[str]) -> str:
    if name not in taken:
        return name
    k = 2
    sep = " " if " " in name else "_"
    while f"{name}{sep}{k}" in taken:
        k += 1
    return f"{name}{sep}{k}"


def rename_tools(tools: list[Tool], cfg: PerturbConfig, rng: random.Random, mapping: Mapping) -> None:
    syn = load_synonyms(cfg.split)
    taken = {t.name for t in tools}
    for t in tools:
        if rng.random() >= cfg.tool_rename_per_tool:
            continue
        if rng.random() < cfg.opaque_share:
            new = naming.opaque_name(rng)
        else:
            new = naming.synonym_rename(t.name, syn, rng)
        new = _unique(new, taken - {t.name})
        if new != t.name:
            taken.discard(t.name)
            taken.add(new)
            mapping.tools[t.name] = new
            t.name = new


def rename_params(tools: list[Tool], cfg: PerturbConfig, rng: random.Random,
                  mapping: Mapping, original_names: list[str]) -> None:
    syn = load_synonyms(cfg.split)
    for t, old_tool in zip(tools, original_names):
        props = _props(t.parameters)
        if not props:
            continue
        renames: dict[str, str] = {}
        taken = set(props)
        for p in list(props):
            if rng.random() >= cfg.param_rename_per_param or not naming.is_identifier_like(p):
                continue
            new = naming.synonym_rename(p, syn, rng, restyle_prob=0.2)
            if not naming.is_identifier_like(new):
                continue
            new = _unique(new.replace(" ", "_"), taken - {p})
            if new != p:
                taken.discard(p)
                taken.add(new)
                renames[p] = new
        if renames:
            new_props = {renames.get(k, k): v for k, v in props.items()}
            t.parameters = _set_props(t.parameters, new_props, renames)
            mapping.params.setdefault(old_tool, {}).update(renames)


def shuffle_params(tools: list[Tool], rng: random.Random) -> None:
    for t in tools:
        props = _props(t.parameters)
        if len(props) > 1:
            items = list(props.items())
            rng.shuffle(items)
            t.parameters = _set_props(t.parameters, dict(items), {})


def paraphrase(text: str, cfg: PerturbConfig, rng: random.Random) -> str:
    if cfg.paraphrase_cache:
        options = load_paraphrase_cache(cfg.paraphrase_cache).get(text)
        if options:
            return rng.choice(options)
    out = text
    for pattern, choices in load_phrase_rules(cfg.split):
        if pattern.search(out) and rng.random() < cfg.paraphrase_rule_prob:
            choice = rng.choice(choices)
            out = pattern.sub(lambda _m, c=choice: c, out)
    return out


def paraphrase_tools(tools: list[Tool], cfg: PerturbConfig, rng: random.Random) -> None:
    for t in tools:
        t.description = paraphrase(t.description, cfg, rng)
        for spec in _props(t.parameters).values():
            if isinstance(spec, dict) and isinstance(spec.get("description"), str):
                spec["description"] = paraphrase(spec["description"], cfg, rng)


def add_distractors(tools: list[Tool], pool: list[Tool], cfg: PerturbConfig,
                    rng: random.Random, gold_names: Iterable[str]) -> int:
    if not pool:
        return 0
    taken = {t.name for t in tools}
    gold_tokens = {tok.lower() for n in gold_names for tok in naming.tokenize(n)}
    sample = rng.sample(pool, min(len(pool), 300))
    sample = [t for t in sample if t.name not in taken]
    # prefer tools that share a name token with the gold tools ("similar-looking")
    sample.sort(key=lambda t: (-len(gold_tokens & {x.lower() for x in naming.tokenize(t.name)}),
                               rng.random()))
    k = rng.randint(*cfg.n_distractors)
    added = 0
    for cand in sample:
        if added >= k:
            break
        if cand.name in taken:
            continue
        new_tool = cand.copy()
        # render the distractor in the same layout/syntax as the tools it joins
        for key in ("layout", "syntax"):
            if key in tools[0].extra:
                new_tool.extra[key] = tools[0].extra[key]
        new_tool.extra.pop("raw_params", None)
        new_tool.ensure_ascii = tools[0].ensure_ascii
        tools.insert(rng.randint(0, len(tools)), new_tool)
        taken.add(cand.name)
        added += 1
    return added


# ------------------------------------------------------ free-text mentions

_BLOCKS = re.compile(r"<tool_call>.*?</tool_call>|<obs>.*?</obs>", re.DOTALL)


def _mentionable(name: str) -> bool:
    """Only rewrite free-text mentions of distinctive names (not 'advanced')."""
    if " " in name:
        return len(name.split()) >= 2
    style = naming.detect_style(name)
    return naming.is_identifier_like(name) and style in ("snake", "camel", "pascal", "kebab")


def replace_mentions(text: str, renames: dict[str, str]) -> str:
    """Rename tool mentions in free text, leaving <tool_call>/<obs> blocks alone."""
    renames = {k: v for k, v in renames.items() if _mentionable(k)}
    if not renames or not text:
        return text
    pat = re.compile(r"(?<![\w])(" + "|".join(
        re.escape(k) for k in sorted(renames, key=len, reverse=True)) + r")(?![\w])")
    out, last = [], 0
    for m in _BLOCKS.finditer(text):
        out.append(pat.sub(lambda n: renames[n.group(1)], text[last:m.start()]))
        out.append(m.group(0))
        last = m.end()
    out.append(pat.sub(lambda n: renames[n.group(1)], text[last:]))
    return "".join(out)


# ------------------------------------------------------------------- example

@dataclass
class PerturbResult:
    example: dict[str, Any]
    applied: list[str]
    mapping: Mapping
    skipped: str | None = None


def gold_tool_names(output: str) -> list[str]:
    names: list[str] = []

    def collect(calls):
        names.extend(c["name"] for c in calls)
        return calls

    map_tool_call_blocks(output, collect)
    return names


def perturb_example(example: dict[str, Any], cfg: PerturbConfig, rng: random.Random,
                    pool: list[Tool] | None = None) -> PerturbResult:
    """Return a perturbed copy of an rlla example {instruction, input, output}.

    Never raises on bad data: unparseable examples come back unchanged with
    `skipped` set, so a dataset build can report how many were affected.
    """
    try:
        return _perturb(example, cfg, rng, pool or [])
    except (SchemaParseError, json.JSONDecodeError) as e:
        return PerturbResult(dict(example), [], Mapping(), skipped=f"parse: {e}")


def _perturb(example, cfg, rng, pool) -> PerturbResult:
    tp = parse_tool_prompt(example["instruction"])
    gold = gold_tool_names(example["output"])
    # History calls must be parseable (else we cannot remap them consistently),
    # but may use tools that are no longer listed; those are never renamed.
    history = gold_tool_names(example.get("input", ""))
    schema_names = {t.name for t in tp.tools}
    missing = [n for n in gold if n not in schema_names]
    gold += [n for n in history if n in schema_names]
    if missing:
        return PerturbResult(dict(example), [], Mapping(),
                             skipped=f"call to tool not in schema: {missing[0]!r}")

    if rng.random() >= cfg.p_any and cfg.render_style == "native":
        return PerturbResult(dict(example), [], Mapping())

    tools = [t.copy() for t in tp.tools]
    mapping = Mapping()
    applied: list[str] = []

    if rng.random() < cfg.p_distractors:
        if add_distractors(tools, pool, cfg, rng, gold):
            applied.append("distractors")
    original_names = [t.name for t in tools]
    if rng.random() < cfg.p_tool_rename:
        rename_tools(tools, cfg, rng, mapping)
        if mapping.tools:
            applied.append("tool_rename")
    if rng.random() < cfg.p_param_rename:
        rename_params(tools, cfg, rng, mapping, original_names)
        if any(mapping.params.values()):
            applied.append("param_rename")
    if rng.random() < cfg.p_shuffle_params:
        shuffle_params(tools, rng)
        applied.append("shuffle_params")
    if rng.random() < cfg.p_shuffle_tools and len(tools) > 1:
        rng.shuffle(tools)
        applied.append("shuffle_tools")
    if rng.random() < cfg.p_paraphrase:
        paraphrase_tools(tools, cfg, rng)
        applied.append("paraphrase")
    if cfg.render_style != "native":
        applied.append(f"style_{cfg.render_style}")

    if mapping.tools:
        for t in tools:
            t.description = replace_mentions(t.description, mapping.tools)

    tp.tools = tools
    new = dict(example)
    new["instruction"] = tp.render(style=cfg.render_style)
    for key in ("input", "output"):
        text = example.get(key, "")
        text = map_tool_call_blocks(text, mapping.remap_calls)
        text = map_obs_names(text, mapping.tools)
        text = replace_mentions(text, mapping.tools)
        new[key] = text
    return PerturbResult(new, applied, mapping)


def build_tool_pool(examples: Iterable[dict[str, Any]]) -> list[Tool]:
    """All distinct tools in a dataset, used as the distractor pool (P6)."""
    seen: dict[str, Tool] = {}
    for ex in examples:
        try:
            for t in parse_tool_prompt(ex["instruction"]).tools:
                seen.setdefault(t.name, t)
        except SchemaParseError:
            continue
    return list(seen.values())


def example_rng(seed: int, index: int) -> random.Random:
    """Deterministic, order-independent RNG per example."""
    return random.Random(f"{seed}:{index}")
