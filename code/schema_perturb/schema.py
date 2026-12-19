"""Parse and render the ToolRL (rlla) prompt format.

A ToolRL system prompt embeds the tool schemas as text:

    In your response, you can use the following tools:
    1. Name: get_weather
    Description: Get the weather for a city.
    Parameters: {"city": {"description": "...", "type": "string"}}
    2. Name: ...

    **Steps for Each Turn**

Gold answers and dialogue history contain tool calls as one JSON object per line
inside ``<tool_call>\\n ... \\n</tool_call>``.
"""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from typing import Any

TOOLS_HEADER = "In your response, you can use the following tools:\n"
TOOLS_FOOTER = "\n\n**Steps for Each Turn**"

_TOOL_START = re.compile(r"^(\d+)\. Name: ", re.MULTILINE)
# API-Bank level 3 lists tools as "1. ToolName: description" (no Name:/Description:)
_TOOL_START_LOOSE = re.compile(r"^(\d+)\. (?=[^\n]*: )", re.MULTILINE)
_TOOL_CALL_BLOCK = re.compile(r"(<tool_call>\n)(.*?)(\n</tool_call>)", re.DOTALL)
_OBS_BLOCK = re.compile(r"<obs>.*?</obs>", re.DOTALL)


class SchemaParseError(ValueError):
    """The prompt or tool call is not in the expected rlla format."""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    # Exact json.dumps settings that reproduce the original Parameters text,
    # so an unmodified tool renders byte-identically.
    ensure_ascii: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def copy(self) -> "Tool":
        return Tool(
            name=self.name,
            description=self.description,
            parameters=json.loads(json.dumps(self.parameters)),
            ensure_ascii=self.ensure_ascii,
            extra=dict(self.extra),
        )


def _dumps_matching(obj: Any, raw: str) -> tuple[bool, bool]:
    """Return (ok, ensure_ascii) for the json.dumps setting that reproduces raw."""
    for ascii_flag in (False, True):
        if json.dumps(obj, ensure_ascii=ascii_flag) == raw:
            return True, ascii_flag
    return False, False


@dataclass
class ToolPrompt:
    """A system prompt split into prefix / tools / suffix."""

    prefix: str
    tools: list[Tool]
    suffix: str

    def render(self, style: str = "native") -> str:
        return self.prefix + render_tools(self.tools, style=style) + self.suffix


def parse_tool_prompt(instruction: str) -> ToolPrompt:
    start = instruction.find(TOOLS_HEADER)
    if start < 0:
        raise SchemaParseError("tools header not found")
    body_start = start + len(TOOLS_HEADER)
    end = instruction.find(TOOLS_FOOTER, body_start)
    if end < 0:
        raise SchemaParseError("tools footer not found")
    body = instruction[body_start:end]
    return ToolPrompt(
        prefix=instruction[:body_start],
        tools=parse_tools_block(body),
        suffix=instruction[end:],
    )


def parse_tools_block(body: str) -> list[Tool]:
    starts = list(_TOOL_START.finditer(body))
    layout = "name_desc"
    if not starts:
        starts = list(_TOOL_START_LOOSE.finditer(body))
        layout = "colon"
    if not starts:
        raise SchemaParseError("no tools in tools block")
    if starts[0].start() != 0:
        raise SchemaParseError("unexpected text before first tool")
    tools = []
    for i, m in enumerate(starts):
        if int(m.group(1)) != i + 1:
            raise SchemaParseError("tool numbering is not 1..n")
        chunk_end = starts[i + 1].start() - 1 if i + 1 < len(starts) else len(body)
        chunk = body[m.end():chunk_end]
        if i + 1 < len(starts) and body[chunk_end] != "\n":
            raise SchemaParseError("tools are not newline separated")
        tools.append(_parse_tool_chunk(chunk, layout))
    return tools


def _parse_tool_chunk(chunk: str, layout: str = "name_desc") -> Tool:
    p_idx = chunk.rfind("\nParameters: ")
    if p_idx < 0:
        raise SchemaParseError("tool chunk missing Parameters")
    head = chunk[:p_idx]
    if layout == "name_desc":
        d_idx = head.find("\nDescription: ")
        if d_idx < 0:
            raise SchemaParseError("tool chunk missing Description")
        name, description = head[:d_idx], head[d_idx + len("\nDescription: "):]
    else:
        c_idx = head.find(": ")
        if c_idx < 0:
            raise SchemaParseError("tool chunk missing 'Name: description'")
        name, description = head[:c_idx], head[c_idx + 2:]
    raw_params = chunk[p_idx + len("\nParameters: "):]

    syntax = "json"
    try:
        params = json.loads(raw_params)
    except json.JSONDecodeError:
        try:  # API-Bank writes parameters as Python dict literals
            params = ast.literal_eval(raw_params)
            syntax = "python"
        except (ValueError, SyntaxError) as e:
            raise SchemaParseError(f"parameters are not JSON/Python: {raw_params[:40]!r}") from e
    if not isinstance(params, dict):
        raise SchemaParseError("parameters are not an object")

    extra: dict[str, Any] = {"layout": layout, "syntax": syntax}
    ascii_flag = False
    if syntax == "json":
        ok, ascii_flag = _dumps_matching(params, raw_params)
    else:
        ok = repr(params) == raw_params
    if not ok:
        extra.update(raw_params=raw_params, orig_params_json=json.dumps(params))
    return Tool(name=name, description=description, parameters=params,
                ensure_ascii=ascii_flag, extra=extra)


def _params_text(t: Tool) -> str:
    # Unusually formatted parameters are kept verbatim while they are unchanged.
    if "raw_params" in t.extra and json.dumps(t.parameters) == t.extra["orig_params_json"]:
        return t.extra["raw_params"]
    if t.extra.get("syntax") == "python":
        return repr(t.parameters)
    return json.dumps(t.parameters, ensure_ascii=t.ensure_ascii)


def _render_native(i: int, t: Tool) -> str:
    if t.extra.get("layout") == "colon":
        return f"{i}. {t.name}: {t.description}\nParameters: {_params_text(t)}"
    return f"{i}. Name: {t.name}\nDescription: {t.description}\nParameters: {_params_text(t)}"


def render_tools(tools: list[Tool], style: str = "native") -> str:
    if style == "native":
        return "\n".join(_render_native(i, t) for i, t in enumerate(tools, 1))
    if style == "python":
        return "\n".join(_render_python(i, t) for i, t in enumerate(tools, 1))
    raise ValueError(f"unknown render style {style!r}")


_PY_TYPES = {"string": "str", "integer": "int", "number": "float", "boolean": "bool",
             "array": "list", "object": "dict", "float": "float", "int": "int", "str": "str"}


def _render_python(i: int, t: Tool) -> str:
    """Held-out schema style (P8): a Python signature with a docstring."""
    args, docs = [], []
    for pname, spec in t.parameters.items():
        spec = spec if isinstance(spec, dict) else {}
        ptype = _PY_TYPES.get(str(spec.get("type", "")).lower(), "Any")
        arg = f"{pname}: {ptype}"
        if "default" in spec:
            arg += f" = {json.dumps(spec['default'], ensure_ascii=False)}"
        args.append(arg)
        docs.append(f"        {pname} ({ptype}): {spec.get('description', '')}")
    doc = f'    """{t.description}'
    if docs:
        doc += "\n\n    Args:\n" + "\n".join(docs)
    doc += '\n    """'
    return f"{i}. Tool `{t.name}`:\n    def {t.name}({', '.join(args)}):\n{doc}"


# ---------------------------------------------------------------- tool calls

def parse_calls(block_body: str) -> list[dict[str, Any]]:
    """Parse the body of a <tool_call> block (one JSON object per line)."""
    calls = []
    for line in block_body.strip().split("\n"):
        call = json.loads(line)
        if not isinstance(call, dict) or "name" not in call:
            raise SchemaParseError("tool call without name")
        calls.append(call)
    return calls


def render_calls(calls: list[dict[str, Any]]) -> str:
    return "\n".join(json.dumps(c, ensure_ascii=False) for c in calls)


def map_tool_call_blocks(text: str, fn) -> str:
    """Apply fn(list_of_calls) -> list_of_calls to every <tool_call> block in text.

    Raises SchemaParseError if any block cannot be parsed, so callers never
    produce a half-remapped example.
    """
    def repl(m: re.Match) -> str:
        try:
            calls = parse_calls(m.group(2))
        except (json.JSONDecodeError, SchemaParseError) as e:
            raise SchemaParseError(f"unparseable tool_call block: {m.group(2)[:60]!r}") from e
        return m.group(1) + render_calls(fn(calls)) + m.group(3)

    n_blocks = len(_TOOL_CALL_BLOCK.findall(text))
    if text.count("<tool_call>") != n_blocks:
        raise SchemaParseError("a <tool_call> block is not in the '<tool_call>\\n...\\n</tool_call>' layout")
    return _TOOL_CALL_BLOCK.sub(repl, text)


def extract_gold_calls(output: str) -> list[dict[str, Any]] | None:
    """Gold tool calls as ToolRL's reward parses them, or None if no tool call."""
    if "<tool_call>" not in output:
        return None
    body = output.split("<tool_call>")[1].split("</tool_call>")[0].strip()
    return [json.loads(line) for line in body.split("\n")]


def map_obs_names(text: str, renames: dict[str, str]) -> str:
    """Rename `"name": "<old>"` entries inside <obs> blocks (tool results)."""
    if not renames:
        return text
    pattern = re.compile(
        r'("name":\s*)"(' + "|".join(re.escape(json.dumps(k)[1:-1]) for k in renames) + r')"'
    )
    escaped = {json.dumps(k)[1:-1]: json.dumps(v)[1:-1] for k, v in renames.items()}

    def obs_repl(m: re.Match) -> str:
        return pattern.sub(lambda n: f'{n.group(1)}"{escaped[n.group(2)]}"', m.group(0))

    return _OBS_BLOCK.sub(obs_repl, text)
