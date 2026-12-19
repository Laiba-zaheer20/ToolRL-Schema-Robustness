"""The parser must reproduce real ToolRL prompts byte-for-byte."""
from collections import Counter

from schema_perturb.schema import SchemaParseError, extract_gold_calls, parse_tool_prompt


def test_parse_render_identity_on_real_data(rl_data):
    failures = Counter()
    for ex in rl_data:
        try:
            tp = parse_tool_prompt(ex["instruction"])
        except SchemaParseError as e:
            failures[str(e).split(":")[0]] += 1
            continue
        assert tp.render() == ex["instruction"]
    # A handful of malformed samples are expected (e.g. non-JSON Parameters);
    # anything more means the parser is wrong.
    assert sum(failures.values()) <= 0.01 * len(rl_data), failures


def test_gold_calls_parse(rl_data):
    n_tool = 0
    for ex in rl_data:
        calls = extract_gold_calls(ex["output"])
        if calls is not None:
            n_tool += 1
            assert all("name" in c for c in calls)
    assert n_tool > 0.5 * len(rl_data)


def test_toy_prompt():
    instr = (
        "Header\nIn your response, you can use the following tools:\n"
        '1. Name: get_weather\nDescription: Get weather.\nParameters: {"city": {"type": "string"}}\n'
        "2. Name: Search Books\nDescription: Find books.\nParameters: {}"
        "\n\n**Steps for Each Turn**\nrest"
    )
    tp = parse_tool_prompt(instr)
    assert [t.name for t in tp.tools] == ["get_weather", "Search Books"]
    assert tp.tools[0].parameters == {"city": {"type": "string"}}
    assert tp.render() == instr
    py = tp.render(style="python")
    assert "def get_weather(city: str)" in py
