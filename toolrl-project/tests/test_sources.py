import json

from toolrl.sources import norm_glaive, norm_toolace, norm_xlam, normalize_schema, parse_pythonic_calls


def test_pythonic_calls_with_spaces_in_name_and_nested_values():
    s = '[Market Trends API(trend_type="MARKET_INDEXES", country="us"), sum(xs=[1, 2], opts={"a": True})]'
    calls = parse_pythonic_calls(s)
    assert calls == [{"name": "Market Trends API", "arguments": {"trend_type": "MARKET_INDEXES", "country": "us"}},
                     {"name": "sum", "arguments": {"xs": [1, 2], "opts": {"a": True}}}]


def test_pythonic_handles_json_literals_and_parens_in_strings():
    calls = parse_pythonic_calls('[f(a=true, b=null, c="x (y)")]')
    assert calls == [{"name": "f", "arguments": {"a": True, "b": None, "c": "x (y)"}}]
    assert parse_pythonic_calls("not a call") is None


def test_schema_dict_to_object_and_xlam_style():
    s = normalize_schema({"type": "dict", "properties": {"n": {"type": "integer"}}, "required": ["n", "ghost"]})
    assert s == {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    x = normalize_schema({"q": {"type": "str", "description": "d"}, "k": {"type": "int, optional", "default": 5}})
    assert x["properties"]["q"]["type"] == "string" and x["properties"]["k"]["type"] == "integer"
    assert x["required"] == ["q"] and x["properties"]["k"]["default"] == 5


def test_toolace_row():
    row = {"system": 'Here is a list of functions in JSON format that you can invoke:\n[{"name": "get_x", "description": "d", '
                     '"parameters": {"type": "dict", "properties": {"id": {"type": "integer"}}, "required": ["id"]}}]. Done.',
           "conversations": [{"from": "user", "value": "get x 5"}, {"from": "assistant", "value": "[get_x(id=5)]"},
                             {"from": "tool", "value": "[{\"ok\": 1}]"}, {"from": "assistant", "value": "It is 1."}]}
    r = norm_toolace(row, 0)
    assert r["gold"] == [{"name": "get_x", "arguments": {"id": 5}}]
    assert r["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"id": 5}'
    assert r["messages"][2] == {"role": "tool", "content": "[{\"ok\": 1}]", "name": "get_x"}


def test_xlam_row_and_irrelevance():
    tools = json.dumps([{"name": "f", "description": "", "parameters": {"a": {"type": "str"}}}])
    r = norm_xlam({"query": "q", "tools": tools, "answers": json.dumps([{"name": "f", "arguments": {"a": "b"}}])}, 0)
    assert r["gold"] == [{"name": "f", "arguments": {"a": "b"}}]
    r2 = norm_xlam({"query": "q", "tools": tools, "answers": "[]"}, 0)
    assert r2["gold"] == [] and r2["messages"][-1]["role"] == "assistant" and "tool_calls" not in r2["messages"][-1]


def test_glaive_row():
    row = {"system": 'SYSTEM: You have functions -\n{"name": "conv", "description": "c", "parameters": {"type": "object", '
                     '"properties": {"a": {"type": "number"}}, "required": ["a"]}}\n',
           "chat": "USER: convert 5\n\n\nASSISTANT: <functioncall> {\"name\": \"conv\", \"arguments\": '{\"a\": 5}'} "
                   "<|endoftext|>\n\n\nFUNCTION RESPONSE: {\"r\": 9}\n\n\nASSISTANT: It is 9. <|endoftext|>\n"}
    r = norm_glaive(row, 0)
    assert [m["role"] for m in r["messages"]] == ["user", "assistant", "tool", "assistant"]
    assert json.loads(r["messages"][1]["tool_calls"][0]["function"]["arguments"]) == {"a": 5}
