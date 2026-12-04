import json

from toolrl.decontam import BFCLIndex, decontaminate


def _bfcl(tmp_path):
    row = {"id": "simple_0", "question": [[{"role": "user", "content":
           "Find the area of a triangle with a base of 10 units and height of 5 units please right now ok"}]],
           "function": [{"name": "calculate_triangle_area", "parameters": {"type": "dict", "properties":
                         {"base": {}, "height": {}, "unit": {}}}}]}
    (tmp_path / "BFCL_v3_simple.json").write_text(json.dumps(row) + "\n")
    return BFCLIndex.load(tmp_path)


def tool(name, *params):
    return {"type": "function", "function": {"name": name, "parameters": {"properties": {p: {} for p in params}}}}


def test_flags(tmp_path):
    idx = _bfcl(tmp_path)
    q = "Find the area of a triangle with a base of 10 units and height of 5 units please right now ok"
    assert "exact" in idx.flags(q, [])
    assert "ngram" in idx.flags("Hey! " + q[:80] + " thanks a lot", [])
    assert "sig" in idx.flags("unrelated", [tool("Calculate-Triangle Area", "unit", "base", "height")])
    assert idx.flags("unrelated", [tool("calculate_triangle_area", "b")]) == {"name"}
    assert idx.flags("what is the weather in paris", [tool("get_weather", "city")]) == set()


def test_decontaminate_drops_and_reports(tmp_path):
    idx = _bfcl(tmp_path)
    recs = [{"source": "s", "query": "what is the weather", "tools": [tool("get_weather", "city")]},
            {"source": "s", "query": "x", "tools": [tool("calculate_triangle_area", "base", "height", "unit")]}]
    kept, rep = decontaminate(recs, idx)
    assert len(kept) == 1 and rep["by_source"]["s"]["dropped"] == 1
