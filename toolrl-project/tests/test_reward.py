import json

import pytest

from toolrl.reward import (bfcl_gold, exact_gold, parse_tool_calls, score_completion, tool_call_exact_reward,
                           tool_call_reward, values_equal)


def tc(name, **args):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"


GOLD = exact_gold([{"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}])


def test_exact_match_scores_one():
    assert score_completion(tc("get_weather", city="Paris", days=3), GOLD).score == 1.0


def test_string_normalisation_and_int_float():
    assert score_completion(tc("get_weather", city=" paris ", days=3.0), GOLD).exact


def test_wrong_name_scores_zero():
    assert score_completion(tc("get_forecast", city="Paris", days=3), GOLD).score == 0.0


def test_partial_credit_wrong_arg():
    s = score_completion(tc("get_weather", city="Paris", days=5), GOLD)
    assert not s.exact and 0.3 < s.score < 1.0


def test_extra_arg_penalised_unless_default():
    g = exact_gold([{"name": "f", "arguments": {"a": 1}}], defaults={"f": {"unit": "c"}})
    assert score_completion(tc("f", a=1, unit="c"), g).exact
    assert not score_completion(tc("f", a=1, unit="f"), g).exact


def test_no_call_when_call_expected():
    s = score_completion("The weather in Paris is nice.", GOLD)
    assert s.score == 0.0 and s.format_ok


def test_abstention_rows():
    g = json.dumps({"calls": []})
    assert score_completion("None of these tools can do that.", g).score == 1.0
    assert score_completion(tc("get_weather", city="Paris"), g).score == 0.0


@pytest.mark.parametrize("bad", [
    "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}\n</tool_call>",  # broken JSON
    "<tool_call>\n{\"name\": \"f\", \"arguments\": {}}",                      # unclosed
    "<tool_call>\n{\"arguments\": {}}\n</tool_call>",                          # no name
    "<tool_call>\n[1, 2]\n</tool_call>",
])
def test_malformed_scores_zero(bad):
    s = score_completion(bad, GOLD)
    assert s.score == 0.0 and not s.format_ok


def test_arguments_as_json_string_accepted():
    text = '<tool_call>\n{"name": "get_weather", "arguments": "{\\"city\\": \\"Paris\\", \\"days\\": 3}"}\n</tool_call>'
    assert parse_tool_calls(text).calls[0]["arguments"]["days"] == 3
    assert score_completion(text, GOLD).exact


def test_think_block_ignored():
    text = "<think>maybe <tool_call>nope</think>\n" + tc("get_weather", city="Paris", days=3)
    assert score_completion(text, GOLD).exact


def test_parallel_order_insensitive_and_count():
    g = exact_gold([{"name": "f", "arguments": {"x": 1}}, {"name": "f", "arguments": {"x": 2}}])
    assert score_completion(tc("f", x=2) + tc("f", x=1), g).exact
    one = score_completion(tc("f", x=1), g)
    assert not one.exact and one.score == pytest.approx(0.5)
    extra = score_completion(tc("f", x=1) + tc("f", x=2) + tc("f", x=3), g)
    assert not extra.exact and extra.score == pytest.approx(2 / 3)


def test_bfcl_possible_answers_and_optional():
    g = bfcl_gold([{"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["units", ""]}}])
    assert score_completion(tc("calculate_triangle_area", base=10, height=5), g).exact
    assert score_completion(tc("calculate_triangle_area", base=10, height=5, unit="units"), g).exact
    assert not score_completion(tc("calculate_triangle_area", base=10, height=5, unit="cm"), g).exact


def test_values_equal_edge_cases():
    assert not values_equal(True, 1)
    assert values_equal("5", 5)
    assert values_equal([1, "A b"], [1.0, "ab"])
    assert not values_equal([1, 2], [2, 1])
    assert values_equal({"a": "X"}, {"a": "x"})


def test_halo_grader_signature_and_none_on_blank_answer():
    comps = [tc("get_weather", city="Paris", days=3), "no call", tc("get_weather", city="Paris", days=4)]
    answers = [GOLD, GOLD, GOLD]
    out = tool_call_reward(prompts=["p"] * 3, completions=comps, answer=answers, extra_col=[1, 2, 3])
    assert out[0] == 1.0 and out[1] == 0.0 and 0 < out[2] < 1
    assert tool_call_exact_reward(prompts=None, completions=comps, answer=answers) == [1.0, 0.0, 0.0]
    assert tool_call_reward(completions=["x"], answer=[""]) == [None]


def test_message_list_completions():
    comp = [[{"role": "assistant", "content": tc("get_weather", city="Paris", days=3)}]]
    assert tool_call_reward(completions=comp, answer=[GOLD]) == [1.0]


def test_scores_always_in_unit_interval():
    import random
    rng = random.Random(0)
    for _ in range(300):
        args = {k: rng.choice([1, 2, "Paris", None, [1], {"z": 1}]) for k in rng.sample(["city", "days", "q"], rng.randint(0, 3))}
        text = "".join(tc(rng.choice(["get_weather", "f"]), **args) for _ in range(rng.randint(0, 3)))
        s = score_completion(text, GOLD).score
        assert 0.0 <= s <= 1.0
