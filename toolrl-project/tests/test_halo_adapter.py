"""Integration test against the REAL Halo reward code (halo/rewards/*), without torch.

Halo's package __init__ imports torch, so we register a bare `halo` package object pointing at the checkout and
import only halo.rewards.* (needs `transformers`, `openai`, `httpx` installed; skipped otherwise).
"""

import json
import os
import sys
import types
from pathlib import Path

import pytest

HALO = Path(os.environ.get("HALO_REPO", "/workspace/halo-warmup/halo-competition"))
pytestmark = pytest.mark.skipif(not (HALO / "halo" / "rewards").is_dir(), reason="Halo checkout not found")


@pytest.fixture(scope="module")
def halo_mods():
    if "halo" not in sys.modules:
        pkg = types.ModuleType("halo")
        pkg.__path__ = [str(HALO / "halo")]
        sys.modules["halo"] = pkg
    try:
        from halo.rewards import terms
        from halo.rewards.graders import verifiable
        from halo.rewards.trl_reward_functions import build_trl_reward_functions
    except ModuleNotFoundError as e:
        pytest.skip(f"Halo reward modules need {e.name}")
    from toolrl import halo_adapter
    halo_adapter.register()
    return terms, verifiable, build_trl_reward_functions, halo_adapter


def tc(name, **args):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"


def test_term_parses_from_yaml_shape(halo_mods):
    terms, verifiable, _, adapter = halo_mods
    parsed = terms.parse_reward_terms(
        [{"source": "tool_call"}, {"source": "tool_call", "name": "tool_call_exact", "mode": "exact", "weight": 0.5}],
        verifiable.RLVR_REWARD_SOURCES)
    assert [t.name for t in parsed] == ["tool_call", "tool_call_exact"]
    assert parsed[0].reads_answer and parsed[1].weight == 0.5


def test_bad_options_rejected(halo_mods):
    terms, verifiable, _, _ = halo_mods
    with pytest.raises(ValueError):
        terms.parse_reward_terms([{"source": "tool_call", "mode": "fuzzy"}], verifiable.RLVR_REWARD_SOURCES)
    with pytest.raises(ValueError):
        terms.parse_reward_terms([{"source": "tool_call", "typo": 1}], verifiable.RLVR_REWARD_SOURCES)


def test_builtin_sources_still_work(halo_mods):
    terms, verifiable, _, _ = halo_mods
    parsed = terms.parse_reward_terms([{"source": "accuracy"}, {"source": "tool_call"}], verifiable.RLVR_REWARD_SOURCES)
    assert {t.source for t in parsed} == {"accuracy", "tool_call"}


def test_trl_reward_functions_end_to_end(halo_mods):
    terms, verifiable, build, _ = halo_mods
    parsed = terms.parse_reward_terms(
        [{"source": "tool_call", "weight": 1.0},
         {"source": "tool_call", "name": "tool_call_exact", "mode": "exact", "weight": 0.0}],
        verifiable.RLVR_REWARD_SOURCES)
    # The exact call the online script makes (scripts/training/grpo/online.py)
    funcs, weights = build(parsed, verifiable.RLVR_GRADERS, prompt_column="conversation", reference_column="answer")
    assert [f.__name__ for f in funcs] == ["tool_call", "tool_call_exact"] and weights == [1.0, 0.0]
    gold = json.dumps({"calls": [{"name": "f", "arguments": {"x": [1]}}]})
    comps = [tc("f", x=1), tc("f", x=2), "plain text"]
    kwargs = {"answer": [gold] * 3, "conversation": [[{"role": "user", "content": "q"}]] * 3}
    partial = funcs[0](prompts=["p"] * 3, completions=comps, **kwargs)
    exact = funcs[1](prompts=["p"] * 3, completions=comps, **kwargs)
    assert partial[0] == 1.0 and 0 < partial[1] < 1 and partial[2] == 0.0
    assert exact == [1.0, 0.0, 0.0]


def test_online_config_module_sees_registration(halo_mods):
    # grpo_online imports RLVR_REWARD_SOURCES by name; registration mutates that same dict object.
    _, verifiable, _, _ = halo_mods
    src = (HALO / "halo" / "configs" / "grpo_online.py").read_text()
    assert "from halo.rewards.graders.verifiable import RLVR_REWARD_SOURCES" in src
    online = (HALO / "scripts" / "training" / "grpo" / "online.py").read_text()
    assert "from halo.rewards.graders.verifiable import RLVR_GRADERS" in online
    assert "tool_call" in verifiable.RLVR_REWARD_SOURCES
