"""Adapter: expose toolrl.reward as a Halo online-GRPO reward source named ``tool_call``.

Why an adapter: Halo 1.3.0's online arm (scripts/training/grpo/online.py) builds its TRL reward functions from
``RLVR_GRADERS`` and only admits the sources in ``RLVR_REWARD_SOURCES`` (accuracy, format, judge, reward_model,
whitecircle; halo/rewards/graders/verifiable.py). There is no YAML hook for a custom Python reward. Both are
module-level dicts imported by reference into halo/configs/grpo_online.py and the online script, so registering
a new term type in place (before the config is parsed) makes ``- source: tool_call`` a valid term without editing
Halo's code. ``scripts/online_toolcall.py`` calls :func:`register` and then runs the stock online ``main``.

Must import inside the Halo image (needs ``halo``); the reward itself (toolrl.reward) is pure Python.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from halo.rewards.graders import verifiable as _verifiable
from halo.rewards.terms import RewardTerm

from toolrl.reward import (tool_call_exact_reward, tool_call_false_abstain_reward, tool_call_false_call_reward,
                           tool_call_reward)

_MODES = ("partial", "exact", "false_call", "false_abstain")


@dataclass(frozen=True, kw_only=True)
class ToolCallTerm(RewardTerm):
    """Score of the completion's <tool_call> blocks against the row's gold calls (``answer`` column).

    mode: partial -> name/argument partial credit, 1.0 only on an exact match; exact -> 1/0 (BFCL AST style);
    false_call / false_abstain -> 1 when the call-vs-abstain decision is wrong (give these a NEGATIVE weight).
    """

    source: ClassVar[str] = "tool_call"

    name: str = "tool_call"
    mode: str = "partial"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.mode not in _MODES:
            raise ValueError(f"{self.owner}: mode must be one of {_MODES}, got {self.mode!r}")

    @property
    def reads_answer(self) -> bool:
        return True


def _grader(term: ToolCallTerm):
    return {"partial": tool_call_reward, "exact": tool_call_exact_reward, "false_call": tool_call_false_call_reward,
            "false_abstain": tool_call_false_abstain_reward}[term.mode]


def register() -> None:
    """Idempotent: add ``tool_call`` to the online arm's admitted sources and graders."""
    _verifiable.RLVR_REWARD_SOURCES[ToolCallTerm.source] = ToolCallTerm
    _verifiable.RLVR_GRADERS[ToolCallTerm] = _grader
