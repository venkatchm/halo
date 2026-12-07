"""Verifiable tool-call reward (pure Python, CPU, no Halo import).

The policy (Qwen3-4B-Instruct-2507, Hermes-style template) answers a tool-use prompt with zero or more

    <tool_call>
    {"name": "fn", "arguments": {...}}
    </tool_call>

blocks. The row's ``answer`` column (a JSON string written by ``toolrl.build``) holds the gold calls:

    {"calls": [{"name": "fn", "arguments": {"a": [1], "b": ["x", ""]}}], "defaults": {"fn": {"c": 3}}}

Each gold argument maps to a LIST of acceptable values, the BFCL ``possible_answer`` convention, so the same
checker scores training rows and BFCL eval rows. ``""`` in the list means "may be omitted". ``calls == []``
means the right behaviour is to NOT call a tool (irrelevance / abstention rows).

Interface: ``tool_call_reward(prompts=..., completions=..., answer=..., **kwargs) -> list[float]`` is exactly the
grader signature Halo's ``TermRewardFunction`` calls on the online-GRPO arm
(``halo/rewards/trl_reward_functions.py``): one score in [0, 1] per completion. ``toolrl.halo_adapter`` wires it in.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import permutations
from typing import Any

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
OPTIONAL = ""  # BFCL marker inside an acceptable-values list: the argument may be left out

# Partial-credit shaping (score in [0, 1]); exact match always earns 1.0.
NAME_CREDIT = 0.3
ARGS_CREDIT = 0.6  # times the fraction of gold arguments that are right; total partial max 0.9 < 1.0


@dataclass
class ParsedCompletion:
    calls: list[dict[str, Any]] = field(default_factory=list)
    format_ok: bool = True
    error: str | None = None


def completion_text(completion: Any) -> str:
    """TRL hands strings (prompt pre-rendered by Halo) or message lists; take the last message's content."""
    if isinstance(completion, list):
        return (completion[-1].get("content") or "") if completion else ""
    return completion or ""


def parse_tool_calls(text: str) -> ParsedCompletion:
    text = THINK_RE.sub("", text)
    out = ParsedCompletion()
    # A dangling open/close tag is a malformed call, not "no call".
    if text.count("<tool_call>") != text.count("</tool_call>"):
        return ParsedCompletion([], False, "unbalanced <tool_call> tags")
    for raw in TOOL_CALL_RE.findall(text):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as e:
            return ParsedCompletion([], False, f"invalid JSON in tool call: {e.msg}")
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            return ParsedCompletion([], False, "tool call without a string 'name'")
        args = obj.get("arguments", obj.get("parameters", {}))
        if isinstance(args, str):  # OpenAI wire form: arguments as JSON text
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                return ParsedCompletion([], False, "arguments string is not JSON")
        if not isinstance(args, dict):
            return ParsedCompletion([], False, "arguments is not an object")
        out.calls.append({"name": obj["name"], "arguments": args})
    return out


# ---------------------------------------------------------------- value comparison (BFCL AST-checker style)

_STR_STRIP = re.compile(r"[ ,./\-_*^]")


def _norm_str(s: str) -> str:
    # Mirrors BFCL's ast_checker string standardisation: case, spaces and light punctuation don't matter.
    return _STR_STRIP.sub("", s).lower().replace("'", '"')


def values_equal(pred: Any, gold: Any) -> bool:
    if isinstance(gold, bool) or isinstance(pred, bool):
        return isinstance(gold, bool) and isinstance(pred, bool) and pred == gold
    if isinstance(gold, (int, float)) and isinstance(pred, (int, float)):
        return float(pred) == float(gold)
    if isinstance(gold, (int, float)) and isinstance(pred, str):  # "5" vs 5: lenient, models often quote numbers
        try:
            return float(pred) == float(gold)
        except ValueError:
            return False
    if isinstance(gold, str) and isinstance(pred, str):
        return _norm_str(pred) == _norm_str(gold)
    if isinstance(gold, list) and isinstance(pred, (list, tuple)):
        return len(pred) == len(gold) and all(values_equal(p, g) for p, g in zip(pred, gold))
    if isinstance(gold, dict) and isinstance(pred, dict):
        if set(pred) - set(gold):
            return False
        return all(k in pred and values_equal(pred[k], v) or (k not in pred and v in ("", None)) for k, v in gold.items())
    return pred == gold


def _acceptable(pred: Any, options: list[Any]) -> bool:
    return any(o != OPTIONAL and values_equal(pred, o) for o in options)


@dataclass
class CallScore:
    exact: bool
    partial: float


def score_call(pred: dict, gold: dict, defaults: dict[str, Any] | None = None) -> CallScore:
    if pred["name"] != gold["name"]:
        return CallScore(False, 0.0)
    gargs: dict[str, list] = gold["arguments"]
    pargs: dict[str, Any] = pred["arguments"]
    defaults = defaults or {}
    checks: list[bool] = []
    for key, options in gargs.items():
        if not isinstance(options, list):
            options = [options]
        if key in pargs:
            checks.append(_acceptable(pargs[key], options))
        else:
            # "" in the options = may be omitted; an empty options list (a few BFCL live rows) is read the same way.
            checks.append(OPTIONAL in options or not options)
    extra_bad = 0
    for key in set(pargs) - set(gargs):
        # An extra argument passes only when it restates the schema default.
        if key in defaults and values_equal(pargs[key], defaults[key]):
            continue
        extra_bad += 1
    n = len(checks) + extra_bad
    frac = (sum(checks) / n) if n else 1.0
    exact = all(checks) and extra_bad == 0
    return CallScore(exact, 1.0 if exact else NAME_CREDIT + ARGS_CREDIT * frac)


def _best_assignment(preds: list[dict], golds: list[dict], defaults: dict) -> tuple[float, bool]:
    """Order-insensitive matching (parallel calls). Small n, so brute force over permutations, greedy past 6."""
    if not preds or not golds:
        return 0.0, False
    table = [[score_call(p, g, defaults.get(g["name"])) for g in golds] for p in preds]
    k = min(len(preds), len(golds))
    best_total, best_exact = -1.0, False
    if max(len(preds), len(golds)) <= 6:
        if len(preds) >= len(golds):
            candidates = ((perm, range(len(golds))) for perm in permutations(range(len(preds)), k))
        else:
            candidates = ((range(len(preds)), perm) for perm in permutations(range(len(golds)), k))
        for pi, gi in candidates:
            cells = [table[p][g] for p, g in zip(pi, gi)]
            total = sum(c.partial for c in cells)
            if total > best_total:
                best_total, best_exact = total, all(c.exact for c in cells)
    else:  # greedy fallback
        used_p, used_g, cells = set(), set(), []
        flat = sorted(((table[p][g].partial, p, g) for p in range(len(preds)) for g in range(len(golds))), reverse=True)
        for _, p, g in flat:
            if p not in used_p and g not in used_g:
                used_p.add(p); used_g.add(g); cells.append(table[p][g])
        best_total, best_exact = sum(c.partial for c in cells), all(c.exact for c in cells)
    exact = best_exact and len(preds) == len(golds)
    return best_total / max(len(preds), len(golds)), exact


@dataclass
class RowScore:
    score: float  # partial-credit, in [0, 1]
    exact: bool
    format_ok: bool
    reason: str = ""


def score_completion(text: str, gold: dict | str) -> RowScore:
    if isinstance(gold, str):
        gold = json.loads(gold)
    gold_calls: list[dict] = gold.get("calls", [])
    defaults: dict = gold.get("defaults", {}) or {}
    parsed = parse_tool_calls(text)
    if not parsed.format_ok:
        return RowScore(0.0, False, False, parsed.error or "format")
    if not gold_calls:  # abstention row: right answer is no call
        ok = not parsed.calls
        return RowScore(1.0 if ok else 0.0, ok, True, "abstain" if ok else "called on irrelevant prompt")
    if not parsed.calls:
        return RowScore(0.0, False, True, "no tool call")
    partial, exact = _best_assignment(parsed.calls, gold_calls, defaults)
    return RowScore(1.0 if exact else partial, exact, True, "exact" if exact else "partial")


# ---------------------------------------------------------------- Halo / TRL grader signatures

def tool_call_reward(prompts: Sequence[Any] | None = None, completions: Sequence[Any] = (), answer: Sequence[Any] = (),
                     **kwargs: Any) -> list[float | None]:
    """Partial-credit reward. A row whose answer is blank/unparseable returns None (Halo: leaves the baseline)."""
    out: list[float | None] = []
    for completion, gold in zip(completions, answer, strict=True):
        if not gold:
            out.append(None)
            continue
        try:
            out.append(score_completion(completion_text(completion), gold).score)
        except (json.JSONDecodeError, KeyError, TypeError):
            out.append(None)
    return out


def tool_call_exact_reward(prompts: Sequence[Any] | None = None, completions: Sequence[Any] = (),
                           answer: Sequence[Any] = (), **kwargs: Any) -> list[float | None]:
    """Binary BFCL-style exact match (1/0); useful as a second logged term or as the only term."""
    out: list[float | None] = []
    for completion, gold in zip(completions, answer, strict=True):
        if not gold:
            out.append(None)
            continue
        try:
            out.append(1.0 if score_completion(completion_text(completion), gold).exact else 0.0)
        except (json.JSONDecodeError, KeyError, TypeError):
            out.append(None)
    return out


def _decision_error(kind: str):
    """Penalty indicator in [0, 1] (use with a NEGATIVE term weight).
    false_call: gold is no-call but the completion called a tool. false_abstain: gold has calls but none were made.
    Format errors are not counted here (they already score 0 on the main term)."""
    def fn(prompts: Sequence[Any] | None = None, completions: Sequence[Any] = (), answer: Sequence[Any] = (),
           **kwargs: Any) -> list[float | None]:
        out: list[float | None] = []
        for completion, gold in zip(completions, answer, strict=True):
            if not gold:
                out.append(None)
                continue
            try:
                g = json.loads(gold) if isinstance(gold, str) else gold
                parsed = parse_tool_calls(completion_text(completion))
            except (json.JSONDecodeError, KeyError, TypeError):
                out.append(None)
                continue
            if not parsed.format_ok:
                out.append(0.0)
                continue
            gold_calls = bool(g.get("calls"))
            if kind == "false_call":
                out.append(1.0 if (not gold_calls and parsed.calls) else 0.0)
            else:
                out.append(1.0 if (gold_calls and not parsed.calls) else 0.0)
        return out
    fn.__name__ = f"tool_call_{kind}_reward"
    return fn


tool_call_false_call_reward = _decision_error("false_call")
tool_call_false_abstain_reward = _decision_error("false_abstain")


def exact_gold(calls: list[dict], defaults: dict | None = None) -> str:
    """Training-row gold: every observed argument value becomes a one-element acceptable list."""
    return json.dumps({
        "calls": [{"name": c["name"], "arguments": {k: [v] for k, v in c["arguments"].items()}} for c in calls],
        "defaults": defaults or {},
    }, ensure_ascii=False)


def bfcl_gold(ground_truth: list[dict]) -> str:
    """BFCL possible_answer rows ([{fn: {arg: [options]}}]) in the reward's gold format."""
    return json.dumps({"calls": [{"name": n, "arguments": a} for item in ground_truth for n, a in item.items()]},
                      ensure_ascii=False)
