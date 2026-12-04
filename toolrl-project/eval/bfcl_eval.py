#!/usr/bin/env python
"""Quick BFCL eval (AST-style, single-turn categories) against any OpenAI-compatible endpoint.

This is the fast inner-loop metric. The HEADLINE number for the writeup should come from the official
`bfcl-eval` package (pip install bfcl-eval; `bfcl generate ... --backend vllm --local-model-path ...` then
`bfcl evaluate`), whose categories/ids are the leaderboard's. This script uses the HF mirror of BFCL v3
(gorilla-llm/Berkeley-Function-Calling-Leaderboard: question files + possible_answer/) and toolrl.reward's
checker, so train-time reward and eval share one definition of "correct".

Modes
  --endpoint URL --model NAME     query a served model (vLLM `vllm serve <ckpt>`; base and tuned side by side)
  --selftest                      feed each gold answer back as the completion; every row must score 1.0
  --predictions FILE.jsonl        score saved {"id", "completion"} rows (e.g. from the demo or bfcl-eval output)

Irrelevance categories score 1 when the model makes no call. Prompts go out with `tools=` so the server's chat
template renders them; the raw text is parsed for <tool_call> blocks (serve WITHOUT --enable-auto-tool-choice,
or with it: structured tool_calls in the response are converted back to text before scoring).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toolrl.reward import bfcl_gold, score_completion  # noqa: E402
from toolrl.sources import to_tool  # noqa: E402

DEFAULT_CATEGORIES = ["simple", "multiple", "parallel", "parallel_multiple", "irrelevance",
                      "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple", "live_irrelevance"]
NO_CALL_CATEGORIES = {"irrelevance", "live_irrelevance"}


def load_category(bfcl_dir: Path, cat: str) -> list[dict]:
    qf = bfcl_dir / f"BFCL_v3_{cat}.json"
    af = bfcl_dir / "possible_answer" / f"BFCL_v3_{cat}.json"
    qs = [json.loads(l) for l in qf.read_text().splitlines() if l.strip()]
    answers = {}
    if af.exists():
        for l in af.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                answers[r["id"]] = r["ground_truth"]
    rows = []
    for q in qs:
        if cat in NO_CALL_CATEGORIES:
            gold = json.dumps({"calls": []})
        elif q["id"] in answers:
            gold = bfcl_gold(answers[q["id"]])
        else:
            continue
        messages = [m for turn in q["question"] for m in turn]
        rows.append({"id": q["id"], "category": cat, "messages": messages,
                     "tools": [to_tool(f) for f in q["function"]], "answer": gold})
    return rows


def load_jsonl_rows(path: Path, limit_per_source: int | None = None) -> list[dict]:
    """Rows in the GRPO / heldout format ({"id","source","prompt","tools":"<json>","answer"}); category = source."""
    rows, seen = [], {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        src = r.get("source", "jsonl")
        if limit_per_source and seen.get(src, 0) >= limit_per_source:
            continue
        seen[src] = seen.get(src, 0) + 1
        tools = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
        rows.append({"id": r["id"], "category": src, "messages": r["prompt"], "tools": tools, "answer": r["answer"]})
    return rows


def gold_completion(answer: str) -> str:
    """First acceptable value of every non-optional argument, rendered as Qwen/Hermes tool calls."""
    g = json.loads(answer)
    parts = []
    for c in g["calls"]:
        args = {}
        for k, opts in c["arguments"].items():
            opts = opts if isinstance(opts, list) else [opts]
            non_empty = [o for o in opts if o != ""]
            if non_empty:
                args[k] = non_empty[0]
        parts.append("<tool_call>\n" + json.dumps({"name": c["name"], "arguments": args}) + "\n</tool_call>")
    return "\n".join(parts) if parts else "None of the provided functions apply."


def query_endpoint(endpoint: str, model: str, row: dict, temperature: float, seed: int, api_key: str | None) -> str:
    body = {"model": model, "messages": row["messages"], "tools": row["tools"], "temperature": temperature,
            "max_tokens": 1024, "seed": seed}
    req = urllib.request.Request(endpoint.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {api_key}"} if api_key else {})})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            msg = json.loads(r.read())["choices"][0]["message"]
    except urllib.error.HTTPError as e:  # surface the server's reason (e.g. vLLM tool-choice flags)
        raise SystemExit(f"HTTP {e.code} from {endpoint}: {e.read().decode(errors='replace')[:2000]}") from e
    text = msg.get("content") or ""
    for tc in msg.get("tool_calls") or []:  # server parsed the calls: turn them back into text
        fn = tc["function"]
        args = fn.get("arguments") or "{}"
        args = json.loads(args) if isinstance(args, str) else args
        text += "\n<tool_call>\n" + json.dumps({"name": fn["name"], "arguments": args}) + "\n</tool_call>"
    return text


def summarize(results: list[dict]) -> dict:
    by_cat: dict[str, list[dict]] = {}
    for r in results:
        by_cat.setdefault(r["category"], []).append(r)
    cats = {c: {"n": len(v), "exact_acc": round(sum(x["exact"] for x in v) / len(v), 4),
                "partial": round(sum(x["score"] for x in v) / len(v), 4),
                "format_ok": round(sum(x["format_ok"] for x in v) / len(v), 4)} for c, v in sorted(by_cat.items())}
    return {"categories": cats,
            "macro_exact_acc": round(statistics.mean(c["exact_acc"] for c in cats.values()), 4) if cats else None}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bfcl-dir", default="data/raw/bfcl")
    ap.add_argument("--categories", default=",".join(DEFAULT_CATEGORIES))
    ap.add_argument("--endpoint")
    ap.add_argument("--model")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--predictions")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--jsonl", default=None, help="score a GRPO-format jsonl (e.g. heldout_fresh) instead of BFCL")
    ap.add_argument("--limit", type=int, default=None, help="per category (smoke)")
    ap.add_argument("--seeds", default="0", help="comma list; judges rerun with 3 seeds")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    import os
    rows = []
    if a.jsonl:
        rows = load_jsonl_rows(Path(a.jsonl), a.limit)
    else:
        for cat in a.categories.split(","):
            cat_rows = load_category(Path(a.bfcl_dir), cat)
            rows.extend(cat_rows[: a.limit] if a.limit else cat_rows)

    preds = {}
    if a.predictions:
        for l in Path(a.predictions).read_text().splitlines():
            if l.strip():
                p = json.loads(l)
                preds[p["id"]] = p["completion"]

    per_seed = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        random.seed(seed)
        results = []
        for row in rows:
            if a.selftest:
                text = gold_completion(row["answer"])
            elif a.predictions:
                text = preds.get(row["id"], "")
            elif a.endpoint:
                text = query_endpoint(a.endpoint, a.model, row, a.temperature, seed, os.environ.get(a.api_key_env))
            else:
                ap.error("pick --selftest, --predictions or --endpoint")
            s = score_completion(text, row["answer"])
            results.append({"id": row["id"], "category": row["category"], "score": s.score, "exact": s.exact,
                            "format_ok": s.format_ok, "reason": s.reason,
                            **({"completion": text} if not a.selftest else {})})
        per_seed.append({"seed": seed, **summarize(results), "results": results})

    report = {"model": a.model or ("gold-selftest" if a.selftest else a.predictions),
              "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "n_rows": len(rows),
              "macro_exact_acc_mean": round(statistics.mean(p["macro_exact_acc"] for p in per_seed), 4),
              "macro_exact_acc_std": round(statistics.pstdev(p["macro_exact_acc"] for p in per_seed), 4),
              "per_seed": [{k: v for k, v in p.items() if k != "results"} for p in per_seed]}
    if a.out:
        Path(a.out).write_text(json.dumps({**report, "results_seed0": per_seed[0]["results"]}, indent=1))
    print(json.dumps(report["per_seed"][0]["categories"], indent=1))
    print("macro exact acc:", report["macro_exact_acc_mean"], "+/-", report["macro_exact_acc_std"])
    return report


if __name__ == "__main__":
    main()
