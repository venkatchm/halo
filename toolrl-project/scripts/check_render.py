#!/usr/bin/env python
"""CPU check: render processed rows with the real Qwen3-4B-Instruct-2507 chat template (tokenizer files only)
and report token-length percentiles, so max_length / max_prompt_length in the configs are grounded.

Note: Halo renders through its own path (halo/data/chat_render.py), which also parses JSON-text tool-call
arguments into mappings before rendering when the template needs it. This script mimics that by parsing them.
"""

import argparse
import json
import statistics
from pathlib import Path

from transformers import AutoTokenizer


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else 0


def parse_args_in_msgs(msgs):
    out = []
    for m in msgs:
        m = {k: v for k, v in m.items() if v is not None}  # Halo/Arrow fill absent keys with null
        if m.get("tool_calls"):
            m["tool_calls"] = [{"type": "function", "function": {"name": t["function"]["name"],
                                "arguments": json.loads(t["function"]["arguments"])}} for t in m["tool_calls"]]
        out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/sample")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    report = {}
    for split in ("sft_train", "grpo_train"):
        rows = [json.loads(l) for l in open(Path(a.data_dir) / f"{split}.jsonl")][: a.n]
        lens, example = [], None
        for r in rows:
            msgs = parse_args_in_msgs(r["prompt"])
            text = tok.apply_chat_template(msgs, tools=json.loads(r["tools"]), tokenize=False,
                                           add_generation_prompt=split.startswith("grpo"))
            example = example or text
            lens.append(len(tok(text)["input_ids"]))
        report[split] = {"n": len(lens), "mean": round(statistics.mean(lens)), "p50": pct(lens, 50),
                         "p95": pct(lens, 95), "p99": pct(lens, 99), "max": max(lens)}
        print(f"--- {split} example render (first 1200 chars) ---\n{example[:1200]}\n")
    sft = [json.loads(l) for l in open(Path(a.data_dir) / "sft_train.jsonl")][: a.n]
    call_row = next(r for r in sft if any(m.get("tool_calls") for m in r["prompt"]))
    txt = tok.apply_chat_template(parse_args_in_msgs(call_row["prompt"]), tools=json.loads(call_row["tools"]), tokenize=False)
    assert "<tool_call>" in txt and '"arguments": {' in txt, "template did not render tool calls as expected"
    print(json.dumps(report, indent=1))
    (Path(a.data_dir) / "render_lengths.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
