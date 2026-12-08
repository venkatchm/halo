#!/usr/bin/env python
"""One command that scores a model: BFCL (v3 single-turn AST + irrelevance categories) and our held-out set.

    python toolrl-project/eval/rerun_eval.py --model <HF repo id> [--seeds 0,1,2] [--limit N]

Runs inside the Halo training image with plain Hugging Face transformers (no vLLM, no pip install, no token):
the model and both datasets are public. It downloads BFCL's question and answer files from the BFCL dataset on the
Hub, downloads our held-out rows, generates greedily, and scores with `toolrl.reward.score_completion`, the same
checker the GRPO reward uses. Prints one `RESULT` json line at the end. Run it once for the base model and once for
the trained one:

    python toolrl-project/eval/rerun_eval.py --model Qwen/Qwen3-4B-Instruct-2507
    python toolrl-project/eval/rerun_eval.py --model venkatchm/qwen3-4b-toolcall-grpo-v2-ck100

Greedy decoding makes the seeds identical, so the model generates once and the same scores are reported for each seed.
Outputs go to --out (default /tmp/toolrl_eval), outside the repository tree.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bfcl_eval import DEFAULT_CATEGORIES, load_category, load_jsonl_rows, summarize  # noqa: E402
from toolrl.reward import score_completion  # noqa: E402

BFCL = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main"
HELDOUT = "https://huggingface.co/datasets/venkatchm/halo-toolrl-data/resolve/main/heldout/test.jsonl"
NON_LIVE = ["simple", "multiple", "parallel", "parallel_multiple"]
LIVE = ["live_simple", "live_multiple", "live_parallel", "live_parallel_multiple"]


def fetch(url: str, dest: Path, optional: bool = False) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    last: Exception | None = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "toolrl-rerun-eval/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                dest.write_bytes(r.read())
            return
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (401, 403, 404):
                break
        except Exception as e:  # transient network error: retry
            last = e
        time.sleep(2 ** attempt)
    if not optional:
        raise RuntimeError(f"could not download {url}: {last}")


def prepare(workdir: Path, categories: list[str]) -> Path:
    bfcl_dir = workdir / "bfcl"
    for c in categories:
        fetch(f"{BFCL}/BFCL_v3_{c}.json", bfcl_dir / f"BFCL_v3_{c}.json")
        fetch(f"{BFCL}/possible_answer/BFCL_v3_{c}.json", bfcl_dir / "possible_answer" / f"BFCL_v3_{c}.json",
              optional=c in ("irrelevance", "live_irrelevance"))
    fetch(HELDOUT, workdir / "heldout.jsonl")
    return bfcl_dir


def normalise(messages: list[dict]) -> list[dict]:
    """The chat template wants tool-call arguments as objects; some sources store them as JSON strings."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = dict(tc.get("function", tc))
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"] or "{}")
                calls.append({"type": "function", "function": fn})
            m["tool_calls"] = calls
        out.append(m)
    return out


def generate(model_id: str, rows: list[dict], batch_size: int, max_new_tokens: int) -> dict[str, str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype,
                                                 device_map="auto" if torch.cuda.is_available() else None)
    model.eval()
    prompts = [tok.apply_chat_template(normalise(r["messages"]), tools=r["tools"], tokenize=False,
                                       add_generation_prompt=True) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
    texts: dict[str, str] = {}
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                 top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        for i, seq in zip(idx, out):
            texts[rows[i]["id"]] = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=False)
        print(f"generated {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    return {k: v.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip() for k, v in texts.items()}


def score(rows: list[dict], texts: dict[str, str]) -> list[dict]:
    res = []
    for r in rows:
        s = score_completion(texts[r["id"]], r["answer"])
        res.append({"id": r["id"], "category": r["category"], "score": s.score, "exact": s.exact,
                    "format_ok": s.format_ok, "reason": s.reason, "completion": texts[r["id"]]})
    return res


def macro(summary: dict, cats: list[str]) -> float | None:
    vals = [summary["categories"][c]["exact_acc"] for c in cats if c in summary["categories"]]
    return round(100 * statistics.mean(vals), 2) if vals else None


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hub id of the model to score (public)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--limit", type=int, default=None, help="rows per category, for a smoke run")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--out", default="/tmp/toolrl_eval")
    a = ap.parse_args(argv)

    work = Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    bfcl_dir = prepare(work, DEFAULT_CATEGORIES)
    rows = []
    for c in DEFAULT_CATEGORIES:
        part = load_category(bfcl_dir, c)
        rows += part[: a.limit] if a.limit else part
    held = load_jsonl_rows(work / "heldout.jsonl", a.limit)
    for r in held:
        r["id"] = "heldout::" + r["id"]
        r["category"] = "heldout_" + r["category"]
    rows += held

    per_seed = []
    t0 = time.time()
    texts = generate(a.model, rows, a.batch_size, a.max_new_tokens)  # greedy: one pass serves every seed
    results = score(rows, texts)
    for seed in [int(s) for s in a.seeds.split(",")]:
        bf = summarize([r for r in results if not r["category"].startswith("heldout_")])
        ho = [r for r in results if r["category"].startswith("heldout_")]
        per_seed.append({"seed": seed, "bfcl": bf, "bfcl_non_live_ast": macro(bf, NON_LIVE),
                         "bfcl_live_ast": macro(bf, LIVE), "irrelevance": macro(bf, ["irrelevance"]),
                         "live_irrelevance": macro(bf, ["live_irrelevance"]),
                         "heldout_exact": round(100 * statistics.mean(r["exact"] for r in ho), 2),
                         "heldout_partial": round(100 * statistics.mean(r["score"] for r in ho), 2)})
        (work / f"results_{a.model.replace('/', '_')}_seed{seed}.json").write_text(json.dumps(results, indent=1))
    keys = ["bfcl_non_live_ast", "bfcl_live_ast", "irrelevance", "live_irrelevance", "heldout_exact", "heldout_partial"]
    summary = {"model": a.model, "n_rows": len(rows), "seeds": a.seeds, "minutes": round((time.time() - t0) / 60, 1),
               **{k: round(statistics.mean(p[k] for p in per_seed), 2) for k in keys}}
    summary["bfcl_macro_ast"] = round(statistics.mean([summary["bfcl_non_live_ast"], summary["bfcl_live_ast"]]), 2)
    print("RESULT " + json.dumps(summary))
    return summary


if __name__ == "__main__":
    main()
