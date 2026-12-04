#!/usr/bin/env python
"""Score every GRPO prompt with N samples from the current policy (temperature 1.0, as in GRPO) and record the
per-prompt reward spread, so the GRPO pool can keep prompts that still give a learning signal.
Output jsonl: {"id", "source", "scores": [partial...], "exact": [bool...], "mean", "std", "exact_rate"}."""
import argparse, json, statistics, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toolrl.reward import score_completion  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--endpoint", default="http://localhost:1053/v1")
ap.add_argument("--model", default="policy")
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--max-tokens", type=int, default=512)
ap.add_argument("--out", required=True)
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.data) if l.strip()]


def to_text(msg):
    text = msg.get("content") or ""
    for tc in msg.get("tool_calls") or []:
        fn = tc["function"]; args = fn.get("arguments") or "{}"
        args = json.loads(args) if isinstance(args, str) else args
        text += "\n<tool_call>\n" + json.dumps({"name": fn["name"], "arguments": args}) + "\n</tool_call>"
    return text


def run(r):
    body = {"model": a.model, "messages": r["prompt"], "tools": json.loads(r["tools"]), "temperature": 1.0,
            "max_tokens": a.max_tokens, "n": a.n}
    req = urllib.request.Request(a.endpoint + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        out = json.loads(urllib.request.urlopen(req, timeout=600).read())
    except Exception as e:  # e.g. prompt longer than max-model-len: treat as unusable
        return {"id": r["id"], "source": r["source"], "error": str(e)[:200]}
    sc = [score_completion(to_text(c["message"]), r["answer"]) for c in out["choices"]]
    s = [x.score for x in sc]
    return {"id": r["id"], "source": r["source"], "scores": s, "exact": [x.exact for x in sc], "mean": statistics.mean(s),
            "std": statistics.pstdev(s), "exact_rate": sum(x.exact for x in sc) / len(sc)}


with ThreadPoolExecutor(48) as ex:
    res = list(ex.map(run, rows))
with open(a.out, "w") as f:
    for x in res: f.write(json.dumps(x) + "\n")
ok = [x for x in res if "scores" in x]
print(json.dumps({"rows": len(res), "errors": len(res) - len(ok), "with_variance": sum(x["std"] > 0 for x in ok),
                  "all_exact": sum(x["exact_rate"] == 1 for x in ok), "mean_reward": round(statistics.mean(x["mean"] for x in ok), 4)}))
