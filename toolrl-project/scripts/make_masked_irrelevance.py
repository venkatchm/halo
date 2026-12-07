#!/usr/bin/env python
"""Hard no-call candidates by function masking (Hammer-style): take a decontaminated GRPO call row with >= 3 tools,
remove every tool the gold answer calls, keep the rest as distractors; the correct answer becomes "no call".
Guards against label noise: >= 2 distractors left, and no distractor whose name overlaps a removed gold tool's name
(shared content token or substring), so a near-duplicate tool cannot still answer the request.
Source rows come only from our own GRPO train split (ToolACE / Hermes); nothing from BFCL."""
import argparse, hashlib, json, re
ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True); ap.add_argument("--out", required=True); ap.add_argument("--max-rows", type=int, default=900)
a = ap.parse_args()
STOP = {"get", "set", "list", "api", "info", "data", "search", "find", "the", "by", "of", "for", "v1", "v2", "and", "to", "a", "tool", "fetch", "retrieve", "check", "details", "detail", "query"}
def toks(name):
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return {t for t in re.split(r"[^a-zA-Z0-9]+", name.lower()) if t and t not in STOP and len(t) > 2}
out = []
for line in open(a.train):
    r = json.loads(line)
    if r["source"] not in ("toolace", "hermes"): continue
    g = json.loads(r["answer"])
    if not g["calls"]: continue
    tools = json.loads(r["tools"])
    if len(tools) < 3: continue
    gold = {c["name"] for c in g["calls"]}
    keep = [t for t in tools if t["function"]["name"] not in gold]
    if len(keep) < 2 or len(keep) == len(tools): continue
    gtok = set().union(*(toks(n) for n in gold)); glow = [n.lower() for n in gold]
    def clash(t):
        n = t["function"]["name"]; nl = n.lower()
        return bool(toks(n) & gtok) or any(nl in x or x in nl for x in glow)
    if any(clash(t) for t in keep): continue
    out.append({"id": r["id"] + "-masked", "source": r["source"] + "_masked", "prompt": r["prompt"],
                "tools": json.dumps(keep, ensure_ascii=False), "answer": json.dumps({"calls": [], "defaults": {}})})
out.sort(key=lambda r: hashlib.md5(r["id"].encode()).hexdigest()); out = out[:a.max_rows]
with open(a.out, "w") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
import collections; print(len(out), collections.Counter(r["source"] for r in out))
