#!/usr/bin/env python
"""Build `grpo_hard2` (GRPO round 2, irrelevance fix) from ck100 rollouts (eval/difficulty_filter.py, 8 samples @ T=1.0)
over candidates = grpo/train (3,118) + function-masked no-call rows (scripts/make_masked_irrelevance.py).

No-call slice (target ~30%):
  * masked rows only if "clean": the original gold called ONE distinct function and the prompt is a single request
    (no ToolACE "Historical dialog" transcript). Manual review of rows ck100 always failed showed that multi-function
    golds and dialog prompts often leave a distractor that still partly answers -> label noise / over-abstention risk.
    Kept: clean masked with reward variance + clean masked never solved is EXCLUDED (noise) + a sample of clean solved.
  * xlam_irrelevance: every row with variance or never solved, plus a sample of solved ones.
  * toolace gold-no-call rows are not used (they mix "missing parameter" hesitation with tool mismatch).
Call slice: every call row with variance, constant-partial and never-solved rows (under the new +/-0.5 decision terms
these can gain variance), plus a sample of always-solved call rows as anchors against over-abstention.
Test split: 96 rows, the round-1 `grpo_hard` test sample (unchanged, for comparability)."""
import argparse, collections, json, random
ap = argparse.ArgumentParser()
ap.add_argument("--candidates", required=True); ap.add_argument("--scores", required=True); ap.add_argument("--test", required=True)
ap.add_argument("--out-dir", required=True); ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--n-const", type=int, default=150); ap.add_argument("--n-call-easy", type=int, default=100)
ap.add_argument("--n-masked-easy", type=int, default=110); ap.add_argument("--n-xlam-easy", type=int, default=40)
a = ap.parse_args(); rng = random.Random(a.seed)
C = {json.loads(l)["id"]: json.loads(l) for l in open(a.candidates)}
S = {json.loads(l)["id"]: json.loads(l) for l in open(a.scores)}
def bucket(s):
    if s["std"] > 0: return "var"
    if s["exact_rate"] == 1: return "easy"
    return "zero" if s["mean"] == 0 else "const"
def clean_masked(r):
    orig = C[r["id"][: -len("-masked")]]
    fns = {c["name"] for c in json.loads(orig["answer"])["calls"]}
    text = " ".join(m["content"] for m in r["prompt"])
    return len(fns) == 1 and "Historical dialog" not in text and len(r["prompt"]) == 1
B = collections.defaultdict(list)
for i, r in C.items():
    src, gold_call = r["source"], bool(json.loads(r["answer"])["calls"])
    b = bucket(S[i])
    if src.endswith("_masked"):
        if not clean_masked(r): B["masked_unclean"].append(r); continue
        B[f"masked_{b}"].append(r)
    elif src == "xlam_irrelevance": B[f"xlam_{b}"].append(r)
    elif not gold_call: B["toolace_nocall_unused"].append(r)
    else: B[f"call_{b}"].append(r)
take = lambda k, n=None: B[k] if n is None else rng.sample(B[k], min(n, len(B[k])))
nocall = take("masked_var") + take("masked_easy", a.n_masked_easy) + take("xlam_var") + take("xlam_zero") + take("xlam_easy", a.n_xlam_easy)
call = take("call_var") + take("call_zero") + take("call_const", a.n_const) + take("call_easy", a.n_call_easy)
keep = nocall + call; rng.shuffle(keep)
import os; os.makedirs(a.out_dir, exist_ok=True)
with open(f"{a.out_dir}/train.jsonl", "w") as f:
    for r in keep: f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(a.test) as fi, open(f"{a.out_dir}/test.jsonl", "w") as fo: fo.write(fi.read())
kb = collections.Counter()
for r in keep:
    s = r["source"]; kb[(s, bucket(S[r["id"]]))] += 1
stats = {"candidates": len(C), "buckets_all": {k: len(v) for k, v in sorted(B.items())}, "kept": len(keep),
         "kept_nocall": len(nocall), "nocall_share": round(len(nocall) / len(keep), 3),
         "kept_by_source_bucket": {f"{s}/{b}": n for (s, b), n in sorted(kb.items())},
         "variance_share_under_ck100_old_reward": round(sum(S[r["id"]]["std"] > 0 for r in keep) / len(keep), 3),
         "method": "ck100 merged, 8 samples/prompt, T=1.0, max 512 tokens, vLLM chat + hermes parser, toolrl partial reward (round-1 reward)"}
json.dump(stats, open(f"{a.out_dir}/stats.json", "w"), indent=2); print(json.dumps(stats, indent=2))
