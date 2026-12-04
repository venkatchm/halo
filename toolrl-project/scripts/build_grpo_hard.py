#!/usr/bin/env python
"""Build the `grpo_hard` config from per-prompt difficulty scores (eval/difficulty_filter.py, 8 samples @ T=1.0 from SFT v2).
Keeps every prompt whose 8 rewards differ (learning signal), plus a small sample of constant-but-not-solved prompts
(may move once the policy changes) and of fully-solved easy ones (incl. abstention rows, to keep irrelevance behaviour).
Test split: a fixed 96-row subset of the original GRPO test split, so in-run eval stays cheap."""
import argparse, collections, json, random
ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True); ap.add_argument("--test", required=True); ap.add_argument("--scores", required=True)
ap.add_argument("--out-dir", required=True); ap.add_argument("--n-hard-const", type=int, default=60)
ap.add_argument("--n-easy", type=int, default=60); ap.add_argument("--n-easy-abstain", type=int, default=25)
ap.add_argument("--n-test", type=int, default=96); ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args(); rng = random.Random(a.seed)
S = {s["id"]: s for s in map(json.loads, open(a.scores))}
train = [json.loads(l) for l in open(a.train)]
def bucket(s):
    if s["std"] > 0: return "variance"
    if s["exact_rate"] == 1: return "easy"
    return "hard_const"
B = collections.defaultdict(list)
for r in train: B[bucket(S[r["id"]])].append(r)
easy_abs = [r for r in B["easy"] if not json.loads(r["answer"]).get("calls")]
easy_call = [r for r in B["easy"] if json.loads(r["answer"]).get("calls")]
keep = (B["variance"] + rng.sample(B["hard_const"], min(a.n_hard_const, len(B["hard_const"])))
        + rng.sample(easy_abs, a.n_easy_abstain) + rng.sample(easy_call, a.n_easy - a.n_easy_abstain))
rng.shuffle(keep)
test = [json.loads(l) for l in open(a.test)]; test = rng.sample(test, a.n_test)
import os; os.makedirs(a.out_dir, exist_ok=True)
for name, rows in (("train", keep), ("test", test)):
    with open(f"{a.out_dir}/{name}.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
kb = collections.Counter(bucket(S[r["id"]]) for r in keep)
stats = {"scored_prompts": len(train), "buckets_all": {k: len(v) for k, v in B.items()},
         "kept": len(keep), "kept_buckets": dict(kb), "kept_by_source": dict(collections.Counter(r["source"] for r in keep)),
         "kept_variance_share": round(kb["variance"] / len(keep), 3), "test_rows": len(test),
         "mean_reward_kept_sftv2": round(sum(S[r["id"]]["mean"] for r in keep) / len(keep), 4),
         "method": "8 samples/prompt, temperature 1.0, max 512 tokens, SFT v2 merged via vLLM chat+hermes parser, toolrl.reward partial credit"}
json.dump(stats, open(f"{a.out_dir}/stats.json", "w"), indent=2); print(json.dumps(stats, indent=2))
