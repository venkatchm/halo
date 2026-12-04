#!/usr/bin/env python
"""Quick zero-shot MMLU through an OpenAI-compatible chat endpoint (lm-eval's mmlu_generative scored 0 for the
chat template, so this is a small own replacement). N questions per subject (seed 0), answer = first A-D letter."""
import argparse, json, random, re, urllib.request
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("--endpoint", default="http://localhost:1053/v1")
ap.add_argument("--model", required=True)
ap.add_argument("--per-subject", type=int, default=10)
ap.add_argument("--out", required=True)
a = ap.parse_args()

from datasets import load_dataset
ds = load_dataset("cais/mmlu", "all", split="test")
by = {}
for r in ds:
    by.setdefault(r["subject"], []).append(r)
rng = random.Random(0)
rows = []
for s in sorted(by):
    rng.shuffle(by[s]); rows += by[s][: a.per_subject]


def ask(r):
    subj = r["subject"].replace("_", " ")
    q = (f"The following is a multiple choice question about {subj}. Reply with only the letter of the correct answer.\n\n"
         f"{r['question']}\n" + "".join(f"{l}. {c}\n" for l, c in zip("ABCD", r["choices"])) + "Answer:")
    body = {"model": a.model, "messages": [{"role": "user", "content": q}], "temperature": 0, "max_tokens": 16}
    req = urllib.request.Request(a.endpoint + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    txt = json.loads(urllib.request.urlopen(req, timeout=300).read())["choices"][0]["message"]["content"] or ""
    m = re.search(r"\b([ABCD])\b", txt)
    return {"subject": r["subject"], "pred": m.group(1) if m else None, "gold": "ABCD"[r["answer"]], "raw": txt[:40]}


with ThreadPoolExecutor(64) as ex:
    res = list(ex.map(ask, rows))
acc = sum(x["pred"] == x["gold"] for x in res) / len(res)
unparsed = sum(x["pred"] is None for x in res) / len(res)
print(json.dumps({"n": len(res), "acc": round(acc, 4), "unparsed": round(unparsed, 4)}))
json.dump({"n": len(res), "acc": acc, "unparsed": unparsed, "results": res}, open(a.out, "w"))
