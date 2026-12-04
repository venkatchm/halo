#!/usr/bin/env python
"""Self-distilled general-instruction slice for the SFT mix (protects instruction following / chat ability).

Prompts: first user turns of HuggingFaceH4/ultrachat_200k (MIT). Half get 1-2 verifiable formatting constraints
appended (our own wording; checked in code, only passing answers are kept = rejection sampling). Answers come from the
BASE model (Qwen3-4B-Instruct-2507, Apache-2.0) served by vLLM, so the slice teaches 'stay like the base'. Rows with an
8-gram overlap with google/IFEval prompts are dropped. Runs inside the Modal eval image (needs a server on --endpoint).
"""
import argparse, json, random, re, urllib.request
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("--endpoint", default="http://localhost:1053/v1")
ap.add_argument("--model", default="policy")
ap.add_argument("--plain", type=int, default=600)
ap.add_argument("--constrained", type=int, default=700)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
rng = random.Random(a.seed)

WORDS = ["balance", "future", "simple", "community", "careful", "growth", "reason", "pattern", "energy", "window"]


def c_lower(): return ("Write your whole answer in lowercase letters only.", lambda t: t == t.lower())
def c_upper(): return ("Write your whole answer in capital letters only.", lambda t: t == t.upper())
def c_nocomma(): return ("Do not use any commas in your answer.", lambda t: "," not in t)
def c_max(): n = rng.choice([40, 60, 80, 120]); return (f"Keep your answer under {n} words.", lambda t, n=n: len(t.split()) < n)
def c_min(): n = rng.choice([150, 200, 250]); return (f"Your answer must be at least {n} words long.", lambda t, n=n: len(t.split()) >= n)
def c_kw():
    ks = rng.sample(WORDS, 2); return (f"Make sure the words \"{ks[0]}\" and \"{ks[1]}\" both appear in your answer.",
                                       lambda t, ks=ks: all(k in t.lower() for k in ks))
def c_end():
    p = rng.choice(["Hope this helps.", "Let me know if you want more detail.", "That is all for now."])
    return (f"Finish with this exact sentence and nothing after it: {p}", lambda t, p=p: t.strip().endswith(p))
def c_bullets():
    n = rng.choice([3, 4, 5]); return (f"Use exactly {n} markdown bullet points (lines starting with \"* \") and no other lists.",
                                       lambda t, n=n: len(re.findall(r"^\* ", t, flags=re.M)) == n and not re.search(r"^\s*(\d+\.|-) ", t, flags=re.M))
def c_title(): return ("Give your answer a title wrapped in double angle brackets, like <<title>>.", lambda t: re.search(r"<<[^<>\n]+>>", t) is not None)
def c_paras():
    n = rng.choice([2, 3, 4]); return (f"Write exactly {n} paragraphs and separate them with a line containing only ***.",
                                       lambda t, n=n: len([p for p in re.split(r"\n\s*\*\*\*\s*\n", t.strip()) if p.strip()]) == n and t.count("***") == n - 1)
def c_ps(): return ("Add a postscript at the end that starts with P.S.", lambda t: re.search(r"^\s*P\.S\.", t, flags=re.M) is not None)
def c_quote(): return ("Wrap your entire answer in double quotation marks.", lambda t: t.strip().startswith('"') and t.strip().endswith('"'))

CONFLICT = [{c_lower, c_upper}, {c_max, c_min}, {c_bullets, c_paras}, {c_quote, c_end}, {c_quote, c_ps}, {c_end, c_ps}, {c_upper, c_kw}, {c_nocomma, c_paras}]
ALL = [c_lower, c_upper, c_nocomma, c_max, c_min, c_kw, c_end, c_bullets, c_title, c_paras, c_ps, c_quote]


def pick():
    k = rng.choice([1, 1, 2])
    while True:
        fs = rng.sample(ALL, k)
        if not any(set(fs) >= c for c in CONFLICT):
            return [f() for f in fs]


def chat(prompt: str):
    body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.3, "max_tokens": 1100}
    req = urllib.request.Request(a.endpoint + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    ch = json.loads(urllib.request.urlopen(req, timeout=600).read())["choices"][0]
    return ch["message"]["content"] or "", ch["finish_reason"]


from datasets import load_dataset
ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
prompts = []
for r in ds:
    q = r["messages"][0]["content"].strip()
    if 20 <= len(q) <= 350 and "\n" not in q:
        prompts.append(q)
    if len(prompts) >= 12000:
        break
rng.shuffle(prompts)
ife = load_dataset("google/IFEval", split="train")
def grams(s, n=8):
    t = re.findall(r"[a-z0-9]+", s.lower()); return {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}
ife_g = set().union(*[grams(r["prompt"]) for r in ife])
prompts = [p for p in prompts if not (grams(p) & ife_g)]
plain, cons = prompts[: a.plain], prompts[a.plain: a.plain + a.constrained * 2]


def do_plain(p):
    t, fr = chat(p)
    return {"prompt": p, "answer": t} if fr == "stop" and t.strip() else None


def do_cons(p):
    cs = pick(); full = p + " " + " ".join(c[0] for c in cs)
    for _ in range(2):
        t, fr = chat(full)
        if fr == "stop" and t.strip() and all(c[1](t) for c in cs):
            return {"prompt": full, "answer": t}
    return None


with ThreadPoolExecutor(64) as ex:
    pl = [r for r in ex.map(do_plain, plain) if r]
    cr_all = list(ex.map(do_cons, cons))
cr = [r for r in cr_all if r][: a.constrained]
print(json.dumps({"plain_kept": len(pl), "constrained_tried": len(cons), "constrained_kept": len(cr),
                  "constrained_pass_rate": round(sum(1 for r in cr_all if r) / max(1, len(cr_all)), 3)}))
rows = []
for i, r in enumerate(pl + cr):
    rows.append({"id": f"general-{i}", "source": "general_selfdistill",
                 "prompt": [{"role": "user", "content": r["prompt"], "tool_calls": None, "name": None},
                            {"role": "assistant", "content": r["answer"], "tool_calls": None, "name": None}],
                 "tools": None})
with open(a.out, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("wrote", len(rows), a.out)
