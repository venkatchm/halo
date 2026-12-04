#!/usr/bin/env python
"""Rebuild the SFT mix (v2) from the v1 processed files. Why: SFT v1 over-abstained on official BFCL
(28% no-call rows; 22 of 41 simple_python failures were 'None of the available tools...').

Changes vs v1 (selection is a pure function of the row id, so it is reproducible):
  * xlam_irrelevance no-call rows: keep a fraction (default 1300 of 2993) and vary the refusal wording (6 variants)
  * toolace no-call rows: drop the 'lacks the parameters / need more info' and 'other' ones (they teach hesitating on
    answerable requests), keep only the tool-mismatch refusals
  * glaive: keep ~2200 of 3619 call rows and ~250 of 416 no-call rows
  * toolace/hermes call rows: all kept
  * + a self-distilled general slice (scripts/make_general.py), appended unchanged
Outputs sft_v2_train.jsonl / sft_v2_val.jsonl (val gets the same filters, no general rows) + sft_v2_stats.json.
"""
import argparse, hashlib, json, re
from collections import Counter
from pathlib import Path

VARIANTS = [
    "None of the available tools can answer this request, so I can't call one. I can help if you share more details or if a suitable tool becomes available.",
    "None of the provided functions fit this request, so I won't call any of them. If you tell me more, or a matching tool is added, I can try again.",
    "I can't help with this using the tools I have: none of them match what you're asking for, so no function call is appropriate here.",
    "The available functions don't cover this request, so I'm not going to call any. Let me know if there is another way I can help.",
    "This request is outside what the provided tools can do, so I won't make a tool call for it. I'm happy to help if a relevant tool is available.",
    "Sorry, none of the tools I have access to are relevant to this question, so I can't make a function call for it.",
]
PARAM = re.compile(r"lack|insufficient|missing|need the following|provide the|more information|please provide|required param|specify")
MISMATCH = re.compile(r"do not (align|match)|not (relevant|suitable|related|applicable|align|match)|unrelated|cannot|can't|can not|does not (align|match|provide|support)|none of|no function|not able|unable")


def h(s: str) -> float:
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def nocall(r) -> bool:
    return not any(m.get("tool_calls") for m in r["prompt"] if m["role"] == "assistant")


def select(rows, keep_xlam, keep_glaive_call, keep_glaive_nocall, n_xlam, n_gcall, n_gnocall):
    out = []
    for r in rows:
        src, nc = r["source"], nocall(r)
        if src == "xlam_irrelevance":
            if h(r["id"]) >= keep_xlam: continue
            r = json.loads(json.dumps(r))
            r["prompt"][1]["content"] = VARIANTS[int(h("v" + r["id"]) * len(VARIANTS)) % len(VARIANTS)]
        elif src == "toolace" and nc:
            t = next(m["content"] for m in r["prompt"] if m["role"] == "assistant").lower()
            if PARAM.search(t) or not MISMATCH.search(t): continue
        elif src == "glaive":
            if (nc and h(r["id"]) >= keep_glaive_nocall) or (not nc and h(r["id"]) >= keep_glaive_call): continue
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--general", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--xlam", type=int, default=1300)
    ap.add_argument("--glaive-calls", type=int, default=2200)
    ap.add_argument("--glaive-nocall", type=int, default=250)
    a = ap.parse_args()
    P, O = Path(a.processed), Path(a.out); O.mkdir(parents=True, exist_ok=True)
    train = [json.loads(l) for l in open(P / "sft_train.jsonl")]
    val = [json.loads(l) for l in open(P / "sft_val.jsonl")]
    cnt = Counter((r["source"], nocall(r)) for r in train)
    kx = a.xlam / cnt[("xlam_irrelevance", True)]
    kgc = a.glaive_calls / cnt[("glaive", False)]
    kgn = a.glaive_nocall / cnt[("glaive", True)]
    t2, v2 = (select(x, kx, kgc, kgn, 0, 0, 0) for x in (train, val))
    gen = [json.loads(l) for l in open(a.general)]
    t2 = t2 + gen
    # deterministic shuffle
    t2.sort(key=lambda r: h("s" + r["id"]))
    for name, rows in (("sft_v2_train", t2), ("sft_v2_val", v2)):
        with open(O / f"{name}.jsonl", "w") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    def comp(rows):
        c = Counter(("general" if r["source"] == "general_selfdistill" else r["source"], "nocall" if nocall(r) else "call") for r in rows)
        n = len(rows); nc = sum(v for (s, k), v in c.items() if k == "nocall" and s != "general")  # tool rows with no call
        return {"rows": n, "tool_no_call_rows": nc, "tool_no_call_share": round(nc / n, 4),
                "general_share": round(sum(v for (s, k), v in c.items() if s == "general") / n, 4),
                "by_source_kind": {f"{s}/{k}": v for (s, k), v in sorted(c.items())}}
    stats = {"train": comp(t2), "val": comp(v2), "v1_train_no_call_share": round(sum(v for (s, k), v in cnt.items() if k) / len(train), 4)}
    (O / "sft_v2_stats.json").write_text(json.dumps(stats, indent=2)); print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
