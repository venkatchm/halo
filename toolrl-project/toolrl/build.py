"""End-to-end data build: download -> normalise -> dedup -> decontaminate vs BFCL -> split -> write Halo files.

Outputs (data/processed/):
  sft_train.jsonl, sft_val.jsonl   {"id", "source", "prompt": [OpenAI messages], "tools": "<json>"}
      Halo SFT: conversation_field: prompt, tools_field: tools (tool_calls.arguments kept as JSON text,
      which Halo's chat render accepts: agent-docs/data/dataset-formats.md#tool-call-arguments)
  grpo_train.jsonl, grpo_val.jsonl {"id", "source", "prompt": [{"role": "user", ...}], "tools": "<json>",
                                    "answer": "<gold json for toolrl.reward>"}
      Halo online GRPO: prompt_field: prompt, answer_field: answer, tools_field: tools
  heldout_fresh.jsonl              own held-out items (same format as grpo) for a "fresh items" eval
  stats.json, decontam_report.json

SFT and GRPO pools are disjoint by normalised query hash, so RL never sees an SFT prompt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from toolrl.decontam import BFCLIndex, decontaminate, norm_text
from toolrl.reward import exact_gold
from toolrl.sources import SOURCES, download, iter_records

DEFAULT_LIMITS = {"toolace": None, "hermes": None, "xlam_irrelevance": None, "glaive": 15000, "xlam60k": None}


def qhash(q: str) -> float:
    return int(hashlib.sha1(norm_text(q).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def uniform_message(m: dict) -> dict:
    """Same keys on every message so Arrow infers one struct type (not a per-row JSON blob)."""
    return {"role": m["role"], "content": m.get("content") or "", "tool_calls": m.get("tool_calls") or None,
            "name": m.get("name")}


def to_sft(r: dict) -> dict:
    return {"id": r["id"], "source": r["source"], "prompt": [uniform_message(m) for m in r["messages"]],
            "tools": json.dumps(r["tools"], ensure_ascii=False)}


def to_grpo(r: dict) -> dict:
    return {"id": r["id"], "source": r["source"], "prompt": [{"role": "user", "content": r["query"]}],
            "tools": json.dumps(r["tools"], ensure_ascii=False),
            "answer": exact_gold(r["gold"], r.get("defaults"))}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--bfcl-dir", default="data/raw/bfcl")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--sources", default="toolace,hermes,xlam_irrelevance,glaive",
                    help="add xlam60k only with HF_TOKEN + accepted terms (gated, research-only note on its card)")
    ap.add_argument("--limit", type=int, default=None, help="cap rows per source (quick sample runs)")
    ap.add_argument("--grpo-frac", type=float, default=0.25, help="share of verifiable rows reserved for GRPO")
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--fresh-frac", type=float, default=0.02, help="own held-out eval slice")
    ap.add_argument("--max-abstain-share", type=float, default=0.25, help="cap of no-call rows in GRPO/SFT pools")
    ap.add_argument("--drop-on", default="exact,ngram,sig")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    raw, out = Path(a.raw_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)

    records, skipped = [], {}
    for name in a.sources.split(","):
        src = SOURCES[name]
        path = download(src, raw)
        if path is None:
            skipped[name] = "download failed (gated?)"
            continue
        limit = a.limit or DEFAULT_LIMITS.get(name)
        recs = list(iter_records(name, path, limit=limit))
        print(f"[normalise] {name}: {len(recs)} records")
        records.extend(recs)

    # exact dedup on (query, tool names)
    seen, deduped = set(), []
    for r in records:
        key = (norm_text(r["query"]), tuple(sorted(t["function"]["name"] for t in r["tools"])))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(r)
    n_dupes = len(records) - len(deduped)

    index = BFCLIndex.load(Path(a.bfcl_dir))
    clean, report = decontaminate(deduped, index, drop_on=tuple(a.drop_on.split(",")))
    print(f"[decontam] {len(deduped)} -> {len(clean)} (BFCL items indexed: {index.n_items})")

    # split by query hash: fresh | val | grpo | sft
    buckets = defaultdict(list)
    lo_grpo = a.fresh_frac
    lo_sft = a.fresh_frac + a.grpo_frac
    n_unverifiable_in_rl_range = 0
    for r in clean:
        h = qhash(r["query"])  # every bucket is a pure function of the query, so a query never spans splits
        verifiable = r["gold"] is not None and SOURCES[r["source"]].use_grpo
        if h < lo_sft:
            if not verifiable:
                n_unverifiable_in_rl_range += 1  # dropped: would share a query hash range with RL/eval rows
                continue
            if h < lo_grpo:
                buckets["fresh"].append(r)
            elif h < lo_grpo + a.grpo_frac * 0.1:
                buckets["grpo_val"].append(r)
            else:
                buckets["grpo_train"].append(r)
        elif SOURCES[r["source"]].use_sft:
            (buckets["sft_val"] if h < lo_sft + a.val_frac else buckets["sft_train"]).append(r)

    def cap_abstain(rows: list[dict]) -> list[dict]:
        calls = [r for r in rows if r["gold"] != []]
        abst = [r for r in rows if r["gold"] == []]
        max_abst = int(a.max_abstain_share * len(calls) / (1 - a.max_abstain_share)) if calls else len(abst)
        rng.shuffle(abst)
        mixed = calls + abst[:max_abst]
        rng.shuffle(mixed)
        return mixed

    for k in ("grpo_train", "grpo_val", "fresh", "sft_train", "sft_val"):
        buckets[k] = cap_abstain(buckets[k])

    write_jsonl(out / "sft_train.jsonl", [to_sft(r) for r in buckets["sft_train"]])
    write_jsonl(out / "sft_val.jsonl", [to_sft(r) for r in buckets["sft_val"]])
    write_jsonl(out / "grpo_train.jsonl", [to_grpo(r) for r in buckets["grpo_train"]])
    write_jsonl(out / "grpo_val.jsonl", [to_grpo(r) for r in buckets["grpo_val"]])
    write_jsonl(out / "heldout_fresh.jsonl", [to_grpo(r) for r in buckets["fresh"]])

    # leakage self-check: no query appears in two splits
    owner, leaks = {}, 0
    for k in ("sft_train", "sft_val", "grpo_train", "grpo_val", "fresh"):
        for r in buckets[k]:
            q = norm_text(r["query"])
            if owner.setdefault(q, k) != k:
                leaks += 1

    def kind(r):
        return "abstain" if r["gold"] == [] else ("parallel" if r["gold"] and len(r["gold"]) > 1 else
                                                  ("single" if r["gold"] else "unverified"))

    stats = {
        "sources_used": sorted({r["source"] for r in records}), "skipped": skipped,
        "normalised": len(records), "exact_duplicates_removed": n_dupes, "after_decontam": len(clean),
        "cross_split_query_leaks": leaks,
        "unverifiable_dropped_from_rl_hash_range": n_unverifiable_in_rl_range,
        "splits": {k: {"rows": len(v), "by_source": dict(Counter(r["source"] for r in v)),
                       "by_kind": dict(Counter(kind(r) for r in v)),
                       "avg_tools": round(sum(len(r["tools"]) for r in v) / max(1, len(v)), 2),
                       "avg_turns": round(sum(len(r["messages"]) for r in v) / max(1, len(v)), 2)}
                   for k, v in buckets.items()},
        "licenses": {n: SOURCES[n].license for n in sorted({r["source"] for r in records})},
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    (out / "decontam_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(stats["splits"], indent=1))
    return stats


if __name__ == "__main__":
    main()
