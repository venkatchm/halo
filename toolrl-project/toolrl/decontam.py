"""Decontamination against BFCL (the eval set) so judges' duplicate checks find nothing.

Three signals per training row, all reported; which ones drop a row is configurable (default: all three):
  1. exact   - normalised first user query equals a BFCL question
  2. ngram   - shares any 13-word n-gram with a BFCL question, or >= 50% of its 8-grams appear in BFCL
  3. sig     - a tool whose (normalised name, parameter-name set) equals a BFCL function signature
A softer 4th signal, `name` (same normalised function name, different params), is reported, not dropped.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

_WORD = re.compile(r"[a-z0-9]+")


def norm_text(s: str) -> str:
    return " ".join(_WORD.findall(s.lower()))


def ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def norm_fn_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def signature(fn: dict) -> tuple[str, frozenset[str]]:
    params = (fn.get("parameters") or {}).get("properties") or {}
    return norm_fn_name(fn.get("name", "")), frozenset(params)


@dataclass
class BFCLIndex:
    queries: set[str] = field(default_factory=set)
    grams13: set[tuple[str, ...]] = field(default_factory=set)
    grams8: set[tuple[str, ...]] = field(default_factory=set)
    sigs: set[tuple[str, frozenset[str]]] = field(default_factory=set)
    names: set[str] = field(default_factory=set)
    n_items: int = 0
    files: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, bfcl_dir: Path) -> "BFCLIndex":
        idx = cls()
        for f in sorted(bfcl_dir.glob("BFCL_v*_*.json")):
            idx.files.append(f.name)
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                idx.n_items += 1
                turns = row.get("question") or []
                for turn in turns:
                    for msg in (turn if isinstance(turn, list) else [turn]):
                        if isinstance(msg, dict) and msg.get("role") == "user":
                            t = norm_text(str(msg.get("content", "")))
                            if not t:
                                continue
                            idx.queries.add(t)
                            toks = t.split()
                            idx.grams13 |= ngrams(toks, 13)
                            idx.grams8 |= ngrams(toks, 8)
                for fn in row.get("function") or []:
                    if isinstance(fn, dict):
                        idx.sigs.add(signature(fn))
                        idx.names.add(norm_fn_name(fn.get("name", "")))
        return idx

    def flags(self, query: str, tools: list[dict]) -> set[str]:
        out: set[str] = set()
        t = norm_text(query)
        if t in self.queries:
            out.add("exact")
        toks = t.split()
        if ngrams(toks, 13) & self.grams13:
            out.add("ngram")
        else:
            g8 = ngrams(toks, 8)
            if g8 and len(g8 & self.grams8) / len(g8) >= 0.5:
                out.add("ngram")
        for tool in tools:
            fn = tool.get("function", tool)
            sig = signature(fn)
            if sig in self.sigs:
                out.add("sig")
            elif sig[0] in self.names:
                out.add("name")
        return out


def decontaminate(records: list[dict], index: BFCLIndex, drop_on=("exact", "ngram", "sig")):
    kept, report = [], {"bfcl_items": index.n_items, "bfcl_files": index.files, "drop_on": list(drop_on),
                        "by_source": {}}
    per = {}
    for r in records:
        fl = index.flags(r["query"], r["tools"])
        s = per.setdefault(r["source"], Counter())
        s["total"] += 1
        for f in fl:
            s[f] += 1
        if fl & set(drop_on):
            s["dropped"] += 1
            continue
        kept.append(r)
    report["by_source"] = {k: dict(v) for k, v in per.items()}
    return kept, report
