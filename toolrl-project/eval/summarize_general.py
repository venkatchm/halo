#!/usr/bin/env python
"""Table of eval_general outputs (downloaded /evals/general-<tag> dirs) for several tags, as markdown."""
import csv, glob, json, sys
root, tags = sys.argv[1], sys.argv[2:]
def csvrow(t, name):
    return next(csv.DictReader(open(f"{root}/general-{t}/bfcl_score/data_{name}.csv")))
def lm(t, task):
    f = sorted(glob.glob(f"{root}/general-{t}/{task}/*/results_*.json"))[-1]
    return json.load(open(f))["results"][task]
rows = {}
for t in tags:
    nl, lv = csvrow(t, "non_live"), csvrow(t, "live"); ie, gs = lm(t, "ifeval"), lm(t, "gsm8k")
    h = json.load(open(f"{root}/general-{t}/heldout.json"))["results_seed0"]
    irr = [r for r in h if r["category"] == "xlam_irrelevance"]
    rows[t] = {
        "BFCL non-live AST": nl["Non-Live Overall Acc"], "simple py/java/js": f'{nl["Python Simple AST"]} / {nl["Java Simple AST"]} / {nl["JavaScript Simple AST"]}',
        "multiple / parallel / par-mult": f'{nl["Multiple AST"]} / {nl["Parallel AST"]} / {nl["Parallel Multiple AST"]}',
        "irrelevance": nl["Irrelevance Detection"], "BFCL live AST": lv["Live Overall Acc"],
        "live simple / multiple": f'{lv["Python Simple AST"]} / {lv["Python Multiple AST"]}',
        "live parallel / par-mult": f'{lv["Python Parallel AST"]} / {lv["Python Parallel Multiple AST"]}',
        "live irrelevance / relevance": f'{lv["Irrelevance Detection"]} / {lv["Relevance Detection"]}',
        "IFEval prompt strict / loose": f'{100*ie["prompt_level_strict_acc,none"]:.2f} / {100*ie["prompt_level_loose_acc,none"]:.2f}',
        "IFEval inst strict / loose": f'{100*ie["inst_level_strict_acc,none"]:.2f} / {100*ie["inst_level_loose_acc,none"]:.2f}',
        "GSM8K flex / strict": f'{100*gs["exact_match,flexible-extract"]:.1f} / {100*gs["exact_match,strict-match"]:.1f}',
        "MMLU subset (570)": f'{100*json.load(open(f"{root}/general-{t}/mmlu_quick.json"))["acc"]:.2f}',
        "Held-out (264) exact / partial": f'{sum(r["exact"] for r in h)/len(h):.3f} / {sum(r["score"] for r in h)/len(h):.3f}',
        "Held-out irrelevance (51)": f'{sum(r["exact"] for r in irr)}/{len(irr)}'}
keys = list(rows[tags[0]])
print("| Metric | " + " | ".join(tags) + " |"); print("|---" * (len(tags) + 1) + "|")
for k in keys: print(f"| {k} | " + " | ".join(rows[t][k] for t in tags) + " |")
