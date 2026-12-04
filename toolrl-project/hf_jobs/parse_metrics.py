#!/usr/bin/env python
"""Pull the per-step metric dicts out of a Halo/TRL trainer log (stdin) -> CSV on stdout."""
import ast, csv, re, sys
keys = ["step", "rewards/tool_call/mean", "rewards/tool_call_exact/mean", "frac_reward_zero_std", "reward_std", "loss", "grad_norm",
        "entropy", "completions/mean_length", "completions/clipped_ratio", "step_time", "learning_rate"]
w = csv.writer(sys.stdout); w.writerow(keys); n = 0
for line in sys.stdin:
    for m in re.finditer(r"\{'(?:loss|eval_loss)'.*?\}", line):
        try: d = ast.literal_eval(m.group(0))
        except Exception: continue
        if "eval_loss" in d or any(k.startswith("eval_") for k in d):
            print("EVAL", {k: v for k, v in d.items() if "reward" in k or k in ("epoch",)}, file=sys.stderr); continue
        n += 1; d["step"] = n
        w.writerow([d.get(k, "") for k in keys])
