---
library_name: transformers
base_model: venkatchm/qwen3-4b-toolcall-grpo-ck100
license: apache-2.0
---

# qwen3-4b-toolcall-grpo-v2-ck100 (PRIVATE, submission candidate)

> **PRIVATE work-in-progress model.** Qwen3-4B-Instruct-2507 base license is Apache-2.0; training-data licences
> (ToolACE, xLAM-irrelevance, Hermes) still need verification before any public release.

Submission candidate for White Circle's Halo post-training competition (Dec 2026), track `ft-hf`.
Chosen on 8 Dec 2026 as the balanced model: it closed most of the irrelevance regression of the round-1
GRPO checkpoint while keeping official BFCL AST above the base model and general ability unchanged.

Pipeline: LoRA SFT v2, then GRPO round 1 (difficulty-filtered pool, 150 steps, checkpoint 100),
then GRPO round 2 (irrelevance-heavy pool `grpo_hard2`, 100 steps, beta 0.03, DAPO loss,
decision-error penalties false_call / false_abstain -0.5, degenerate-group masking). This is checkpoint 100 of round 2.
Source: Modal volume `halo-runs`, `/checkpoints/grpo-hard2-ck100-merged`. Code and results in private repo
`venkatchm/halo-private`, `toolrl-project/results/hfjobs-grpo-hard2-2026-12-07.md`.

## Official evals (bfcl-eval 2026.3.23, V4 `single_turn`, handler `Qwen/Qwen3-4B-Instruct-2507-FC`; single seed)

| Metric | Base | SFT v2 | GRPO v1 ck100 | GRPO v2 ck50 | **This model (v2 ck100)** |
|---|---|---|---|---|---|
| BFCL non-live AST | 87.90 | 87.17 | 88.60 | 87.29 | **88.56** |
| BFCL live AST | 76.61 | 75.94 | 78.76 | 75.72 | **77.72** |
| Irrelevance (non-live) | 89.58 | 90.83 | 87.08 | 93.75 | **89.58** |
| Live irrelevance | 81.22 | 76.47 | 73.19 | 84.50 | **79.52** |
| IFEval prompt strict | 83.18 | 81.70 | 81.15 | 81.70 | **81.33** |
| GSM8K 5-shot flexible (500) | 90.8 | 92.2 | 93.0 | 92.6 | **92.4** |
| MMLU zero-shot subset (570) | 71.58 | 70.88 | 70.70 | 70.35 | **70.53** |
| Held-out (264) exact / partial | 0.697 / 0.857 | 0.780 / 0.900 | 0.758 / 0.884 | 0.769 / 0.896 | **0.758 / 0.887** |

GRPO v2 ck50 was rejected as a candidate: it over-abstained (official AST below base).
BFCL run-to-run noise is about ±0.7 points on the large AST splits.
