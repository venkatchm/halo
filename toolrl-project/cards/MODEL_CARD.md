---
library_name: transformers
base_model: Qwen/Qwen3-4B-Instruct-2507
license: apache-2.0
pipeline_tag: text-generation
tags:
- function-calling
- tool-use
- grpo
- halo-competition
datasets:
- venkatchm/halo-toolrl-data
---

# qwen3-4b-toolcall-grpo-v2-ck100

Made **for the White Circle Halo Competition** (Dec 2026), track `ft-hf`. `Qwen/Qwen3-4B-Instruct-2507` post-trained with
[Halo](https://github.com/whitecircle/halo) 1.3.0 for tool calling: LoRA SFT, then two rounds of online GRPO against a verifiable
BFCL-style tool-call reward. This is the full merged model (bf16), checkpoint 100 of GRPO round 2.

- Writeup: https://huggingface.co/spaces/venkatchm/halo-toolrl-writeup
- Code and recipes: https://github.com/venkatchm/halo/tree/work (folder `toolrl-project/`)
- Training data: https://huggingface.co/datasets/venkatchm/halo-toolrl-data (configs `sft_v2`, `grpo_hard`, `grpo_hard2`, `heldout`)

Pipeline: SFT v2 (12,077 rows, 13.8% no-call, 9% self-distilled general slice) -> GRPO round 1 (difficulty-filtered pool, 150 steps,
checkpoint 100) -> GRPO round 2 (irrelevance-heavy pool `grpo_hard2`, 100 steps, beta 0.03, DAPO loss, `false_call` / `false_abstain`
penalties of -0.5, degenerate-group masking; this checkpoint is step 100). It is the balanced checkpoint: it closed most of the
irrelevance regression of the round-1 model while keeping official BFCL AST above the base model.

## Use

Use it like the base model. Tools go in the `tools` argument of the chat template (Hermes-style `<tool_call>` JSON output):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("venkatchm/qwen3-4b-toolcall-grpo-v2-ck100")
model = AutoModelForCausalLM.from_pretrained("venkatchm/qwen3-4b-toolcall-grpo-v2-ck100", torch_dtype="auto", device_map="auto")
```

It is trained for single-turn function calling and for not calling a tool when none fits. It was not evaluated on multi-turn agents.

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

Official BFCL re-measured three times for the base and this model (9 Dec 2026, mean ± sd over 3 passes; the sd is serving noise, since BFCL decodes at about temperature 0):
headline (mean of non-live and live AST) 82.22 ± 0.09 -> 82.95 ± 0.04 (+0.73); non-live AST 87.85 -> 88.25; live AST 76.59 -> 77.65;
non-live irrelevance 89.03 -> 89.58; **live irrelevance 80.92 -> 79.26 (−1.66)**; live relevance 87.50 -> 81.25 (one item of 16).
Details: `toolrl-project/results/bfcl-official-3x-2026-12-09.md` in the code repo.

The table above is a single run per cell. Where it is worse than the base: live irrelevance (79.52 vs 81.22), live relevance (81.25 vs 87.50, one item of 16),
IFEval prompt strict (81.33 vs 83.18), MMLU subset (70.53 vs 71.58). Full table, method, costs and limitations are in the writeup.

## Licence and attribution

Apache-2.0, the licence of the base model Qwen/Qwen3-4B-Instruct-2507. Training data: ToolACE (Apache-2.0), Hermes function-calling v1
(Apache-2.0), Glaive function-calling v2 (Apache-2.0), xLAM-irrelevance 7.5k by MadeAgents (CC-BY-4.0, derived from Salesforce xLAM-60k),
UltraChat-200k prompts (MIT); see the dataset card for versions and citations.
