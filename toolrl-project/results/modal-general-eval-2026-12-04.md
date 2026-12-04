# BFCL (official v4 package) and general-ability check: base vs full-SFT model, 4 Dec 2026

Models: base `Qwen/Qwen3-4B-Instruct-2507` vs merged SFT (`/checkpoints/sft-qwen3-4b-toolcall-merged` on Modal volume `halo-runs`).
Served with vLLM 0.32.0 (1x H100 each), temperature 0 for lm-eval (BFCL default 0.001). Modal functions `eval_general` and `eval_mmlu`.

## BFCL: `bfcl-eval` 2026.3.23 (BFCL V4 data), handler `Qwen/Qwen3-4B-Instruct-2507-FC` (QwenFCHandler), category group `single_turn`
(all non-live + live categories, 3,641 prompts). Multi-turn, web-search and memory (agentic) categories were NOT run.

| Category | Base | SFT | Delta |
|---|---|---|---|
| **Non-live AST overall** | **87.90** | **83.98** | -3.92 |
| simple (python / java / js) | 95.25 / 64.00 / 66.00 | 89.75 / 62.00 / 64.00 | -5.5 / -2 / -2 |
| multiple | 93.50 | 90.00 | -3.5 |
| parallel | 93.00 | 88.50 | -4.5 |
| parallel_multiple | 90.00 | 85.50 | -4.5 |
| irrelevance | 89.58 | **95.83** | +6.25 |
| **Live AST overall** | **76.61** | **70.91** | -5.70 |
| live_simple | 78.29 | 69.77 | -8.5 |
| live_multiple | 76.64 | 71.42 | -5.2 |
| live_parallel (16) | 62.50 | 68.75 | +6.25 |
| live_parallel_multiple (24) | 66.67 | 62.50 | -4.2 |
| live_irrelevance | 81.22 | **90.50** | +9.3 |
| live_relevance (16) | 87.50 | **68.75** | -18.75 |

Mean of non-live and live overall: base 82.3, SFT 77.4 (-4.9). The Qwen card's 61.9 is BFCL-v3 overall with its own harness,
so it is not comparable with these single-turn-only v4 numbers.

**Diagnosis (simple_python, 400 items):** 41 failures for SFT versus 19 for base. 22 of the 41 are "Wrong number of functions",
i.e. the SFT model answers "None of the available tools can answer this request" when a tool applies (over-abstention). The base model
has none of these. Our SFT data has 28% no-call rows (xlam_irrelevance 2,993 + 1,247 from toolace/glaive), which is more than BFCL's mix.
This is why irrelevance rose and everything that needs a call fell. Our own held-out set (same distribution as training, 25% no-call)
did not show it.

## General ability (lm-eval 0.4.13 chat-completions for IFEval/GSM8K, own script for MMLU)

| Task | Base | SFT | Delta |
|---|---|---|---|
| IFEval prompt-level strict (541) | 83.18 | 78.74 | -4.4 |
| IFEval prompt-level loose | 86.32 | 82.62 | -3.7 |
| IFEval inst-level strict / loose | 88.61 / 90.77 | 85.49 / 88.13 | -3.1 / -2.6 |
| GSM8K 5-shot, flexible-extract (500) | 90.8 | 89.6 | -1.2 |
| GSM8K 5-shot, strict-match | 82.0 | 86.6 | +4.6 (format effect) |
| MMLU zero-shot, 570 q (10/subject, `eval/mmlu_quick.py`) | 71.58 | 71.93 | +0.35 (noise) |

Standard errors: IFEval prompt-level about 1.5 points, GSM8K about 1.3, MMLU about 1.9. So MMLU and GSM8K (flexible) are unchanged within noise.
IFEval fell about 4 points, roughly 3 standard errors. The judges' guide says a large drop on the general suite can disqualify, and
the exact suite and threshold are not published in the repo; this is a moderate drop in instruction following, not a collapse.
lm-eval's own `mmlu_generative` scored about 0 for both models (answer-extraction mismatch with the chat template), so it was discarded and replaced
by `eval/mmlu_quick.py`.

## Caveats
- BFCL v4 data and the v4 package, while our decontamination used the BFCL v3 question files (4,441 items). v4 single-turn categories are
  essentially the v3 ones plus a few updates; a re-decontaminate against the v4 data files is still on the to-do list (the SFT drop shows no sign of leakage helping).
- Held-out numbers (+8 points exact match) and official BFCL (-4 to -6) disagree: the held-out set shares the training distribution.
  The official BFCL is the better guide.
- Base and SFT used one seed, temperature about 0; BFCL categories with 16 to 24 items (live_parallel, live_relevance) are noisy.

## Cost
Modal metered: 3.36 -> 4.97, so about $1.61 for this step (all covered by credit, billed $0). No Modal apps left running.
Scores and raw results: volume `halo-runs` `/bfcl/{base,sft}/` and `/evals/general-*`, `/evals/mmlu-quick-*.json`; BFCL CSVs copied to `results/bfcl-v4-single-turn/`.

## HF Jobs access test
`HfApi.run_job(image="python:3.12", command=["python","-c","print('ok')"], flavor="cpu-basic")` on account `venkatchm` (not Pro, $150 prepaid credit):
started without any error, ran in under 45 s and finished COMPLETED, printing `ok`. Jobs therefore work for this free-plan account with credit.
(Job id 6b129ec95f905d9800550b51, cpu-basic about $0.0001 per minute.)
