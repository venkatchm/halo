# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507 (the same value as extra.model in submission.yaml)
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal
- Team lead: @venkatchm
- Branch of the public fork that holds the final code: work

## What changed and why

Post-training for tool calling with Halo 1.3.0. LoRA SFT on BFCL-decontaminated public data (ToolACE, Hermes FC, xLAM-irrelevance, Glaive, plus a small self-distilled general slice), then two rounds of online GRPO against a verifiable BFCL-style tool-call reward (`toolrl-project/toolrl/reward.py`, registered on Halo's online-GRPO arm by `toolrl-project/scripts/online_toolcall.py`). Round 1 trains on a difficulty-filtered pool; round 2 adds `false_call` / `false_abstain` penalties, DAPO loss and function-masked no-call rows to repair a drop in irrelevance. The first SFT regressed on BFCL because of too many no-call rows; the rebalanced SFT v2 fixed it. The goal is fewer wrong and spurious tool calls in a 4B model without losing general ability.

## Result

Headline (submission.yaml `result`): official BFCL V4 single-turn AST, mean of non-live and live, 82.26 for the base model and 83.14 for the submitted model. Non-live 87.90 to 88.56, live 76.61 to 77.72. One run per side on Modal H100 jobs, temperature 0, `bfcl-eval` 2026.3.23, BFCL run-to-run noise about 0.7 points, so only the live gain is clearly outside it. Held-out exact match (264 rows, in-distribution) 69.7 to 75.8 percent. Live irrelevance 81.22 to 79.52, live relevance 87.50 to 81.25 (one item of 16), IFEval prompt strict 83.18 to 81.33, instruction strict 88.61 to 87.17, MMLU subset 71.58 to 70.53, GSM8K flexible 90.8 to 92.4. All 11 measured points are in `result.points`, slowdowns included.

## How to reproduce

```bash
python toolrl-project/eval/rerun_eval.py --model venkatchm/qwen3-4b-toolcall-grpo-v2-ck100 --limit 10 --seeds 0
```

This is the smoke form of the scoring command (`finetune.eval_command` without `--limit`). It needs one GPU of any size that holds a 4B model in bf16, a public model and public datasets, no token, and installs nothing. Measured on a Modal H100 in the Halo trainer image: about 2 minutes with the model cached. Training used Hugging Face Jobs (RTX PRO 6000) and Modal; the commands are in `finetune.command` and the writeup.

## What it builds on

Halo 1.3.0; ToolACE; Hermes function-calling v1; xLAM-irrelevance 7.5k (derived from Salesforce xLAM-60k); Glaive function-calling v2; UltraChat-200k prompts; BFCL and `bfcl-eval`; IFEval, GSM8K, MMLU via `lm-eval`; Hammer's function-masking idea; Qwen3-4B-Instruct-2507. Links and licences are in `builds_on` and in the writeup.

## Limits

Small gains on a single run per side. Live irrelevance and IFEval strict are slightly below the base model. Single-turn only (BFCL multi-turn not run). The held-out set shares sources with the training data. No multi-seed training. The `eval_command` uses our own checker, so its numbers are not interchangeable with the official-package numbers in `result`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD: to be filled in by the participant -->
