# GRPO round 2 (irrelevance fix) on HF Jobs: 7 Dec 2026

Start model: PRIVATE `venkatchm/qwen3-4b-toolcall-grpo-ck100` (merged grpo-hard-v1 checkpoint-100; confirmed private). Data: PRIVATE `venkatchm/halo-toolrl-data:grpo_hard2`. Config: `configs/grpo-qwen3-4b-toolcall-hfjobs-hard2.yaml`. Outputs: PRIVATE bucket `venkatchm/halo-runs` under `grpo-hard2/`. Nothing was made public. The writeup and submission files were not drafted (user still holding those).

Jobs: trainer `6b1677f7dccc34da945cc89f` (COMPLETED) and vLLM `6b1677f7dccc34da945cc89b` (CANCELED after the trainer finished), both `rtx-pro-6000`, network group `halo-grpo-181b75`, timeout 180 m. Launch: `python hf_jobs/launch_grpo.py --config configs/grpo-qwen3-4b-toolcall-hfjobs-hard2.yaml --run grpo-hard2 --model venkatchm/qwen3-4b-toolcall-grpo-ck100 --timeout 180m`. The 5-minute watcher poll missed the trainer's finish by a couple of minutes; `python hf_jobs/jobs.py cancel-all` cancelled the vLLM job at 16:18:12 IST. `hf jobs ps` was then empty.

## Pool (`grpo_hard2`)

Candidates = `grpo/train` (3,118) plus 872 function-masked no-call rows from our own ToolACE/Hermes call rows (`scripts/make_masked_irrelevance.py`: drop every tool the gold answer calls, keep ≥ 2 unrelated distractors). Nothing from BFCL. Each candidate was sampled 8 times at T=1.0 from v1 ck100 (`eval/difficulty_filter.py`). Built by `scripts/build_grpo_hard2.py`.

`grpo_hard2/train` has **643** rows, **197 no-call (30.6%)**:

- No-call: clean masked rows with reward variance (27) plus 110 solved clean masked anchors; every xLAM-irrelevance row v1 ck100 did not always solve (8 var + 12 never-solved) plus 40 solved. ToolACE gold no-call rows were unused (they mix “missing parameter” hesitation with tool mismatch). Masked rows whose original gold used several functions, or whose prompt is a ToolACE dialog transcript, and masked rows the model never solved, were excluded after manual review showed label noise there.
- Call: every call row with variance (178), all never-solved (18) and 150 constant-partial, plus 100 always-solved anchors against over-abstention.

Under the *old* (round-1) reward, 33% of the kept groups had variance — lower than `grpo_hard`'s 84%, because v1 ck100 already solved most residual call errors. The new ±0.5 decision-error terms were expected to re-open signal on no-call rows. Test split = the same 96-row `grpo_hard` test, for comparability.

## Config, and what Halo 1.3.0 does or does not support

Validated on Modal CPU (`validate_grpo_config`): terms `(partial 1.0, exact 0.0, false_call −0.5, false_abstain −0.5)`, `beta 0.03`, `loss_type dapo`, `epsilon_high 0.28`, `mask_truncated_completions true`, `drop_degenerate_groups true`, `vllm_importance_sampling_correction true`.

| Knob | Used? | Notes |
|---|---|---|
| `beta: 0.03` | yes | PEFT: KL reference is the policy with the adapter disabled (= start model, v1 ck100). |
| `loss_type: dapo` | yes | Token-sum normaliser (Halo docs). No length reward. |
| `epsilon_high: 0.28` | set, **inert** | Halo docs: the clip binds only when a generation batch outlives one optimizer step. We stay at `num_iterations: 1` / on-policy, so this is a no-op. |
| `drop_degenerate_groups: true` | yes | Masks zero-variance groups out of the loss (`AdvantageShapingArguments`). Logged as `sampling/degenerate_group_frac`. |
| DAPO dynamic *re*sampling (draw new groups until variance) | **not supported** | Halo 1.3.0 online GRPO has no resample-until-variance loop. We did not fake it. |
| Decision penalties | yes | `false_call` / `false_abstain` are `[0, 1]` indicators with **negative** term weights (−0.5). A wrong call on a no-call gold now scores −0.5 instead of 0; a missed call on a gold-call row also scores −0.5, to stay balanced. |

Other knobs: 100 steps, 8 generations, T=1.0, lr 1.5e-5, warmup 5, LoRA r64 (fresh adapter on the merged v1 ck100), save/eval every 50, `scale_rewards: group`.

## Training curve (train set, 10-step means)

128 completions = 16 prompts × 8 per step. `train_runtime` 5,500 s (~1.53 h), mean ~52 s/step. Per-step CSV: `results/grpo-hard2/train_metrics.csv`.

| Steps | Partial reward | Exact-match | false_call | false_abstain | KL | Entropy | Degenerate-group frac |
|---|---|---|---|---|---|---|---|
| 1–10 | 0.761 | 0.479 | 0.029 | 0.001 | 0.0002 | 0.038 | 0.64 |
| 11–20 | 0.791 | 0.541 | 0.012 | 0.019 | 0.0012 | 0.025 | 0.72 |
| 21–50 | 0.775 | 0.524 | 0.009 | 0.007 | 0.0053 | 0.025 | 0.73 |
| 51–80 | 0.813 | 0.595 | 0.002 | 0.009 | 0.0065 | 0.022 | 0.76 |
| 81–100 | 0.807 | 0.583 | 0.013 | 0.006 | 0.0085 | 0.029 | 0.75 |

Partial reward rose from ~0.76 to ~0.81. Decision-error rates stayed low and balanced (no slide into over-abstention on the train pool). KL to v1 ck100 rose slowly to ~0.0085. Entropy did not collapse the way it did in round 1 (0.038→0.026 here, versus 0.067→0.019 by v1 step 150). Degenerate-group share stayed high (~0.73); those groups were masked out of the loss. Nothing diverged.

In-run eval on the 96-row `grpo_hard` test (not official BFCL):

| Checkpoint | Partial | Exact | false_call | false_abstain | Total reward (after −0.5 terms) |
|---|---|---|---|---|---|
| 50 | 0.880 | 0.761 | 0.020 | 0.023 | 0.859 |
| 100 | 0.890 | 0.766 | 0.028 | 0.000 | 0.876 |

## Official evals (same protocol as before)

`eval_general` on Modal (vLLM, official `bfcl-eval` 2026.3.23 V4 `single_turn`, handler `Qwen/Qwen3-4B-Instruct-2507-FC`, lm-eval IFEval + GSM8K 500, custom MMLU subset 570, `heldout_fresh` 264 at T=0). BFCL run-to-run noise is about ±0.7 on the large AST splits. Table built by `eval/summarize_general.py`. `grpo-ck100` is grpo-hard-v1 step 100.

| Metric | Base | SFT v2 | GRPO v1 ck100 | GRPO v2 ck50 | GRPO v2 ck100 |
|---|---|---|---|---|---|
| BFCL non-live AST | 87.90% | 87.17% | **88.60%** | 87.29% | 88.56% |
| simple py / java / js | 95.25 / 64.00 / 66.00 | 93.00 / 65.00 / 78.00 | 93.25 / 66.00 / 76.00 | 90.00 / 64.00 / 76.00 | 92.75 / 65.00 / 74.00 |
| multiple / parallel / par-mult | 93.50 / 93.00 / 90.00 | 92.50 / 91.00 / 86.50 | 94.50 / 92.50 / 89.00 | 93.00 / 90.50 / 89.00 | 94.00 / 92.50 / 90.50 |
| irrelevance (non-live) | 89.58% | 90.83% | 87.08% | **93.75%** | 89.58% |
| BFCL live AST | 76.61% | 75.94% | **78.76%** | 75.72% | 77.72% |
| live simple / multiple | 78.29 / 76.64 | 77.91 / 75.59 | 82.56 / 77.87 | 75.19 / 75.88 | 79.46 / 77.30 |
| live parallel / par-mult | 62.50 / 66.67 | 81.25 / 66.67 | 75.00 / 79.17 | 75.00 / 75.00 | 75.00 / 79.17 |
| live irrelevance / relevance | 81.22 / 87.50 | 76.47 / 81.25 | 73.19 / 81.25 | **84.50** / 81.25 | 79.52 / 81.25 |
| IFEval prompt strict / loose | 83.18 / 86.32 | 81.70 / 85.03 | 81.15 / 84.66 | 81.70 / 85.77 | 81.33 / 85.58 |
| IFEval inst strict / loose | 88.61 / 90.77 | 87.41 / 89.57 | 86.93 / 89.33 | 87.41 / 90.05 | 87.17 / 90.05 |
| GSM8K flex / strict (500) | 90.8 / 82.0 | 92.2 / 89.8 | 93.0 / 90.4 | 92.6 / 90.0 | 92.4 / 90.0 |
| MMLU zero-shot subset (570) | 71.58 | 70.88 | 70.70 | 70.35 | 70.53 |
| Held-out (264) exact / partial | 0.697 / 0.857 | **0.780 / 0.900** | 0.758 / 0.884 | 0.769 / 0.896 | 0.758 / 0.887 |
| Held-out irrelevance (51) | 51/51 | 51/51 | 51/51 | 51/51 | 51/51 |

Reading:

- **v2 ck50** fixed irrelevance the most (non-live 93.75, live 84.50, both above base) but **dropped official AST below the base model** (non-live 87.29, live 75.72), mainly from live_simple 75.19 vs base 78.29 / v1 82.56 — over-abstention. Not a submission candidate.
- **v2 ck100** walks that back: non-live AST 88.56 (tied with v1 88.60, +0.66 vs base), live AST 77.72 (still +1.11 vs base, −1.04 vs v1, a little outside ±0.7 noise). Non-live irrelevance is back at base (89.58, +2.50 vs v1). Live irrelevance 79.52 is **+6.33 vs v1** and −1.70 vs base — most of the hole is closed, not all of it. Live relevance held at 81.25. General ability is unchanged within noise of v1 / SFT v2 (IFEval 81.33, GSM8K 92.4, MMLU 70.53). Held-out exact matches v1 at 0.758.

## Cost

**HF Jobs (this approved round only), rtx-pro-6000 at $2.75/h:** trainer running 5,797 s (14:40:21–16:16:58 IST) = $4.43; vLLM running 5,872 s (14:40:20–16:18:12 IST) = $4.49; **about $8.91**. Scheduling was ~5 s. Under the $25 cap. No jobs left running.

**Modal** (filter rollouts, private upload of the start model, config validation, two merges, two full evals): metered 9.44 → 11.16, **about $1.72**, all on credit (billed $0). No Modal apps left running.

## Paths (private only)

- Start model (private Hub): `venkatchm/qwen3-4b-toolcall-grpo-ck100` — still private at the end of this run.
- Adapters in bucket `venkatchm/halo-runs`: `grpo-hard2/checkpoint-{50,100}`.
- Same adapters on Modal volume `halo-runs`: `/checkpoints/grpo-hard2/checkpoint-{50,100}`.
- Merged models on that volume: `/checkpoints/grpo-hard2-ck50-merged`, `/checkpoints/grpo-hard2-ck100-merged`.
- Evals: `/evals/general-grpo2-ck{50,100}/`.
- Round-2 merged weights were **not** uploaded to the Hub in this step.

## Recommendation

**Preferred submission model remains grpo-hard-v1 checkpoint-100** (`/checkpoints/grpo-hard-v1-ck100-merged`, also the private Hub repo above) **if official scoring is AST-heavy**: it still has the best official live AST (78.76 vs 77.72) and a tied non-live AST, and that live-AST gain versus base was the first clear official win.

**Prefer GRPO v2 checkpoint-100** (`/checkpoints/grpo-hard2-ck100-merged`) **if irrelevance is scored or reviewed**: it closes most of v1's irrelevance hole (live 73.19→79.52, non-live 87.08→89.58) while staying above the base model on both official AST summaries and without a general-ability drop. That matches the goal of this round. Do not submit v2 ck50.

The v2 merged model has not been uploaded to a private Hub repo yet. Writeup, `SUBMISSION.md` and `submission.yaml` are still on hold. Licence check before any public release is still open.


## Submission candidate decision (8 Dec 2026)

The user agreed to make **GRPO v2 checkpoint-100** the submission candidate. It is uploaded to the new PRIVATE model repo
`venkatchm/qwen3-4b-toolcall-grpo-v2-ck100` (from Modal volume `halo-runs`, `/checkpoints/grpo-hard2-ck100-merged`) with a
private README of the round-2 metrics. v2 ck50 stays rejected (over-abstained). v1 ck100 stays the fallback in PRIVATE
`venkatchm/qwen3-4b-toolcall-grpo-ck100`.
