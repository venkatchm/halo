# GRPO real run on HF Jobs (difficulty-filtered): 4 Dec 2026

Start model: PRIVATE `venkatchm/qwen3-4b-toolcall-sft-v2`. Data: PRIVATE `venkatchm/halo-toolrl-data:grpo_hard` (736 train / 96 test). Config: `configs/grpo-qwen3-4b-toolcall-hfjobs-hard.yaml` (150 steps, LoRA r64, lr 2e-5, beta 0, 8 generations, T=1.0, eval/save every 50). Outputs: PRIVATE bucket `venkatchm/halo-runs` under `grpo-hard-v1/`. Nothing was made public.

Jobs: trainer `6b12b85d5f905d9800557a72` (COMPLETED) and vLLM `6b12b85ddccc34da944d80a2` (CANCELED after the trainer finished), both `rtx-pro-6000`, network group `halo-grpo-34dcad`, timeout 210 m. Launcher: `python hf_jobs/launch_grpo.py --config configs/grpo-qwen3-4b-toolcall-hfjobs-hard.yaml --run grpo-hard-v1 --timeout 210m`.

## Filter (`grpo_hard`)

Every one of the 3,118 `grpo` train prompts was scored with 8 samples at temperature 1.0 from SFT v2 (`eval/difficulty_filter.py` on Modal, same partial-credit reward as GRPO). Built by `scripts/build_grpo_hard.py`.

| Bucket (SFT v2, 8 samples) | Count | Kept |
|---|---|---|
| Reward variance (learning signal) | 616 | 616 (all) |
| Constant, not all-exact | 340 | 60 |
| All 8 exact (easy), incl. 25 abstention rows | 2,162 | 60 |
| **Train total** | 3,118 | **736** (83.7% of groups had variance) |
| Test (fixed sample of original `grpo/test`) | 312 | 96 |

Kept by source: toolace 614, hermes 89, xlam_irrelevance 33. Mean SFT v2 reward on the kept set: 0.693. Mean reward on the unfiltered pool had been 0.882 (2,162 / 3,118 all-exact), which is why the smoke run saw 50–81% zero-variance groups.

## Timeline (IST, UTC+5:30)

- Jobs submitted 18:25:57 IST (12:55:57 UTC). vLLM RUNNING 18:39:09, trainer RUNNING 18:42:31 after image pull.
- 150 steps, `train_runtime` 7,025 s (~1.95 h), mean ~44 s/step. Trainer finished 20:41:12 IST (15:11:12 UTC; running 7,120 s).
- Watcher `hf_jobs/monitor_grpo.sh` cancelled the vLLM job at 20:42:51 IST. `hf jobs ps` then empty; nothing left running.

## Training curve (train set, 15-step means)

128 completions = 16 prompts × 8 per optimizer step. Per-step CSV: `results/grpo-hard-v1/train_metrics.csv`.

| Steps | Partial reward | Exact-match | Frac groups zero reward std | Entropy | Mean completion tokens | Step time s |
|---|---|---|---|---|---|---|
| 1–15 | 0.678 | 0.353 | 0.15 | 0.067 | 113 | 48 |
| 16–30 | 0.665 | 0.322 | 0.25 | 0.056 | 104 | 46 |
| 31–45 | 0.671 | 0.362 | 0.28 | 0.043 | 94 | 42 |
| 46–60 | 0.745 | 0.458 | 0.43 | 0.040 | 98 | 42 |
| 61–75 | 0.783 | 0.522 | 0.53 | 0.036 | 94 | 47 |
| 76–90 | 0.745 | 0.443 | 0.55 | 0.027 | 99 | 44 |
| 91–105 | 0.792 | 0.524 | 0.57 | 0.020 | 106 | 45 |
| 106–120 | 0.783 | 0.517 | 0.65 | 0.016 | 98 | 41 |
| 121–135 | 0.796 | 0.542 | 0.63 | 0.028 | 91 | 45 |
| 136–150 | 0.812 | 0.577 | 0.72 | 0.019 | 96 | 42 |

Partial reward rose from ~0.67 to ~0.81, exact-match from ~0.35 to ~0.58. Zero-variance share rose as the policy solved more of the hard pool (expected). Entropy fell. Nothing diverged (loss stayed small, no NaNs). No KL is logged (beta = 0).

In-run eval on the 96-row `grpo_hard` test split (not official BFCL):

| Checkpoint | Eval partial reward | Eval exact-match |
|---|---|---|
| 50 | 0.876 | 0.749 |
| 100 | 0.891 | 0.765 |
| 150 | 0.894 | 0.767 |

The in-run test set is easier than official BFCL and saturated early; checkpoint choice uses the official evals below.

## Official evals (same protocol as SFT v2)

`eval_general` on Modal (vLLM, official `bfcl-eval` 2026.3.23 V4 `single_turn`, handler `Qwen/Qwen3-4B-Instruct-2507-FC`, lm-eval IFEval + GSM8K 500, custom MMLU subset 570, `heldout_fresh` 264 at T=0). BFCL run-to-run noise is about ±0.7 points on the large AST splits. Table built by `eval/summarize_general.py`.

| Metric | Base | SFT v2 | GRPO ck50 | GRPO ck100 | GRPO ck150 |
|---|---|---|---|---|---|
| BFCL non-live AST | 87.90% | 87.17% | 87.75% | **88.60%** | 87.52% |
| simple py / java / js | 95.25 / 64.00 / 66.00 | 93.00 / 65.00 / 78.00 | 93.00 / 65.00 / 76.00 | 93.25 / 66.00 / 76.00 | 93.25 / 66.00 / 72.00 |
| multiple / parallel / par-mult | 93.50 / 93.00 / 90.00 | 92.50 / 91.00 / 86.50 | 93.50 / 92.00 / 87.50 | 94.50 / 92.50 / 89.00 | 95.00 / 92.50 / 85.50 |
| irrelevance (non-live) | 89.58% | 90.83% | 90.00% | 87.08% | 88.33% |
| BFCL live AST | 76.61% | 75.94% | 77.13% | **78.76%** | 78.46% |
| live simple / multiple | 78.29 / 76.64 | 77.91 / 75.59 | 78.68 / 76.73 | 82.56 / 77.87 | 82.17 / 77.68 |
| live parallel / par-mult | 62.50 / 66.67 | 81.25 / 66.67 | 75.00 / 79.17 | 75.00 / 79.17 | 75.00 / 75.00 |
| live irrelevance / relevance | 81.22 / 87.50 | 76.47 / 81.25 | 78.39 / 81.25 | 73.19 / 81.25 | 78.85 / 75.00 |
| IFEval prompt strict / loose | 83.18 / 86.32 | 81.70 / 85.03 | 81.70 / 85.40 | 81.15 / 84.66 | 81.15 / 85.58 |
| IFEval inst strict / loose | 88.61 / 90.77 | 87.41 / 89.57 | 87.41 / 89.93 | 86.93 / 89.33 | 86.93 / 89.81 |
| GSM8K flex / strict (500) | 90.8 / 82.0 | 92.2 / 89.8 | 92.6 / 90.8 | 93.0 / 90.4 | 92.8 / 91.0 |
| MMLU zero-shot subset (570) | 71.58 | 70.88 | 70.53 | 70.70 | 70.53 |
| Held-out (264) exact / partial | 0.697 / 0.857 | **0.780 / 0.900** | 0.773 / 0.895 | 0.758 / 0.884 | 0.761 / 0.891 |
| Held-out irrelevance (51) | 51/51 | 51/51 | 51/51 | 51/51 | 51/51 |

SFT v1 (not a candidate) had already been discarded: official BFCL non-live 83.98 / live 70.91 and IFEval 78.74, from over-abstention.

**Best checkpoint: GRPO step 100.** It is the only checkpoint that clearly beats the base model on official BFCL: +0.70 non-live (at the edge of ±0.7 noise) and **+2.15 live** (well outside noise). Versus SFT v2: +1.43 non-live, +2.82 live. GSM8K is a small gain; MMLU is unchanged within noise; IFEval prompt-strict is −0.55 versus SFT v2 (inside a ~1.5 SE) and −2.03 versus base (the drop is almost entirely from SFT, not GRPO). Step 150 did not improve official AST and is slightly worse on non-live; step 50 is a conservative halfway point (live +0.52 vs base, held-out almost at v2) but trails ck100 on the official suites.

Trade-off: official irrelevance is weaker at ck100 (non-live 87.08 vs base 89.58; live 73.19 vs base 81.22). Our 264-row held-out exact also slips from SFT v2's 0.780 to 0.758 (still well above base 0.697), and all 51 held-out irrelevance rows stay correct. The in-distribution held-out gain from SFT is partly given back; the official live/non-live AST gain is new.

## Cost

**HF Jobs (this real run only), rtx-pro-6000 at $2.75/h:** trainer running 7,120 s = $5.44; vLLM running 7,422 s (18:39:09–20:42:51 IST) = $5.67; **about $11.11**. If scheduling time is billed (trainer 993 s, vLLM 792 s), add about $1.36, **about $12.47**. Under the $20 cap. Earlier GPU smoke was about $0.71–1.0 on top of this. No jobs left running.

**Modal (post-eval, including three merges + ck50/ck100/ck150 `eval_general`):** metered 7.40 → 9.28, **about $1.88**, under the $3 cap. Difficulty filtering was earlier (metered 7.04 → 7.40, about $0.36). All covered by credit; billed $0. No Modal apps left running.

## Paths (private only)

- Adapters in bucket `venkatchm/halo-runs`: `grpo-hard-v1/checkpoint-{50,100,150}` (and train completions).
- Same adapters on Modal volume `halo-runs`: `/checkpoints/grpo-hard-v1/checkpoint-{50,100,150}`.
- Merged models on that volume: `/checkpoints/grpo-hard-v1-ck50-merged`, **`/checkpoints/grpo-hard-v1-ck100-merged`** (recommended), `/checkpoints/grpo-hard-v1-ck150-merged`.
- Evals: `/evals/general-grpo-ck{50,100,150}/`.
- Start model still PRIVATE `venkatchm/qwen3-4b-toolcall-sft-v2`. The GRPO merged weights were **not** uploaded to the Hub (not even privately) in this step.

## Recommendation and what remains

Submit **GRPO checkpoint-100** (merged path above) as the competition model: first time official BFCL beats the base model, general ability held near SFT v2. If a later rule penalises irrelevance heavily, compare ck50 (safer abstention, smaller official gain) before freezing.

Still to do before the 10 Dec 2026 deadline, none of it started here:

- Upload the chosen merged checkpoint to a **private** HF model repo if the submission needs a Hub id (do not make it public).
- Writeup and `submission.yaml`.
- Licence check on the training sources before any dataset or model is made public.
