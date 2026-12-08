# GRPO smoke on HF Jobs: 4 Dec 2026

- Model: SFT v2 merged, uploaded to PRIVATE `venkatchm/qwen3-4b-toolcall-sft-v2` (anonymous API returns 401) by `modal_app.py::upload_model`.
- Outputs: PRIVATE bucket `venkatchm/halo-runs` (`grpo-smoke/checkpoint-5` LoRA adapter 264 MB, `completions/*.parquet`, `log/run.log`; code in `code/`).
- GPU jobs ARE allowed on this free (non-Pro) account with prepaid credit. The only refusal was a placement one: `Bad Request: Flavor
  'rtx-pro-6000' for arch 'amd64' is not available where network group 'halo-grpo-664db5' already runs` (vLLM on l40sx1, trainer on
  rtx-pro-6000). That vLLM job was cancelled while still SCHEDULING.
- Working setup: both jobs `rtx-pro-6000` (see hf_jobs/README.md, `hf_jobs/launch_grpo.py`, `configs/grpo-qwen3-4b-toolcall-hfjobs-smoke.yaml`).
  Jobs `6b12b3185f905d98005562ea` (vLLM) and `6b12b3185f905d98005562ec` (trainer).

## Timeline (UTC)
vLLM job running 12:34:45 (model loaded, CUDA graphs, ready before the trainer started). Trainer SCHEDULING 12:33:28 to 12:39:17
(about 6 min, presumably the 45 GB image pull), running 12:39:17 to 12:44:20. Weight-sync group formed in 1 s
("NCCL weight transfer initialized"; parity probe: engine log-probs 0.000 nats from the trainer's). 5 steps in 248 s.

## Per-step metrics (128 completions = 16 prompts x 8 per step, LoRA r64, lr 2e-5, beta 0)
| Step | step_time s | reward (partial) | exact-match rate | reward_std | frac groups with zero reward std | mean completion tokens | loss | grad_norm | entropy |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 55.3 | 0.854 | 0.742 | 0.300 | 0.81 | 72 | 0.0085 | 0.045 | 0.024 |
| 2 | 42.5 | 0.870 | 0.719 | 0.241 | 0.63 | 66 | -0.0138 | 0.130 | 0.026 |
| 3 | 36.4 | 0.850 | 0.797 | 0.317 | 0.75 | 61 | -0.0006 | 0.129 | 0.046 |
| 4 | 57.5 | 0.781 | 0.586 | 0.296 | 0.50 | 72 | -0.0052 | 0.124 | 0.060 |
| 5 | 51.2 | 0.820 | 0.719 | 0.330 | 0.50 | 69 | 0.0235 | 0.145 | 0.109 |

Mean 48.6 s/step (0.021 steps/s), about 76k tokens per step including prompts (about 1.6k tokens/s), 2.6 completions/s.
No KL is logged since beta = 0. Five steps are too few for a trend: reward moves with the batch's prompts. Nothing diverged.
Entropy rising from 0.02 to 0.11 is expected right after SFT at temperature 1.0.

**Main finding:** 50 to 81% of prompt groups had identical rewards for all 8 samples (mostly all correct), which gives zero GRPO gradient.
The SFT v2 model already solves most GRPO prompts (exact match about 0.72).

## Cost
GPU minutes from job start/finish: vLLM 10.5 min, trainer 5.1 min at $2.75/h each, so about $0.71 (about $1.0 if scheduling time is billed).
The cancelled l40s job never left SCHEDULING. No HF jobs left running (`hf_jobs/jobs.py ps`).

## Estimate for a 300-step run (config since removed; the real runs are the `hfjobs-hard*` configs)
300 x about 49 s = about 4.1 h, plus about 10 min startup and 6 evals, so about 4.5 h with two rtx-pro-6000: about $25 of HF credit (timeout 5h, worst case $27.5).
Two h200 would be about $10/h (faster per step but about 2x the price; not measured).

## Recommendations before the real run
1. Filter the GRPO pool for difficulty: score each of the 3,118 prompts with SFT v2 (for example 4 to 8 samples on Modal vLLM, under $1) and keep
   prompts that are not all-correct (plus a small share of easy ones). This should raise the useful-gradient share from about 30% to more than 70%, and
   lets the run drop to about 150 steps (about $12 to 13).
2. Keep LoRA lr 2e-5, beta 0, 8 generations, temperature 1.0; watch exact-match on the test split every 50 steps and BFCL after the run.
3. Always run `python hf_jobs/jobs.py cancel-all` after the trainer finishes (the vLLM job runs until its timeout otherwise).
