# Official BFCL V4 single-turn, 3 repeats per model (Modal H100), 9 Dec 2026

Package `bfcl-eval` 2026.3.23, `single_turn` group (3,641 prompts), handler `Qwen/Qwen3-4B-Instruct-2507-FC`, vLLM 0.32.0 (`whitecircle/halo:vllm-0.32.0-1.3.0`),
`--enable-auto-tool-choice --tool-call-parser hermes`, max-model-len 32768, `--num-threads 48`; the same categories and flags as the earlier single run
(`modal_jobs/modal_app.py::eval_general`). Job: `modal_jobs/modal_app.py::bfcl_repeats`, one vLLM server per model and three full `bfcl generate` + `bfcl evaluate`
passes against it, each in its own `BFCL_PROJECT_ROOT`. Base = `Qwen/Qwen3-4B-Instruct-2507`; submitted = the public Hub model
`venkatchm/qwen3-4b-toolcall-grpo-v2-ck100` (downloaded from the Hub, so this checks the public artifact). Raw score CSVs: `results/bfcl-official-3x/`.

What the repeats are: BFCL generates at its default temperature (about 0), so the three passes differ only through vLLM batching nondeterminism. The standard
deviations (n=3, sample sd) therefore show serving noise, not training-seed variance, and understate it. We did not train more than one seed.

Headline = mean of non-live AST and live AST (as in `submission.yaml: result`).

| Category (%) | Base: 3 runs | Base mean ± sd | Submitted (v2 ck100): 3 runs | Submitted mean ± sd | Mean change |
|---|---|---|---|---|---|
| non_live: Non-Live Overall Acc | 87.90, 87.69, 87.96 | 87.85 ± 0.14 | 88.19, 88.35, 88.21 | 88.25 ± 0.09 | +0.40 |
| non_live: AST Summary | 87.90, 87.69, 87.96 | 87.85 ± 0.14 | 88.19, 88.35, 88.21 | 88.25 ± 0.09 | +0.40 |
| non_live: Simple AST | 75.08, 74.75, 74.83 | 74.89 ± 0.17 | 77.25, 76.92, 76.83 | 77.00 ± 0.22 | +2.11 |
| non_live: Python Simple AST | 95.25, 95.25, 95.50 | 95.33 ± 0.14 | 92.75, 92.75, 92.50 | 92.67 ± 0.14 | -2.67 |
| non_live: Java Simple AST | 64.00, 63.00, 63.00 | 63.33 ± 0.58 | 65.00, 64.00, 64.00 | 64.33 ± 0.58 | +1.00 |
| non_live: JavaScript Simple AST | 66.00, 66.00, 66.00 | 66.00 ± 0.00 | 74.00, 74.00, 74.00 | 74.00 ± 0.00 | +8.00 |
| non_live: Multiple AST | 94.00, 93.50, 94.00 | 93.83 ± 0.29 | 94.00, 94.00, 94.00 | 94.00 ± 0.00 | +0.17 |
| non_live: Parallel AST | 92.50, 93.00, 93.00 | 92.83 ± 0.29 | 91.50, 92.50, 92.00 | 92.00 ± 0.50 | -0.83 |
| non_live: Parallel Multiple AST | 90.00, 89.50, 90.00 | 89.83 ± 0.29 | 90.00, 90.00, 90.00 | 90.00 ± 0.00 | +0.17 |
| non_live: Irrelevance Detection | 89.17, 89.17, 88.75 | 89.03 ± 0.24 | 89.58, 89.58, 89.58 | 89.58 ± 0.00 | +0.55 |
| live: Live Overall Acc | 76.68, 76.54, 76.54 | 76.59 ± 0.08 | 77.65, 77.65, 77.65 | 77.65 ± 0.00 | +1.06 |
| live: AST Summary | 76.68, 76.54, 76.54 | 76.59 ± 0.08 | 77.65, 77.65, 77.65 | 77.65 ± 0.00 | +1.06 |
| live: Python Simple AST | 79.46, 79.07, 79.07 | 79.20 ± 0.23 | 79.46, 79.46, 79.46 | 79.46 ± 0.00 | +0.26 |
| live: Python Multiple AST | 76.45, 76.35, 76.35 | 76.38 ± 0.06 | 77.21, 77.21, 77.21 | 77.21 ± 0.00 | +0.83 |
| live: Python Parallel AST | 62.50, 62.50, 62.50 | 62.50 ± 0.00 | 75.00, 75.00, 75.00 | 75.00 ± 0.00 | +12.50 |
| live: Python Parallel Multiple AST | 66.67, 66.67, 66.67 | 66.67 ± 0.00 | 79.17, 79.17, 79.17 | 79.17 ± 0.00 | +12.50 |
| live: Irrelevance Detection | 80.88, 80.88, 81.00 | 80.92 ± 0.07 | 79.19, 79.30, 79.30 | 79.26 ± 0.06 | -1.66 |
| live: Relevance Detection | 87.50, 87.50, 87.50 | 87.50 ± 0.00 | 81.25, 81.25, 81.25 | 81.25 ± 0.00 | -6.25 |
| HEADLINE (mean of non-live AST & live AST) | 82.29, 82.12, 82.25 | 82.22 ± 0.09 | 82.92, 83.00, 82.93 | 82.95 ± 0.04 | +0.73 |

## Headline
- Base: 82.29, 82.12, 82.25 -> **82.22 ± 0.09**. Submitted: 82.92, 83.00, 82.93 -> **82.95 ± 0.04**. Mean gain **+0.73** (earlier single run: 82.26 -> 83.14, +0.88).
- Non-live AST 87.85 -> 88.25 (+0.40; the earlier single run said +0.66). Live AST 76.59 -> 77.65 (+1.06; earlier +1.11).
- Live irrelevance **80.92 -> 79.26 (-1.66)**; non-live irrelevance 89.03 -> 89.58 (+0.55); live relevance 87.50 -> 81.25 (-6.25, which is 1 item of 16).
- Biggest category moves: JavaScript simple +8.0, live parallel +12.5 and live parallel-multiple +12.5 (these live categories have only 16 and 24 items), Python simple AST -2.67.
- Every submitted-minus-base gap in the headline and in the two AST totals is several times the 3-run sd, but a training-seed repeat would be needed to say the gain is robust.

## Cost and time
Modal H100 GPU time: about 11 min for the six valid passes (two jobs, about 5.6 min each, 3 passes per job after vLLM start), plus about 10 min lost to two failed
launches (a missing local model path; the stray jobs were stopped). About 21 GPU-minutes in total, about $1.4 at about $3.95 per H100-hour (estimated from run time; billed against Modal credit).
`run.command` (the smoke rerun, about 2 min on H100) is unchanged, so `run.hardware` / `run.minutes` stay H100 / 2.
