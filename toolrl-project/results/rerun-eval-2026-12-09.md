# One-command eval (`eval/rerun_eval.py`) on Modal H100, 9 Dec 2026

Halo trainer image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, 1x H100, plain `transformers` (bf16, greedy, batch 32, max 1024 new tokens),
`modal_jobs/modal_app.py::rerun_eval_test`. 3,736 rows: BFCL v3 (10 single-turn categories, HF mirror) plus the 264-row held-out set.
Own checker (`toolrl.reward.score_completion`), so these are NOT the official `bfcl-eval` numbers used in `submission.yaml: result`.
Greedy decoding: one generation pass, the same scores reported for seeds 0,1,2.

| Metric | Base | v2 ck100 (submitted) |
|---|---|---|
| BFCL non-live AST (macro of 4) | 91.88 | 91.25 |
| BFCL live AST (macro of 4) | 66.51 | 74.89 |
| irrelevance | 89.58 | 88.75 |
| live irrelevance | 81.52 | 80.16 |
| held-out exact / partial | 69.32 / 85.35 | 75.76 / 88.65 |
| generation time (H100) | 25.5 min | 14.5 min |

Held-out exact agrees with the vLLM numbers in the official runs (0.697 and 0.758). The BFCL numbers do not agree: this checker puts
the live gain at +8.4 and the non-live change at -0.6, the official package at +1.1 and +0.7. We headline the official package.
Smoke form used as `run.command` (`--limit 10`, 130 rows): 1.4 min generation, about 2.1 min wall including container start, model already in the HF cache.
Cost: about $2.9 of H100 time in total (26 + 15 + 3 min at about $3.95/h, estimated from run time; Modal credit, billed $0).
