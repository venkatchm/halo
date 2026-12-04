# halo-toolrl

Data pipeline, verifiable tool-call reward and BFCL eval for a White Circle **Halo competition** entry
(`ft-hf`, Qwen3-4B-Instruct-2507: SFT warm-start, then online GRPO). Start with **[PLAN.md](PLAN.md)**.

```
toolrl/
  sources.py       download + normalise ToolACE, Hermes FC, xLAM-irrelevance, Glaive v2 (+ gated xLAM-60k opt-in)
  decontam.py      BFCL index: exact query / 13-gram & 8-gram containment / function-signature overlap
  build.py         dedup -> decontam -> hash split -> Halo SFT + GRPO jsonl, stats.json, decontam_report.json
  reward.py        <tool_call> parser + BFCL-style checker; Halo grader signature (pure Python)
  halo_adapter.py  registers `source: tool_call` on Halo's online-GRPO arm (imports halo; used in the image)
scripts/
  online_toolcall.py      wrapper -> scripts/training/grpo/online_toolcall.py in the fork (`grpo/online-toolcall`)
  check_render.py         render rows with the real Qwen3 chat template, token-length stats (CPU)
  openrouter_baselines.sh big-model reference points (paid API, needs key)
eval/bfcl_eval.py  quick BFCL v3 AST eval vs any OpenAI-compatible endpoint; --selftest; --predictions
configs/           Halo YAMLs: SFT LoRA, GRPO, GRPO smoke (adapted from the official examples)
modal_jobs/modal_app.py   Modal draft: prepare_data, train_sft(+merge), eval_bfcl, train_grpo (untested)
tests/             33 CPU tests (reward, sources, decontam, BFCL gold selftest, real-Halo adapter integration)
run.sh, Makefile   setup | bfcl | sample | data | test | render | selftest | all
```

Quick start (CPU): `bash run.sh all`, then `bash run.sh data` for the full build (`HF_TOKEN` and
`--sources ...,xlam60k` only if you want the gated xLAM-60k).
