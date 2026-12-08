# halo-toolrl

Small model, big tool use: post-training `Qwen/Qwen3-4B-Instruct-2507` to call tools more accurately, with Halo 1.3.0.
This is the code, data pipeline, recipes and eval of a White Circle **Halo Competition** entry (track `ft-hf`):
LoRA SFT, then online GRPO with a verifiable BFCL-style tool-call reward. The submission description is
[`competition/SUBMISSION.md`](../competition/SUBMISSION.md); the manifest is [`competition/submission.yaml`](../competition/submission.yaml).

```
toolrl/            data and reward library (pure Python except halo_adapter)
  sources.py       download + normalise ToolACE, Hermes FC v1, xLAM-irrelevance (MadeAgents), Glaive FC v2
  decontam.py      BFCL index: exact query, 13-gram / 8-gram containment, function-signature overlap
  build.py         dedup -> decontam -> hash split -> Halo SFT + GRPO jsonl, stats.json, decontam_report.json
  reward.py        <tool_call> parser + BFCL-style checker; partial credit, exact, false_call, false_abstain
  halo_adapter.py  registers `source: tool_call` on Halo's online-GRPO arm (imports halo; runs in the image)
scripts/           wrapper (online_toolcall.py), SFT-v2 mix, GRPO pools (hard, hard2), function-masked irrelevance rows
eval/              rerun_eval.py (one command, HF transformers, no token), bfcl_eval.py (endpoint), general-suite helpers
configs/           Halo YAMLs actually used: SFT v1, SFT v2, GRPO round 1 (hard), GRPO round 2 (hard2), smokes
hf_jobs/           launcher for online GRPO on Hugging Face Jobs (vLLM server job + trainer job in one network group)
modal_jobs/        Modal app: data prep, SFT, merge, official BFCL / IFEval / GSM8K / MMLU evaluation
results/           per-stage result notes, train metrics, pool statistics
tests/             CPU tests (reward, sources, decontamination, BFCL gold self-test, adapter integration)
```

CPU quick start: `bash run.sh all` (setup, BFCL download, sample build, tests, gold self-test); `bash run.sh data` for the
full build. All four sources are ungated; nothing needs a token.

One-command eval (Halo training image, 1 GPU, public model and datasets, no token):

```bash
python toolrl-project/eval/rerun_eval.py --model Qwen/Qwen3-4B-Instruct-2507                      # base
python toolrl-project/eval/rerun_eval.py --model venkatchm/qwen3-4b-toolcall-grpo-v2-ck100        # trained
```

Online GRPO: `scripts/training/grpo/online_toolcall.py` (a copy of `toolrl-project/scripts/online_toolcall.py`) registers the
reward and runs Halo's stock online-GRPO `main`; launch with `halo launch grpo/online-toolcall <config> --nproc 1` against
a vLLM server, as `hf_jobs/launch_grpo.py` does.
