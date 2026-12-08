# GRPO on Hugging Face Jobs

Two jobs in one network group (Halo's documented recipe, human-docs/huggingface-jobs.md#online-grpo-in-a-network-group):
- `<run>-vllm`: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, `vllm serve venkatchm/qwen3-4b-toolcall-sft-v2 --port 8000
  --weight-transfer-config '{"backend":"nccl"}' --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching
  --max-model-len 4096`, env `VLLM_SERVER_DEV_MODE=1`, network alias `vllm`.
- `<run>-trainer`: `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, private bucket `venkatchm/halo-runs` mounted at `/outputs`;
  copies `toolrl/`, `online_toolcall.py` and the config from `/outputs/code/`, waits for `${HF_NETWORK_GROUP_PREFIX}vllm:8000/health`,
  then `halo launch grpo/online-toolcall /tmp/grpo.yaml --nproc 1 -- --vllm_server_host=${HF_NETWORK_GROUP_PREFIX}vllm --vllm_server_port=8000 --output_dir=/outputs/<run>`.
- Flavors: `rtx-pro-6000` for both ($2.75/h each). `l40sx1` (vLLM) + `rtx-pro-6000` (trainer) was refused:
  "Flavor 'rtx-pro-6000' for arch 'amd64' is not available where network group ... already runs". On RTX PRO 6000 use `attn_implementation: sdpa`.
- HF_TOKEN comes from the local environment and is passed as a job secret. The launcher cancels the vLLM job if the trainer submit fails.

```bash
export HF_TOKEN=...   # never commit
python hf_jobs/launch_grpo.py --config configs/grpo-qwen3-4b-toolcall-hfjobs-smoke.yaml --run grpo-smoke --timeout 25m   # 5-step smoke (done 4 Dec)
python hf_jobs/launch_grpo.py --config configs/grpo-qwen3-4b-toolcall-hfjobs-hard.yaml --run grpo-hard-v1 --timeout 210m   # GRPO round 1 (150 steps, from SFT v2)
python hf_jobs/launch_grpo.py --config configs/grpo-qwen3-4b-toolcall-hfjobs-hard2.yaml --run grpo-hard2 \
    --model venkatchm/qwen3-4b-toolcall-grpo-ck100 --timeout 180m                                                     # round 2 (100 steps, irrelevance pool)
python hf_jobs/jobs.py ps            # list jobs
python hf_jobs/jobs.py logs <id>     # fetch logs
python hf_jobs/jobs.py cancel-all    # ALWAYS run after the trainer finishes: the vLLM server job does not stop by itself
```
