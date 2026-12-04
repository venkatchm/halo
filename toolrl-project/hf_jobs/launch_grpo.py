#!/usr/bin/env python
"""Online GRPO on Hugging Face Jobs: Halo's two-job network-group recipe (human-docs/huggingface-jobs.md).

  job 1  halo:vllm-0.32.0-1.3.0   `vllm serve <model>` with the NCCL weight-transfer flags, alias `vllm`
  job 2  halo:<trainer image>      copies our toolrl package + wrapper from the private bucket, then
                                   `halo launch grpo/online-toolcall <config> --nproc 1`
Code and config are uploaded to the PRIVATE bucket (<bucket>/code/), which is mounted at /outputs in the trainer;
checkpoints go to /outputs/<run>. HF_TOKEN is read from the environment and passed as a job secret (never printed).

  python hf_jobs/launch_grpo.py --config configs/grpo-qwen3-4b-toolcall-hfjobs-smoke.yaml --run grpo-smoke
  python hf_jobs/jobs.py ps|cancel-all|logs <id>
"""
import argparse, os, time, uuid
from pathlib import Path
from huggingface_hub import HfApi, Volume

HERE = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--run", default="grpo-smoke")
ap.add_argument("--model", default="venkatchm/qwen3-4b-toolcall-sft-v2")
ap.add_argument("--bucket", default="venkatchm/halo-runs")
ap.add_argument("--vllm-flavor", default="rtx-pro-6000")  # must be co-located with the trainer flavor (l40sx1 + rtx-pro-6000 was refused)
ap.add_argument("--trainer-flavor", default="rtx-pro-6000")
ap.add_argument("--trainer-image", default="public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
ap.add_argument("--vllm-image", default="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
ap.add_argument("--timeout", default="25m")
ap.add_argument("--max-model-len", type=int, default=4096)
ap.add_argument("--extra", default="", help="extra trainer CLI overrides")
a = ap.parse_args()

tok = os.environ["HF_TOKEN"]
api = HfApi(token=tok)
api.create_bucket(a.bucket, private=True, exist_ok=True)
assert api.bucket_info(a.bucket).private, "bucket must be private"
api.batch_bucket_files(a.bucket, add=[
    (str(HERE / a.config), "code/config.yaml"),
    (str(HERE / "scripts" / "online_toolcall.py"), "code/online_toolcall.py"),
    *[(str(p), f"code/toolrl/{p.name}") for p in (HERE / "toolrl").glob("*.py")],
])
group = f"halo-grpo-{uuid.uuid4().hex[:6]}"
labels = {"project": "halo-toolrl", "run": a.run}

vllm = api.run_job(
    image=a.vllm_image, flavor=a.vllm_flavor, timeout=a.timeout, name=f"{a.run}-vllm", labels=labels,
    network_group=group, network_aliases=["vllm"], env={"VLLM_SERVER_DEV_MODE": "1"}, secrets={"HF_TOKEN": tok},
    command=["vllm", "serve", a.model, "--port", "8000", "--dtype", "auto", "--max-model-len", str(a.max_model_len),
             "--gpu-memory-utilization", "0.9", "--weight-transfer-config", '{"backend":"nccl"}',
             "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching"])
print("vllm job:", vllm.id, vllm.url)

trainer_sh = f"""set -euo pipefail
mkdir -p /workspace/projects/toolrl
cp -r /outputs/code/toolrl /workspace/projects/toolrl/
cp /outputs/code/online_toolcall.py /workspace/scripts/training/grpo/online_toolcall.py
cp /outputs/code/config.yaml /tmp/grpo.yaml
export PYTHONPATH=/workspace:/workspace/projects/toolrl
HOST="${{HF_NETWORK_GROUP_PREFIX:-}}vllm"
echo "waiting for vLLM at $HOST:8000"
python - "$HOST" <<'PY'
import sys, time, urllib.request
for i in range(240):
    try:
        urllib.request.urlopen(f"http://{{sys.argv[1]}}:8000/health", timeout=5); print("vLLM ready after", i * 5, "s"); break
    except Exception: time.sleep(5)
else: sys.exit("vLLM never became ready")
PY
cd /workspace
halo launch grpo/online-toolcall /tmp/grpo.yaml --nproc 1 -- --vllm_server_host="$HOST" --vllm_server_port=8000 \
  --output_dir=/outputs/{a.run} --report_to=none {a.extra}
"""
try:
  trainer = api.run_job(
    image=a.trainer_image, flavor=a.trainer_flavor, timeout=a.timeout, name=f"{a.run}-trainer", labels=labels,
    network_group=group, env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HALO_IN_CONTAINER": "1"},
    secrets={"HF_TOKEN": tok}, volumes=[Volume(type="bucket", source=a.bucket, mount_path="/outputs")],
    command=["bash", "-lc", trainer_sh])
except Exception:
    api.cancel_job(job_id=vllm.id)  # never leave a lone vLLM server billing
    print("trainer submit failed; cancelled vllm job", vllm.id)
    raise
print("trainer job:", trainer.id, trainer.url)
print("network group:", group)
