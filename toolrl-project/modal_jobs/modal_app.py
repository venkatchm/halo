"""Modal jobs for the Halo tool-call entry (DRAFT, untested: needs the user's Modal account + credits).

Follows human-docs/modal.md (Halo 1.3.0): Halo's public image, whitehalo inside the container, a v2 Volume.
Our code (projects/toolrl + the GRPO wrapper) is layered onto the image's /workspace checkout.

  modal run modal_jobs/modal_app.py::prepare_data          # CPU: full data build -> volume
  modal run modal_jobs/modal_app.py::train_sft             # 1x H100: LoRA SFT, then merge
  modal run modal_jobs/modal_app.py::eval_bfcl --model-path /mnt/halo/checkpoints/sft-qwen3-4b-toolcall-merged
  modal run modal_jobs/modal_app.py::train_grpo            # 2x H100: vLLM on GPU1 + trainer on GPU0 (see TODO)

Secrets: `modal secret create huggingface-secret HF_TOKEN=hf_...` (needed for gated xLAM and Hub pushes).
Budget: Modal credit is $200/participant (guide: H100 ~$3.95/h). Set a workspace budget. Prefer 1xH100
smokes; do not leave GPUs idle. pin whitehalo==1.3.0 only (pre-releases are not supported).
"""

import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parents[1]
app = modal.App("halo-toolrl")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
ENV = {
    "PYTHONPATH": "/workspace:/workspace/projects/toolrl",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "HALO_IN_CONTAINER": "1",
}


def _with_project(img: modal.Image) -> modal.Image:
    return (img.add_local_dir(HERE / "toolrl", "/workspace/projects/toolrl/toolrl")
               .add_local_dir(HERE / "configs", "/workspace/projects/toolrl/configs")
               .add_local_dir(HERE / "eval", "/workspace/projects/toolrl/eval")
               .add_local_file(HERE / "scripts" / "online_toolcall.py",
                               "/workspace/scripts/training/grpo/online_toolcall.py"))


halo_image = _with_project(
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(ENV))
vllm_image = _with_project(
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0").entrypoint([]).env(ENV))
cpu_image = modal.Image.debian_slim(python_version="3.12").pip_install("pyyaml").add_local_dir(
    HERE / "toolrl", "/root/toolrl/toolrl").add_local_dir(HERE / "eval", "/root/toolrl/eval")

VOL = {"/mnt/halo": volume}
SECRETS = [modal.Secret.from_name("huggingface-secret")]


def _sh(cmd: str, cwd: str = "/workspace") -> None:
    print("+", cmd, flush=True)
    subprocess.run(["bash", "-lc", cmd], cwd=cwd, check=True)


@app.function(image=cpu_image, volumes=VOL, secrets=SECRETS, timeout=3600, cpu=4, memory=16384)
def prepare_data() -> None:
    _sh("mkdir -p /mnt/halo/data && python -m toolrl.build --raw-dir /mnt/halo/raw --bfcl-dir /mnt/halo/raw/bfcl "
        "--out-dir /mnt/halo/data", cwd="/root/toolrl")
    volume.commit()


@app.function(image=halo_image, gpu="H100", volumes=VOL, secrets=SECRETS, timeout=6 * 3600)
def train_sft(dataset_override: str = "") -> None:
    cfg = "projects/toolrl/configs/sft-qwen3-4b-toolcall-lora.yaml"
    extra = "--output_dir=/mnt/halo/checkpoints/sft-qwen3-4b-toolcall-lora --report_to=none"
    if dataset_override:  # e.g. a local jsonl on the volume: write a copy of the config with that dataset
        _sh(f"sed 's#^- venkatchm/halo-toolcall-sft#- {dataset_override}#' {cfg} > /tmp/sft.yaml && "
            "printf 'test_size: 0.01\\n' >> /tmp/sft.yaml")
        cfg = "/tmp/sft.yaml"
    _sh(f"halo launch sft {cfg} -- {extra}")
    _sh("halo run merge-peft-adapters --adapter_dir /mnt/halo/checkpoints/sft-qwen3-4b-toolcall-lora "
        "--output_dir /mnt/halo/checkpoints/sft-qwen3-4b-toolcall-merged")
    volume.commit()


@app.function(image=vllm_image, gpu="H100", volumes=VOL, secrets=SECRETS, timeout=3 * 3600)
def eval_bfcl(model_path: str = "Qwen/Qwen3-4B-Instruct-2507", seeds: str = "0,1,2", tag: str = "base") -> None:
    _sh(f"(vllm serve {model_path} --served-model-name policy --port 8001 --dtype auto --max-model-len 8192 "
        "> /tmp/vllm.log 2>&1 &) && for i in $(seq 1 120); do curl -sf localhost:8001/health && break; sleep 5; done")
    _sh(f"mkdir -p /mnt/halo/evals && python projects/toolrl/eval/bfcl_eval.py --bfcl-dir /mnt/halo/raw/bfcl "
        f"--endpoint http://localhost:8001/v1 --model policy --seeds {seeds} --temperature 0.7 "
        f"--out /mnt/halo/evals/bfcl-{tag}.json")
    volume.commit()


@app.function(image=halo_image, gpu="H100:2", volumes=VOL, secrets=SECRETS, timeout=8 * 3600)
def train_grpo(config: str = "projects/toolrl/configs/grpo-qwen3-4b-toolcall.yaml") -> None:
    # TODO(verify): the Halo trainer image may not ship vLLM. If `vllm` is missing here, run the server from
    # vllm_image in a second function and connect over Modal i6pn/tunnel, or use the documented HF Jobs
    # network-group recipe (human-docs/huggingface-jobs.md#online-grpo-in-a-network-group) for this stage.
    _sh("which vllm")
    _sh("(CUDA_VISIBLE_DEVICES=1 vllm serve /mnt/halo/checkpoints/sft-qwen3-4b-toolcall-merged --port 8000 "
        "--dtype auto --weight-transfer-config '{\"backend\":\"nccl\"}' --return-tokens-as-token-ids "
        "--logprobs-mode processed_logprobs --enable-prefix-caching > /tmp/vllm.log 2>&1 &) && "
        "for i in $(seq 1 120); do curl -sf localhost:8000/health && break; sleep 5; done")
    _sh(f"CUDA_VISIBLE_DEVICES=0 halo launch grpo/online-toolcall {config} --nproc 1 -- "
        "--output_dir=/mnt/halo/checkpoints/grpo-qwen3-4b-toolcall --report_to=none")
    volume.commit()
