"""Modal jobs for the Halo tool-call entry (Halo 1.3.0, human-docs/modal.md).

Our code (toolrl/, configs/, eval/ and the GRPO wrapper) is layered onto the image's /workspace checkout at
/workspace/projects/toolrl. Data comes from the PRIVATE HF dataset venkatchm/halo-toolrl-data via the Modal
secret `huggingface-secret` (HF_TOKEN), and is written to the v2 Volume `halo-runs` under /mnt/halo/data.

  modal run modal_jobs/modal_app.py::fetch_data            # CPU: HF dataset -> /mnt/halo/data (+ smoke slices)
  modal run modal_jobs/modal_app.py::probe                 # CPU: what the trainer / vLLM images contain
  modal run modal_jobs/modal_app.py::train_sft --smoke     # 1x H100: 10-step LoRA SFT on 400 rows, then merge
  modal run modal_jobs/modal_app.py::train_sft             # 1x H100: full LoRA SFT (raise TIMEOUT first!)
  modal run modal_jobs/modal_app.py::eval_toolcall --limit 30                       # base model, heldout slice
  modal run modal_jobs/modal_app.py::eval_toolcall --model-path /mnt/halo/checkpoints/sft-smoke-merged --tag sft-smoke

Budget guard: every function is capped at TIMEOUT (30 min) so a hung job cannot burn credit. Full runs need a
deliberate bump. GRPO: the trainer image ships NO vLLM (Dockerfile: "vLLM uses a separate image"), and online
GRPO needs a vLLM server on its own GPU joined to the trainer by an NCCL weight-sync group, so `train_grpo`
refuses unless vLLM is importable; run GRPO with the HF Jobs network-group recipe
(human-docs/huggingface-jobs.md) or a two-container Modal setup instead.
"""

import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parents[1]  # toolrl-project/
TIMEOUT = 30 * 60
SFT_TIMEOUT = 150 * 60  # full SFT only (user-approved cap 2.5 h); everything else stays at 30 min
DATASET_REPO = "venkatchm/halo-toolrl-data"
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
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
                              # the vLLM image has only `python3`; Modal needs `python` to detect the version
                              setup_dockerfile_commands=["RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python"])
    .entrypoint([]).env(ENV))
cpu_image = (modal.Image.debian_slim(python_version="3.12").pip_install("pyyaml", "huggingface_hub>=0.30")
             .add_local_dir(HERE / "toolrl", "/root/toolrl/toolrl").add_local_dir(HERE / "eval", "/root/toolrl/eval"))

VOL = {"/mnt/halo": volume}
SECRETS = [modal.Secret.from_name("huggingface-secret")]


def _sh(cmd: str, cwd: str = "/workspace", check: bool = True) -> int:
    print("+", cmd, flush=True)
    return subprocess.run(["bash", "-lc", cmd], cwd=cwd, check=check).returncode


def _dirs() -> None:
    for sub in ("hf/datasets", "tmp", "checkpoints", "data", "evals", "logs"):
        Path("/mnt/halo", sub).mkdir(parents=True, exist_ok=True)


@app.function(image=cpu_image, volumes=VOL, secrets=SECRETS, timeout=TIMEOUT, cpu=2, memory=4096)
def fetch_data(smoke_rows: int = 400) -> dict:
    """Private HF dataset -> /mnt/halo/data/{sft_train,sft_val,grpo_train,grpo_val,heldout_fresh}.jsonl + smoke slices."""
    import shutil
    from huggingface_hub import snapshot_download

    _dirs()
    snap = Path(snapshot_download(DATASET_REPO, repo_type="dataset", cache_dir="/mnt/halo/hf/hub"))
    layout = {"sft_train": "sft/train.jsonl", "sft_val": "sft/test.jsonl", "grpo_train": "grpo/train.jsonl",
              "grpo_val": "grpo/test.jsonl", "heldout_fresh": "heldout/test.jsonl"}
    counts = {}
    for name, rel in layout.items():
        dst = Path(f"/mnt/halo/data/{name}.jsonl")
        shutil.copyfile(snap / rel, dst)
        counts[name] = sum(1 for _ in dst.open())
    for name in ("sft_train", "grpo_train"):
        lines = Path(f"/mnt/halo/data/{name}.jsonl").read_text().splitlines()[:smoke_rows]
        Path(f"/mnt/halo/data/{name.split('_')[0]}_smoke.jsonl").write_text("\n".join(lines) + "\n")
    volume.commit()
    print(counts)
    return counts


PROBE = ("set +e; echo '--- which'; which python python3 halo whitehalo vllm torchrun; "
         "echo '--- versions'; python -c \"import importlib.metadata as m\n"
         "for p in ['torch','transformers','trl','peft','vllm','flash_attn','flash_attn_3','whitehalo','halo',"
         "'liger_kernel','deepspeed','accelerate','datasets']:\n"
         "    try: print(p, m.version(p))\n    except Exception as e: print(p, 'MISSING')\"; "
         "echo '--- import vllm'; python -c 'import vllm; print(vllm.__version__)' 2>&1 | tail -1; "
         "echo '--- halo'; halo --help 2>&1 | head -20; ls /workspace/scripts/training/grpo | head; "
         "ls /workspace/projects/toolrl; nproc; df -h /workspace | tail -1")


@app.function(image=halo_image, volumes=VOL, timeout=TIMEOUT, cpu=2, memory=8192)
def probe_trainer() -> None:
    _sh(PROBE, check=False)


@app.function(image=vllm_image, volumes=VOL, timeout=TIMEOUT, cpu=2, memory=8192)
def probe_vllm() -> None:
    _sh(PROBE, check=False)


@app.local_entrypoint()
def probe() -> None:
    print("===== TRAINER IMAGE (halo:hopper-1.3.0) =====")
    probe_trainer.remote()
    print("===== VLLM IMAGE (halo:vllm-0.32.0-1.3.0) =====")
    probe_vllm.remote()


@app.function(image=halo_image, gpu="H100", volumes=VOL, secrets=SECRETS, timeout=SFT_TIMEOUT)
def train_sft(smoke: bool = False) -> None:
    _dirs()
    if smoke:
        cfg, out, merged = ("projects/toolrl/configs/sft-qwen3-4b-toolcall-lora-smoke.yaml",
                            "/mnt/halo/checkpoints/sft-smoke-lora", "/mnt/halo/checkpoints/sft-smoke-merged")
    else:
        cfg, out, merged = ("projects/toolrl/configs/sft-qwen3-4b-toolcall-lora.yaml",
                            "/mnt/halo/checkpoints/sft-qwen3-4b-toolcall-lora",
                            "/mnt/halo/checkpoints/sft-qwen3-4b-toolcall-merged")
    _sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv")
    _sh(f"halo launch sft {cfg} -- --output_dir={out} --report_to=none 2>&1 | tee /mnt/halo/logs/sft{'-smoke' if smoke else ''}.log;"
        " exit ${PIPESTATUS[0]}")
    volume.commit()
    adapter = sorted(Path(out).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    adapter_dir = str(adapter[-1]) if adapter else out
    _sh(f"halo run merge-peft-adapters --adapter_dir {adapter_dir} --output_dir {merged}")
    volume.commit()


@app.function(image=vllm_image, gpu="H100", volumes=VOL, secrets=SECRETS, timeout=TIMEOUT)
def eval_toolcall(model_path: str = "Qwen/Qwen3-4B-Instruct-2507", limit: int = 30, seeds: str = "0",
                  tag: str = "base", data: str = "/mnt/halo/data/heldout_fresh.jsonl") -> None:
    """Serve `model_path` with vLLM and score `limit` rows per source of a GRPO-format jsonl (default heldout)."""
    _dirs()
    _sh(f"(vllm serve {model_path} --served-model-name policy --port 8001 --dtype auto --max-model-len 8192 "
        "--gpu-memory-utilization 0.85 --enable-auto-tool-choice --tool-call-parser hermes > /tmp/vllm.log 2>&1 &) && "
        "for i in $(seq 1 120); do curl -sf localhost:8001/health >/dev/null && echo READY && break; sleep 5; done; "
        "curl -sf localhost:8001/health >/dev/null || (tail -50 /tmp/vllm.log; exit 1)")
    _sh(f"python projects/toolrl/eval/bfcl_eval.py --jsonl {data} --limit {limit} --endpoint http://localhost:8001/v1 "
        f"--model policy --seeds {seeds} --temperature 0.0 --out /mnt/halo/evals/heldout-{tag}.json")
    volume.commit()


@app.function(image=halo_image, gpu="H100:2", volumes=VOL, secrets=SECRETS, timeout=TIMEOUT)
def train_grpo(config: str = "projects/toolrl/configs/grpo-qwen3-4b-toolcall-smoke.yaml",
               model_path: str = "/mnt/halo/checkpoints/sft-qwen3-4b-toolcall-merged") -> None:
    # Needs vLLM in the SAME container as the trainer (server on GPU1, trainer on GPU0). The Halo trainer image
    # does not ship vLLM (see `probe`), so this refuses up front instead of billing two idle H100s.
    if _sh("python -c 'import vllm'", check=False) != 0:
        raise SystemExit("vLLM is not in the trainer image: run online GRPO via HF Jobs network group instead.")
    _sh(f"(CUDA_VISIBLE_DEVICES=1 vllm serve {model_path} --port 8000 "
        "--dtype auto --weight-transfer-config '{\"backend\":\"nccl\"}' --return-tokens-as-token-ids "
        "--logprobs-mode processed_logprobs --enable-prefix-caching > /tmp/vllm.log 2>&1 &) && "
        "for i in $(seq 1 120); do curl -sf localhost:8000/health && break; sleep 5; done")
    _sh(f"CUDA_VISIBLE_DEVICES=0 halo launch grpo/online-toolcall {config} --nproc 1 -- "
        "--output_dir=/mnt/halo/checkpoints/grpo-qwen3-4b-toolcall --report_to=none")
    volume.commit()
