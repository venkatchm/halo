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
               .add_local_file(HERE / "scripts" / "make_general.py", "/workspace/projects/toolrl/scripts/make_general.py")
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
def train_sft(smoke: bool = False, version: str = "", config_suffix: str = "") -> None:
    """version/config_suffix e.g. `--version v2 --config-suffix -v2` -> new output paths, v1 is never overwritten."""
    _dirs()
    if version:
        cfg = f"projects/toolrl/configs/sft-qwen3-4b-toolcall-lora{config_suffix}.yaml"
        out, merged = f"/mnt/halo/checkpoints/sft-{version}-lora", f"/mnt/halo/checkpoints/sft-{version}-merged"
    elif smoke:
        cfg, out, merged = ("projects/toolrl/configs/sft-qwen3-4b-toolcall-lora-smoke.yaml",
                            "/mnt/halo/checkpoints/sft-smoke-lora", "/mnt/halo/checkpoints/sft-smoke-merged")
    else:
        cfg, out, merged = ("projects/toolrl/configs/sft-qwen3-4b-toolcall-lora.yaml",
                            "/mnt/halo/checkpoints/sft-qwen3-4b-toolcall-lora",
                            "/mnt/halo/checkpoints/sft-qwen3-4b-toolcall-merged")
    _sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv")
    _sh(f"halo launch sft {cfg} -- --output_dir={out} --report_to=none 2>&1 | tee /mnt/halo/logs/sft{'-smoke' if smoke else ''}{'-' + version if version else ''}.log;"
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


# --- general-ability + official BFCL (v4 package) eval -------------------------------------------------------
# bfcl-eval and lm-eval live in their own uv venvs inside the vLLM image so vLLM's pins are untouched.
eval_image = _with_project(
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
                              setup_dockerfile_commands=["RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python"])
    .entrypoint([])
    .run_commands("pip install uv",
                  "uv venv --python /usr/bin/python3 /opt/bfcl && uv pip install --python /opt/bfcl/bin/python bfcl-eval soundfile",
                  "uv venv --python /usr/bin/python3 /opt/lmeval && uv pip install --python /opt/lmeval/bin/python 'lm_eval[ifeval,api]'")
    .env(ENV))
BFCL_CATEGORIES = "single_turn"  # non_live + live (AST, irrelevance, relevance); multi-turn/agentic skipped


@app.function(image=eval_image, gpu="H100", volumes=VOL, secrets=SECRETS, timeout=45 * 60)
def eval_general(model_path: str = "Qwen/Qwen3-4B-Instruct-2507", tag: str = "base",
                 bfcl_model: str = "Qwen/Qwen3-4B-Instruct-2507-FC", categories: str = BFCL_CATEGORIES,
                 mmlu_per_subject: int = 10, gsm8k_n: int = 500, ifeval_n: int = 541) -> None:
    """Serve `model_path` with vLLM, run official BFCL `generate`/`evaluate` and lm-eval (MMLU/GSM8K/IFEval)."""
    _dirs()
    out = f"/mnt/halo/evals/general-{tag}"
    _sh(f"mkdir -p {out}")
    local = model_path if model_path.startswith("/") else ""
    _sh(f"(vllm serve {model_path} --served-model-name {model_path} policy --port 1053 --dtype auto --max-model-len 32768 "
        "--gpu-memory-utilization 0.9 --enable-auto-tool-choice --tool-call-parser hermes > /tmp/vllm.log 2>&1 &) && "
        "for i in $(seq 1 150); do curl -sf localhost:1053/health >/dev/null && echo READY && break; sleep 5; done; "
        "curl -sf localhost:1053/health >/dev/null || (tail -50 /tmp/vllm.log; exit 1)")
    # ---- BFCL (official package) ----
    root = f"/mnt/halo/bfcl/{tag}"
    env = f"BFCL_PROJECT_ROOT={root} LOCAL_SERVER_ENDPOINT=localhost LOCAL_SERVER_PORT=1053"
    lp = f"--local-model-path {local}" if local else ""
    _sh(f"mkdir -p {root} && cd {root} && timeout 1200 env {env} /opt/bfcl/bin/bfcl generate --model {bfcl_model} "
        f"--test-category {categories} --backend vllm --skip-server-setup {lp} --num-threads 48 --allow-overwrite "
        f"2>&1 | tail -40", check=False)
    _sh(f"cd {root} && env {env} /opt/bfcl/bin/bfcl evaluate --model {bfcl_model} --test-category {categories} "
        f"2>&1 | tail -30; ls {root}/score | head; cp -r {root}/score {out}/bfcl_score 2>/dev/null; true", check=False)
    volume.commit()
    # ---- general ability (lm-eval, chat completions against the same server) ----
    margs = (f"model={model_path},base_url=http://localhost:1053/v1/chat/completions,num_concurrent=64,"
             "max_retries=3,tokenized_requests=False")
    base = f"timeout 900 /opt/lmeval/bin/lm_eval --model local-chat-completions --model_args {margs} --apply_chat_template "
    _sh(base + f"--tasks ifeval --limit {ifeval_n} --gen_kwargs temperature=0,max_gen_toks=1280 "
        f"--output_path {out}/ifeval 2>&1 | tail -25", check=False)
    _sh(base + f"--tasks gsm8k --num_fewshot 5 --fewshot_as_multiturn --limit {gsm8k_n} --gen_kwargs temperature=0,max_gen_toks=512 "
        f"--output_path {out}/gsm8k 2>&1 | tail -25", check=False)
    # lm-eval's mmlu_generative scores ~0 with chat templates; use our own zero-shot subset + the held-out tool-call set
    _sh(f"/opt/lmeval/bin/python projects/toolrl/eval/mmlu_quick.py --model policy --per-subject {mmlu_per_subject} "
        f"--out {out}/mmlu_quick.json", check=False)
    _sh(f"python3 projects/toolrl/eval/bfcl_eval.py --jsonl /mnt/halo/data/heldout_fresh.jsonl --limit 300 "
        f"--endpoint http://localhost:1053/v1 --model policy --seeds 0 --temperature 0.0 --out {out}/heldout.json", check=False)
    volume.commit()


@app.function(image=eval_image, gpu="H100", volumes=VOL, secrets=SECRETS, timeout=20 * 60)
def eval_mmlu(model_path: str = "Qwen/Qwen3-4B-Instruct-2507", tag: str = "base", per_subject: int = 10) -> None:
    """Zero-shot MMLU subset (eval/mmlu_quick.py) against a vLLM server of `model_path`."""
    _dirs()
    _sh(f"(vllm serve {model_path} --served-model-name policy --port 1053 --dtype auto --max-model-len 8192 "
        "--gpu-memory-utilization 0.9 > /tmp/vllm.log 2>&1 &) && "
        "for i in $(seq 1 150); do curl -sf localhost:1053/health >/dev/null && echo READY && break; sleep 5; done; "
        "curl -sf localhost:1053/health >/dev/null || (tail -50 /tmp/vllm.log; exit 1)")
    _sh(f"/opt/lmeval/bin/python projects/toolrl/eval/mmlu_quick.py --model policy --per-subject {per_subject} "
        f"--out /mnt/halo/evals/mmlu-quick-{tag}.json")
    volume.commit()


@app.function(image=eval_image, gpu="H100", volumes=VOL, secrets=SECRETS, timeout=30 * 60)
def gen_general(plain: int = 600, constrained: int = 700) -> None:
    """Self-distilled general-instruction slice (scripts/make_general.py) from the BASE model -> /mnt/halo/data/general.jsonl."""
    _dirs()
    _sh("(vllm serve Qwen/Qwen3-4B-Instruct-2507 --served-model-name policy --port 1053 --dtype auto --max-model-len 8192 "
        "--gpu-memory-utilization 0.9 > /tmp/vllm.log 2>&1 &) && "
        "for i in $(seq 1 150); do curl -sf localhost:1053/health >/dev/null && echo READY && break; sleep 5; done; "
        "curl -sf localhost:1053/health >/dev/null || (tail -50 /tmp/vllm.log; exit 1)")
    _sh(f"/opt/lmeval/bin/python projects/toolrl/scripts/make_general.py --plain {plain} --constrained {constrained} --out /mnt/halo/data/general.jsonl")
    volume.commit()


@app.function(image=cpu_image, volumes=VOL, secrets=SECRETS, timeout=TIMEOUT, cpu=4, memory=8192)
def upload_model(src: str = "/mnt/halo/checkpoints/sft-v2-merged", repo: str = "venkatchm/qwen3-4b-toolcall-sft-v2") -> None:
    """Copy a merged checkpoint from the volume to a PRIVATE HF model repo (refuses if the repo is public)."""
    import os
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(repo).private:
        raise SystemExit(f"{repo} is not private: refusing to upload")
    api.upload_folder(folder_path=src, repo_id=repo, repo_type="model", ignore_patterns=["original_adapter_config/*"],
                      commit_message=f"{src.rsplit('/', 1)[-1]} (private, competition WIP)")
    info = api.model_info(repo, files_metadata=True)
    print("private:", info.private, [(s.rfilename, s.size) for s in info.siblings])


@app.function(image=eval_image, gpu="H100", volumes=VOL, secrets=SECRETS, timeout=30 * 60)
def difficulty_filter(model_path: str = "/mnt/halo/checkpoints/sft-v2-merged", n: int = 8, tag: str = "sft-v2",
                      data: str = "/mnt/halo/data/grpo_train.jsonl") -> None:
    """Sample n completions per GRPO train prompt (temp 1.0) and score them (eval/difficulty_filter.py)."""
    _dirs()
    _sh(f"(vllm serve {model_path} --served-model-name policy --port 1053 --dtype auto --max-model-len 4096 "
        "--gpu-memory-utilization 0.9 --enable-auto-tool-choice --tool-call-parser hermes > /tmp/vllm.log 2>&1 &) && "
        "for i in $(seq 1 150); do curl -sf localhost:1053/health >/dev/null && echo READY && break; sleep 5; done; "
        "curl -sf localhost:1053/health >/dev/null || (tail -50 /tmp/vllm.log; exit 1)")
    _sh(f"python3 projects/toolrl/eval/difficulty_filter.py --data {data} --n {n} "
        f"--out /mnt/halo/data/grpo_difficulty-{tag}.jsonl")
    volume.commit()


@app.function(image=halo_image, volumes=VOL, secrets=SECRETS, timeout=TIMEOUT, cpu=8, memory=49152)
def merge_adapter(adapter_dir: str, output_dir: str) -> None:
    """Merge a LoRA adapter already on the volume (e.g. a GRPO checkpoint copied from the HF bucket) into its base."""
    _sh(f"halo run merge-peft-adapters --adapter_dir {adapter_dir} --output_dir {output_dir}")
    volume.commit()


@app.function(image=halo_image, timeout=15 * 60, cpu=4, memory=16384)
def validate_grpo_config(config: str = "projects/toolrl/configs/grpo-qwen3-4b-toolcall-hfjobs-hard2.yaml") -> None:
    """CPU-only: register the tool_call term and parse a GRPO YAML exactly as the online script does (no model load)."""
    code = f"""
import sys, yaml
sys.path.insert(0, 'projects/toolrl')
from toolrl.halo_adapter import register; register()
from trl import GRPOConfig
from halo.configs.grpo_online import OnlineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.parser import HaloArgumentParser
vals = yaml.safe_load(open('{config}'))
vals['output_dir'] = '/tmp/out'; vals['report_to'] = 'none'; vals['use_cpu'] = True
args, g, m, d = HaloArgumentParser((OnlineGRPOScriptArguments, GRPOConfig, ModelArguments, ParallelismArguments)).parse_dict(vals)
print('terms:', [(t.name, getattr(t, 'mode', None), t.weight) for t in args.reward_terms] if hasattr(args, 'reward_terms') else args.rewards)
print('beta', g.beta, 'loss', g.loss_type, 'eps_high', g.epsilon_high, 'mask_trunc', g.mask_truncated_completions,
      'drop_degenerate', getattr(args, 'drop_degenerate_groups', 'n/a'), 'IS', g.vllm_importance_sampling_correction)
print('VALID')
"""
    Path("/tmp/v.py").write_text(code)
    _sh("python /tmp/v.py 2>&1 | tail -30")


@app.function(image=halo_image, gpu="H100:2", volumes=VOL, secrets=SECRETS, timeout=TIMEOUT)
def train_grpo(config: str = "toolrl-project/configs/grpo-qwen3-4b-toolcall-hfjobs-smoke.yaml",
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


@app.function(image=halo_image, gpu="H100", volumes=VOL, secrets=SECRETS, timeout=50 * 60)
def rerun_eval_test(model: str = "Qwen/Qwen3-4B-Instruct-2507", tag: str = "base", batch_size: int = 32,
                    limit: int = 0) -> None:
    """Run eval/rerun_eval.py (the submission's one-command eval) inside the Halo trainer image on one H100.
    The held-out file is placed by hand only while the dataset is private; once public the script downloads it."""
    import shutil
    from huggingface_hub import hf_hub_download

    out = Path(f"/mnt/halo/rerun/{tag}")
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "heldout.jsonl").exists():
        shutil.copyfile(hf_hub_download(DATASET_REPO, "heldout/test.jsonl", repo_type="dataset"), out / "heldout.jsonl")
    _sh(f"python projects/toolrl/eval/rerun_eval.py --model {model} --batch-size {batch_size} --out {out}"
        + (f" --limit {limit}" if limit else "") + f" 2>&1 | tee {out}/run.log")
    volume.commit()


@app.function(image=eval_image, gpu="H100", volumes=VOL, secrets=SECRETS, timeout=40 * 60)
def bfcl_repeats(model_path: str, tag: str, repeats: int = 3, download: bool = False,
                 bfcl_model: str = "Qwen/Qwen3-4B-Instruct-2507-FC", categories: str = BFCL_CATEGORIES) -> None:
    """Official bfcl-eval (single_turn) repeated `repeats` times against ONE vLLM server (same flags as eval_general).

      modal run modal_jobs/modal_app.py::bfcl_repeats --model-path Qwen/Qwen3-4B-Instruct-2507 --tag base
      modal run modal_jobs/modal_app.py::bfcl_repeats --model-path venkatchm/qwen3-4b-toolcall-grpo-v2-ck100 --tag v2-ck100 --download
    Each pass uses its own BFCL_PROJECT_ROOT (/mnt/halo/bfcl-rep/<tag>-r<i>) and prints its score CSVs.
    """
    _dirs()
    local = ""
    if download:  # bfcl --local-model-path must be a directory: pull the public Hub repo to the volume first
        local = f"/mnt/halo/checkpoints/hub-{tag}"
        _sh(f"python3 -c \"from huggingface_hub import snapshot_download; snapshot_download('{model_path}', local_dir='{local}')\"")
        model_path = local
    lp = f"--local-model-path {local}" if local else ""
    _sh(f"(vllm serve {model_path} --served-model-name {model_path} policy --port 1053 --dtype auto --max-model-len 32768 "
        "--gpu-memory-utilization 0.9 --enable-auto-tool-choice --tool-call-parser hermes > /tmp/vllm.log 2>&1 &) && "
        "for i in $(seq 1 150); do curl -sf localhost:1053/health >/dev/null && echo READY && break; sleep 5; done; "
        "curl -sf localhost:1053/health >/dev/null || (tail -50 /tmp/vllm.log; exit 1)")
    for r in range(1, repeats + 1):
        root = f"/mnt/halo/bfcl-rep/{tag}-r{r}"
        env = f"BFCL_PROJECT_ROOT={root} LOCAL_SERVER_ENDPOINT=localhost LOCAL_SERVER_PORT=1053"
        _sh(f"rm -rf {root}; mkdir -p {root} && cd {root} && timeout 1200 env {env} /opt/bfcl/bin/bfcl generate --model {bfcl_model} "
            f"--test-category {categories} --backend vllm --skip-server-setup {lp} "
            "--num-threads 48 --allow-overwrite 2>&1 | tail -3", check=False)
        _sh(f"cd {root} && env {env} /opt/bfcl/bin/bfcl evaluate --model {bfcl_model} --test-category {categories} 2>&1 | tail -5; "
            f"echo REPEAT {r}; for f in {root}/score/*/data_non_live.csv {root}/score/*/data_live.csv; do echo \"CSV $f\"; cat $f; done",
            check=False)
    volume.commit()
