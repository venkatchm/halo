#!/usr/bin/env python
"""Copy a GRPO checkpoint (LoRA adapter) from the private HF bucket to the box, then onto the Modal volume.
Usage: python hf_jobs/pull_checkpoint.py grpo-hard-v1 checkpoint-150  -> volume /checkpoints/grpo-hard-v1/checkpoint-150"""
import subprocess, sys
from pathlib import Path
from huggingface_hub import HfApi
run, ck = sys.argv[1], sys.argv[2]
api = HfApi(); local = Path(f"/workspace/halo-private/ckpts/{run}/{ck}")
files = [f for f in api.list_bucket_tree("venkatchm/halo-runs", prefix=f"{run}/{ck}", recursive=True)
         if getattr(f, "size", None) is not None and not f.path.endswith((".pt", "trainer_state.json"))]
api.download_bucket_files("venkatchm/halo-runs", [(f, local / Path(f.path).name) for f in files], raise_on_missing_files=True)
api.download_bucket_files("venkatchm/halo-runs", [(f"{run}/{ck}/trainer_state.json", local / "trainer_state.json")])
print(sorted(p.name for p in local.iterdir()))
subprocess.run(["/workspace/modalenv/bin/modal", "volume", "put", "--force", "halo-runs", str(local), f"/checkpoints/{run}/{ck}"], check=True)
