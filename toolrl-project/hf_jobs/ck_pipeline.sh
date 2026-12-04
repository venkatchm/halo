#!/bin/bash
# usage: ck_pipeline.sh N  -> wait for checkpoint-N in bucket, pull to Modal, merge, full eval (tag grpo-ckN)
N=$1; PY=/workspace/modalenv/bin/python; M=/workspace/modalenv/bin/modal; cd /workspace/halo-private/toolrl-project
until $PY -c "
from huggingface_hub import HfApi;import sys
fs=[f.path for f in HfApi().list_bucket_tree('venkatchm/halo-runs',prefix='grpo-hard-v1/checkpoint-$N',recursive=True)]
sys.exit(0 if any(p.endswith('trainer_state.json') for p in fs) else 1)" 2>/dev/null; do sleep 60; done
sleep 60; echo "$(date +%T) ck$N present"
$PY hf_jobs/pull_checkpoint.py grpo-hard-v1 checkpoint-$N 2>&1 | tail -2
$M run modal_jobs/modal_app.py::merge_adapter --adapter-dir /mnt/halo/checkpoints/grpo-hard-v1/checkpoint-$N --output-dir /mnt/halo/checkpoints/grpo-hard-v1-ck$N-merged 2>&1 | tail -2
echo "$(date +%T) merged"; $M run modal_jobs/modal_app.py::eval_general --model-path /mnt/halo/checkpoints/grpo-hard-v1-ck$N-merged --tag grpo-ck$N > /workspace/halo-private/eval-ck$N.log 2>&1
$M volume get --force halo-runs /evals/general-grpo-ck$N /workspace/halo-private/evaldl/ >/dev/null 2>&1; echo "$(date +%T) EVAL DONE ck$N"
