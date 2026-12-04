#!/bin/bash
# Watch the trainer; when it leaves RUNNING/SCHEDULING, cancel every halo job (vLLM) and verify.
T=6b12b85d5f905d9800557a72; PY=/workspace/modalenv/bin/python; cd /workspace/halo-private/toolrl-project
while true; do
  S=$($PY -c "from huggingface_hub import HfApi;print(HfApi().inspect_job(job_id='$T').status.stage)" 2>/dev/null)
  echo "$(date +%H:%M) trainer=$S"
  timeout 90 $PY hf_jobs/jobs.py logs $T 2>/dev/null | grep -E "'step'|\{'loss'|reward'|eval_|Error|Traceback" | tail -2
  case "$S" in RUNNING|SCHEDULING|"") sleep 300;; *) echo "TRAINER DONE: $S"; $PY hf_jobs/jobs.py cancel-all; sleep 20; $PY hf_jobs/jobs.py ps | head -4; break;; esac
done
