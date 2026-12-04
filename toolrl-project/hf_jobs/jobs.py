#!/usr/bin/env python
"""List / cancel / tail this project's HF Jobs (label project=halo-toolrl).  python hf_jobs/jobs.py ps|cancel-all|logs <id>|inspect <id>"""
import os, sys
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
cmd = sys.argv[1] if len(sys.argv) > 1 else "ps"
if cmd == "ps":
    for j in api.list_jobs():
        print(j.id, j.status.stage, getattr(j, "flavor", ""), (j.labels or {}).get("run", ""), j.created_at)
elif cmd == "cancel-all":
    for j in api.list_jobs():
        if j.status.stage in ("RUNNING", "SCHEDULING", "PENDING") or str(j.status.stage).upper() in ("RUNNING", "SCHEDULING"):
            api.cancel_job(job_id=j.id); print("cancelled", j.id)
elif cmd == "logs":
    for l in api.fetch_job_logs(job_id=sys.argv[2]): print(l)
elif cmd == "inspect":
    print(api.inspect_job(job_id=sys.argv[2]))
