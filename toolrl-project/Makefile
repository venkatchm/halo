# Thin wrapper over run.sh (CPU side) plus the GPU-side commands for reference.
.PHONY: setup bfcl sample data test render selftest all sft grpo eval-base eval-sft
setup bfcl sample data test render selftest all:
	bash run.sh $@

# ---- GPU side (Modal; needs the user's Modal account, run only after acceptance) ----
sft:
	modal run modal_jobs/modal_app.py::train_sft
eval-base:
	modal run modal_jobs/modal_app.py::eval_bfcl --tag base
eval-sft:
	modal run modal_jobs/modal_app.py::eval_bfcl --model-path /mnt/halo/checkpoints/sft-qwen3-4b-toolcall-merged --tag sft
grpo:
	modal run modal_jobs/modal_app.py::train_grpo
