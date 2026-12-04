# Modal smoke test: 4 Dec 2026 (workspace venkatchm, Halo 1.3.0)

Total Modal spend for everything below: about $1.10 metered, all covered by credits (`modal billing summary`).

| Step | Function | Result |
|---|---|---|
| Data | `fetch_data` (CPU) | Pulled the private `venkatchm/halo-toolrl-data` via the `huggingface-secret` secret. Row counts: sft_train 14993, sft_val 418, grpo_train 3118, grpo_val 312, heldout 264. Also wrote 400-row smoke slices. |
| Image probe | `probe` (CPU) | Trainer image `halo:hopper-1.3.0`: halo 1.3.0, whitehalo 1.3.0, torch 2.11 cu130, transformers 5.24.1, trl 1.14.2, peft 0.22, flash_attn 2.8.3 + FA3, liger 0.8.4, **no vLLM**. vLLM image `halo:vllm-0.32.0-1.3.0`: vllm 0.32.0, torch 2.13, **no halo/trl/peft**. |
| SFT smoke | `train_sft --smoke` (1x H100) | 10 steps on 400 rows (1 row rejected for length). Loss 1.56 / 1.87 / 0.57 / 0.43 / 0.46 / 0.13 / 0.22 / 0.08 / 0.85 / 0.35, train_loss 0.652. **eval_loss 0.127**, eval token accuracy 0.967. Training took 12.8 s (about 1.3 s per step at about 8k tokens). LoRA merge OK. |
| Eval | `eval_toolcall --limit 30` (1x H100, vLLM) | Heldout slice (75 rows), temperature 0. **Base**: macro exact 0.711 (hermes 0.533 / toolace 0.600 / irrelevance 1.000; partial 0.802 / 0.789 / 1.000). **SFT-smoke**: macro exact 0.711 (partial 0.744 / 0.776 / 1.000; hermes format_ok 0.933). As expected, 10 steps change nothing. |
| GRPO | not run | The trainer image has no vLLM. Two Modal containers could talk only over i6pn (IPv6), and Halo 1.3.0's weight-sync rendezvous is IPv4-only (`halo/weight_sync/transport/rendezvous.py`: "IPv6 is unsupported"). So online GRPO runs on HF Jobs (network group), not Modal. |

Fixes made along the way:
- The vLLM image has only `python3`, so a `python` symlink was added, because Modal needs `python` to detect the version.
- vLLM rejects `tools=` with HTTP 400 unless it runs with `--enable-auto-tool-choice --tool-call-parser hermes`. The flags were added, and the eval script now prints the server's error body.
- Halo does not save at the end of training, so `save_steps` must land on the last step. The smoke config uses 10. **Before the full run, set `max_steps` to a multiple of `save_steps` (200), or the tail of training after the last checkpoint is lost.**

Observations for the full run:
- Halo warns that `packing: true` with `per_device_train_batch_size: 4` merges into one row of up to 4x max_length. That is fine, but count tokens per step accordingly.
- Throughput: about 14,993 rows means about 1.1k steps per epoch at this setting, roughly 25 min per epoch on 1x H100 (about $2 per epoch). The full config (2 epochs, max_length 4096, grad_accum 4) should take about 1 h, so raise TIMEOUT for that run.
