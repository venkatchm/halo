#!/usr/bin/env python
"""Online GRPO with the toolrl ``tool_call`` reward. Lives at scripts/training/grpo/online_toolcall.py in the
private fork (method name ``grpo/online-toolcall``), with the toolrl package at toolrl-project/ (or projects/toolrl/).

    halo launch grpo/online-toolcall toolrl-project/configs/grpo-qwen3-4b-toolcall-hfjobs-hard2.yaml --nproc 1
    # or: CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online_toolcall.py <config>

Every torchrun rank runs this file, so every rank registers the term before Halo parses the config.
Pattern follows agent-docs/training-methods/async-grpo/environments/custom.md ("Register it": a wrapper that
registers, then runs the stock script's main under with_distributed_teardown).
"""

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3] if "scripts/training" in str(Path(__file__).resolve()) else Path.cwd()
for candidate in (os.environ.get("TOOLRL_PATH"), _REPO / "toolrl-project", _REPO / "projects" / "toolrl",
                  Path.cwd() / "toolrl-project", Path.cwd() / "projects" / "toolrl"):
    if candidate and Path(candidate, "toolrl").is_dir():
        sys.path.insert(0, str(candidate))
        break

from toolrl.halo_adapter import register  # noqa: E402

register()

from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from scripts.training.grpo.online import main  # noqa: E402

if __name__ == "__main__":
    with_distributed_teardown(main)()
