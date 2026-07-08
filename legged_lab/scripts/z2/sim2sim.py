# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""MagicBot Z2 (31-DoF) AMP policy sim2sim entry.

Examples:
    python legged_lab/scripts/z2/sim2sim.py --smoke 100 --headless
    python legged_lab/scripts/z2/sim2sim.py --policy checkpoints/z2_walk/model_8100_best_reward_20260707.pt --command 1.0 0 0
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
for path in (str(REPO_ROOT), os.path.dirname(os.path.realpath(__file__))):
    if path not in sys.path:
        sys.path.insert(0, path)

from _sim2sim_core import run_entry  # noqa: E402

DEFAULT_Z2_POLICY_DIR = REPO_ROOT / "checkpoints" / "z2_walk"


def main() -> None:
    run_entry(
        robot="z2",
        default_policy_dir=DEFAULT_Z2_POLICY_DIR,
        description="MagicBot Z2 (31-DoF) AMP policy sim2sim (MuJoCo, CPU).",
    )


if __name__ == "__main__":
    main()
