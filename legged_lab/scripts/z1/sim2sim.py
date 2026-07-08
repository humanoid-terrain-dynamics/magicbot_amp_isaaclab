# Copyright (c) 2025-2026, The Legged Lab / Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""MagicBot Z1 (23-DoF) AMP policy sim2sim entry.

Examples:
    python legged_lab/scripts/z1/sim2sim.py --smoke 100 --headless
    python legged_lab/scripts/z1/sim2sim.py --policy checkpoints/walk_z1_transfer_vx6/model_3200.pt --command 1.0 0 0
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

DEFAULT_Z1_POLICY_DIR = REPO_ROOT / "checkpoints" / "walk_z1_transfer_vx6"


def main() -> None:
    run_entry(
        robot="z1",
        default_policy_dir=DEFAULT_Z1_POLICY_DIR,
        description="MagicBot Z1 (23-DoF) AMP policy sim2sim (MuJoCo, CPU).",
    )


if __name__ == "__main__":
    main()
