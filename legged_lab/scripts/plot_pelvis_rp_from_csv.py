"""Plot pelvis roll/pitch angle and body-frame angular velocity from play.py logs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def _load_log(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = path.resolve()
    if path.is_dir():
        for name in ("pelvis_rp_timeseries.npz", "pelvis_rp_timeseries.csv"):
            candidate = path / name
            if candidate.is_file():
                path = candidate
                break
        else:
            raise FileNotFoundError(f"No pelvis_rp_timeseries.(npz|csv) under {path}")

    if path.suffix == ".npz":
        d = np.load(path, allow_pickle=True)
        return (
            np.asarray(d["time_s"], dtype=np.float64),
            np.asarray(d["pelvis_roll_rad"], dtype=np.float64),
            np.asarray(d["pelvis_pitch_rad"], dtype=np.float64),
            np.asarray(d["pelvis_roll_rate_rad_s"], dtype=np.float64),
            np.asarray(d["pelvis_pitch_rate_rad_s"], dtype=np.float64),
        )

    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    times = data[:, header.index("time_s")]
    roll = data[:, header.index("pelvis_roll_rad")]
    pitch = data[:, header.index("pelvis_pitch_rad")]
    roll_rate = data[:, header.index("pelvis_roll_rate_rad_s")]
    pitch_rate = data[:, header.index("pelvis_pitch_rate_rad_s")]
    return times, roll, pitch, roll_rate, pitch_rate


def save_pelvis_rp_figures(
    out_dir: str | Path,
    times: np.ndarray,
    roll: np.ndarray,
    pitch: np.ndarray,
    roll_rate: np.ndarray,
    pitch_rate: np.ndarray,
    *,
    dpi: int = 240,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.5), sharex=True)
    axes[0, 0].plot(times, roll, color="#1f77b4", lw=1.2)
    axes[0, 0].axhline(0.0, color="0.5", lw=0.8, ls="--")
    axes[0, 0].set_ylabel("roll [rad]")
    axes[0, 0].set_title("Pelvis roll angle")
    axes[0, 0].grid(True, alpha=0.28)

    axes[0, 1].plot(times, pitch, color="#ff7f0e", lw=1.2)
    axes[0, 1].axhline(0.0, color="0.5", lw=0.8, ls="--")
    axes[0, 1].set_ylabel("pitch [rad]")
    axes[0, 1].set_title("Pelvis pitch angle")
    axes[0, 1].grid(True, alpha=0.28)

    axes[1, 0].plot(times, roll_rate, color="#2ca02c", lw=1.2)
    axes[1, 0].axhline(0.0, color="0.5", lw=0.8, ls="--")
    axes[1, 0].set_ylabel("roll rate [rad/s]")
    axes[1, 0].set_xlabel("time [s]")
    axes[1, 0].set_title("Pelvis roll angular velocity (body frame)")
    axes[1, 0].grid(True, alpha=0.28)

    axes[1, 1].plot(times, pitch_rate, color="#d62728", lw=1.2)
    axes[1, 1].axhline(0.0, color="0.5", lw=0.8, ls="--")
    axes[1, 1].set_ylabel("pitch rate [rad/s]")
    axes[1, 1].set_xlabel("time [s]")
    axes[1, 1].set_title("Pelvis pitch angular velocity (body frame)")
    axes[1, 1].grid(True, alpha=0.28)

    fig.tight_layout()
    png_path = out_dir / "pelvis_rp_timeseries.png"
    fig.savefig(png_path, dpi=dpi)
    plt.close(fig)
    print(f"[INFO] Pelvis RP figure saved: {png_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=str, required=True, help="CSV/NPZ file or directory containing logs.")
    args = parser.parse_args()

    times, roll, pitch, roll_rate, pitch_rate = _load_log(Path(args.input))
    out_dir = Path(args.input).resolve()
    if out_dir.is_file():
        out_dir = out_dir.parent
    save_pelvis_rp_figures(out_dir, times, roll, pitch, roll_rate, pitch_rate)


if __name__ == "__main__":
    main()
