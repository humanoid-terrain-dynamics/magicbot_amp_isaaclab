"""Plot joint velocity/torque logs from play.py --log_joint_tn CSV/NPZ."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def _load_log(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    path = path.resolve()
    if path.suffix == ".npz":
        d = np.load(path, allow_pickle=True)
        times = np.asarray(d["time_s"], dtype=np.float64)
        vel = np.asarray(d["joint_vel"], dtype=np.float64)
        tau = np.asarray(d["joint_tau"], dtype=np.float64)
        names = [str(x) for x in d["joint_names"].tolist()]
        return times, vel, tau, names

    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
    vel_cols = [c for c in header if c.startswith("vel__")]
    tau_cols = [c for c in header if c.startswith("tau__")]
    names = [c[len("vel__") :] for c in vel_cols]
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    times = data[:, header.index("time_s")]
    vel = data[:, [header.index(c) for c in vel_cols]]
    tau = data[:, [header.index(c) for c in tau_cols]]
    return times, vel, tau, names


def save_joint_tn_figures(
    out_dir: str | Path,
    times: np.ndarray,
    vel: np.ndarray,
    tau: np.ndarray,
    joint_names: list[str],
    *,
    tn_cols: int = 3,
    tn_dpi: int = 260,
    ts_dpi: int = 240,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(joint_names)
    cols = max(1, int(tn_cols))
    rows = int(np.ceil(n / cols))

    def _hide_unused(axes, count: int) -> None:
        for i in range(count, rows * cols):
            axes[i // cols][i % cols].axis("off")

    # TN scatter (optional)
    try:
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 8.0, rows * 5.2), squeeze=False)
        for i, jn in enumerate(joint_names):
            ax = axes[i // cols][i % cols]
            ax.scatter(vel[:, i], tau[:, i], s=7, alpha=0.45)
            ax.set_title(jn, fontsize=11)
            ax.set_xlabel("joint_vel", fontsize=10)
            ax.set_ylabel("torque", fontsize=10)
            ax.tick_params(labelsize=9)
            ax.grid(True, alpha=0.28)
        _hide_unused(axes, n)
        fig.tight_layout()
        p = out_dir / "tn_curve_all_joints.png"
        fig.savefig(p, dpi=tn_dpi)
        plt.close(fig)
        print(f"[INFO] TN curve saved: {p}")
    except Exception as e:
        print(f"[WARN] TN scatter figure failed: {e}")

    # Velocity time series
    try:
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 8.0, rows * 3.8), squeeze=False)
        for i, jn in enumerate(joint_names):
            ax = axes[i // cols][i % cols]
            ax.plot(times, vel[:, i], linewidth=1.0)
            ax.set_title(jn, fontsize=10)
            ax.set_xlabel("time [s]", fontsize=9)
            ax.set_ylabel("joint_vel [rad/s]", fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.25)
        _hide_unused(axes, n)
        fig.tight_layout()
        p = out_dir / "joint_vel_timeseries.png"
        fig.savefig(p, dpi=ts_dpi)
        plt.close(fig)
        print(f"[INFO] Joint velocity figure saved: {p}")
    except Exception as e:
        print(f"[WARN] Velocity time-series figure failed: {e}")

    # Torque time series
    try:
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 8.0, rows * 3.8), squeeze=False)
        for i, jn in enumerate(joint_names):
            ax = axes[i // cols][i % cols]
            ax.plot(times, tau[:, i], linewidth=1.0)
            ax.set_title(jn, fontsize=10)
            ax.set_xlabel("time [s]", fontsize=9)
            ax.set_ylabel("torque [Nm]", fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.25)
        _hide_unused(axes, n)
        fig.tight_layout()
        p = out_dir / "joint_tau_timeseries.png"
        fig.savefig(p, dpi=ts_dpi)
        plt.close(fig)
        print(f"[INFO] Joint torque figure saved: {p}")
    except Exception as e:
        print(f"[WARN] Torque time-series figure failed: {e}")

    # Per-joint RMS torque summary
    try:
        tau_rms = np.sqrt(np.mean(np.square(tau), axis=0))
        order = np.argsort(tau_rms)[::-1]
        sorted_names = [joint_names[i] for i in order]
        sorted_rms = tau_rms[order]

        fig_h = max(5.0, 0.26 * len(joint_names) + 2.0)
        fig, ax = plt.subplots(1, 1, figsize=(10.0, fig_h))
        y = np.arange(len(sorted_names))
        ax.barh(y, sorted_rms, alpha=0.85)
        ax.set_yticks(y)
        ax.set_yticklabels(sorted_names, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("tau_rms [Nm]", fontsize=10)
        ax.set_title("Per-joint RMS torque (sqrt(mean(tau^2)))", fontsize=11)
        ax.grid(True, axis="x", alpha=0.25)
        fig.tight_layout()
        p = out_dir / "joint_tau_rms.png"
        fig.savefig(p, dpi=ts_dpi)
        plt.close(fig)
        print(f"[INFO] Joint torque RMS figure saved: {p}")

        summary_csv = out_dir / "joint_tau_rms_summary.csv"
        with summary_csv.open("w", encoding="utf-8", newline="") as f:
            f.write("joint_name,tau_rms\n")
            for idx in order:
                f.write(f"{joint_names[idx]},{tau_rms[idx]:.10f}\n")
        print(f"[INFO] Joint torque RMS summary saved: {summary_csv}")
    except Exception as e:
        print(f"[WARN] RMS torque figure failed: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot joint TN logs from CSV or NPZ.")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to joint_tn_timeseries.csv or .npz (or directory containing them).",
    )
    parser.add_argument("--cols", type=int, default=3, help="Subplot columns.")
    parser.add_argument("--tn_dpi", type=int, default=260)
    parser.add_argument("--ts_dpi", type=int, default=240)
    args = parser.parse_args()

    inp = Path(args.input)
    if inp.is_dir():
        csv_path = inp / "joint_tn_timeseries.csv"
        if not csv_path.exists():
            npz = list(inp.glob("joint_tn_timeseries.npz"))
            if not npz:
                raise FileNotFoundError(f"No joint_tn_timeseries.csv/.npz in {inp}")
            csv_path = npz[0]
        out_dir = inp
    else:
        csv_path = inp
        out_dir = inp.parent

    times, vel, tau, names = _load_log(csv_path)
    save_joint_tn_figures(
        out_dir,
        times,
        vel,
        tau,
        names,
        tn_cols=args.cols,
        tn_dpi=args.tn_dpi,
        ts_dpi=args.ts_dpi,
    )


if __name__ == "__main__":
    main()
