"""
Shared per-trial chamber pressure diagnostics and histogram plotting
for one-off 3D hand-tuning runs (PID and MPPI).
"""

from pathlib import Path
from typing import List, Optional
import numpy as np

from baloo_mujoco_sim.utils.baloo_mj_api import get_joint_pressures


JOINT_SPECS = [
    ("left", 0, "Left J0"),
    ("left", 1, "Left J1"),
    ("left", 2, "Left J2"),
    ("right", 0, "Right J0"),
    ("right", 1, "Right J1"),
    ("right", 2, "Right J2"),
]

JOINT_COLORS = [
    "#4C72B0", "#DD8452", "#55A868",
    "#C44E52", "#8172B2", "#937860",
]


class PressureMonitor:
    """Records per-step chamber pressures (kPa) and summarizes saturation/histograms."""

    def __init__(self, sat_high_kpa: float = 295.0, sat_low_kpa: float = 5.0):
        """Initialize empty pressure history buffers."""
        self.sat_high_kpa = sat_high_kpa
        self.sat_low_kpa = sat_low_kpa
        self.pressures: List[np.ndarray] = []  # each entry: (6, 4) kPa
        self.phases: List[str] = []

    def record(self, model, data, phase: str = "LIFT") -> None:
        """Sample and store all 6x4 chamber pressures at the current simulation step."""
        step_p = np.stack([
            get_joint_pressures(model, data, side, j)
            for side, j, _ in JOINT_SPECS
        ])
        self.pressures.append(step_p)
        self.phases.append(phase)

    def _active_mask(self) -> np.ndarray:
        """Select active lift/control steps if present, otherwise all recorded steps."""
        phases_arr = np.asarray(self.phases)
        lift_mask = np.isin(phases_arr, ["LIFT", "MPPI"])
        return lift_mask if lift_mask.any() else np.ones(len(phases_arr), dtype=bool)

    def print_summary(self, controller_label: str = "Controller") -> None:
        """Print a per-joint pressure statistics table and inline ASCII distribution."""
        if not self.pressures:
            return

        arr = np.asarray(self.pressures)  # (T, 6, 4)
        mask = self._active_mask()
        active = arr[mask]
        phase_note = "LIFT/MPPI phase" if mask.sum() < len(arr) else "all steps"

        print(f"\n=== Chamber Pressure Summary ({controller_label}, {phase_note}: {len(active)}/{len(arr)} steps) ===")
        print(f"{'Joint':<10} | {'Min':>6} {'Mean':>6} {'P95':>6} {'Max':>6} | {'Sat% (>=295kPa)':>15} | Distribution (0..300 kPa)")
        print("-" * 86)

        bin_edges = [0, 50, 100, 150, 200, 250, 305]
        blocks = " ▁▂▃▄▅▆▇█"

        for j, (_, _, label) in enumerate(JOINT_SPECS):
            chambers = active[:, j, :]  # (T_act, 4)
            flat = chambers.ravel()
            p_min = float(flat.min())
            p_mean = float(flat.mean())
            p_p95 = float(np.percentile(flat, 95))
            p_max = float(flat.max())
            sat_pct = float((chambers.max(axis=1) >= self.sat_high_kpa).mean() * 100.0)

            counts, _ = np.histogram(np.clip(flat, 0.0, 304.9), bins=bin_edges)
            peak_c = max(int(counts.max()), 1)
            spark = "".join(blocks[min(8, round(c / peak_c * 8))] for c in counts)
            print(f"{label:<10} | {p_min:6.1f} {p_mean:6.1f} {p_p95:6.1f} {p_max:6.1f} | {sat_pct:14.1f}% | [{spark}] (bins: 50kPa)")

        print("-" * 86)

    def save_histogram(self, output_path: Path, title: str) -> Optional[Path]:
        """Save a 2x3 per-joint chamber pressure histogram PNG showing saturation."""
        if not self.pressures:
            return None

        import matplotlib
        if matplotlib.get_backend().lower() != "agg":
            try:
                matplotlib.use("Agg", force=False)
            except Exception:
                pass
        import matplotlib.pyplot as plt

        arr = np.asarray(self.pressures)  # (T, 6, 4)
        mask = self._active_mask()
        lift_arr = arr[mask]
        pre_arr = arr[~mask]

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        bins = np.linspace(0.0, 305.0, 32)
        fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
        fig.suptitle(title, fontsize=13, fontweight="bold")

        for j, (ax, (_, _, label), color) in enumerate(zip(axes.flat, JOINT_SPECS, JOINT_COLORS)):
            lift_samples = lift_arr[:, j, :].ravel()
            if len(pre_arr) > 0:
                pre_samples = pre_arr[:, j, :].ravel()
                ax.hist(pre_samples, bins=bins, color="#bbbbbb", alpha=0.55,
                        edgecolor="white", linewidth=0.3, label="Approach/Grasp")

            ax.hist(lift_samples, bins=bins, color=color, alpha=0.85,
                    edgecolor="white", linewidth=0.4, label="Lift/Active")

            p_mean = float(lift_samples.mean())
            p_p95 = float(np.percentile(lift_samples, 95))
            p_max = float(lift_samples.max())
            sat_pct = float((lift_arr[:, j, :].max(axis=1) >= self.sat_high_kpa).mean() * 100.0)

            ax.axvline(p_mean, color="black", linestyle="--", lw=1.2, label=f"Mean: {p_mean:.1f}")
            ax.axvline(p_p95, color="#1f77b4", linestyle="-.", lw=1.2, label=f"P95: {p_p95:.1f}")
            ax.axvline(300.0, color="#d62728", linestyle=":", lw=1.6, label="300 kPa limit")

            ax.set_title(label, fontsize=10, fontweight="bold")
            ax.set_xlabel("Chamber Pressure (kPa)", fontsize=8)
            ax.set_ylabel("Sample Count", fontsize=8)
            ax.set_xlim(0, 310)
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=6.5, loc="upper left")
            ax.text(
                0.98, 0.96,
                f"Max={p_max:.1f} kPa\nSat={sat_pct:.1f}%",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85),
            )

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved pressure histogram -> {output_path}")
        return output_path
