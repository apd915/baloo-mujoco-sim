#!/usr/bin/env python3
"""
Baloo 6-Joint Slip-Correction PID Controller — Hand-Tuning Workspace
====================================================================
Dedicated interactive visual script for manually tuning the 6-joint slip-correction
PID parameters to establish a clean hand-tuned baseline against Curtis's RL model.

Usage:
    # Run interactive 3D simulation with default box:
    python -m baloo_mujoco_sim.controllers.PID.pid_controller_handtuned

    # Run interactive 3D simulation with specific LHS box (0 to 999):
    python -m baloo_mujoco_sim.controllers.PID.pid_controller_handtuned 0
    python -m baloo_mujoco_sim.controllers.PID.pid_controller_handtuned 73   # Challenging heavy box
"""

import sys
import time
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

from baloo_gym.envs.baloo_v9 import BalooV9
from baloo_gym.policies.PIDHugger import OpenLoopHuggerPolicy
# Suppress verbose 12-line per-step pressure dump to keep terminal output clean
OpenLoopHuggerPolicy.print_pressures = lambda self, *args, **kwargs: None
from pathlib import Path
from baloo_mujoco_sim.utils.baloo_mj_api import (
    get_box_position, get_box_quat, get_box_vel,
    get_elevator_activation,
)
from baloo_mujoco_sim.utils.pressure_diagnostics import PressureMonitor
import baloo_mujoco_sim

# Optional LHS sample loader
try:
    sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[5] / 'baloo-gym' / 'paper_data' / 'perturbations'))
    from policy_eval_under_perturbations import load_or_generate_lhs_samples
    HAS_LHS = True
except ImportError:
    HAS_LHS = False


# =============================================================================
# HAND-TUNED PID PARAMETERS (Modify these gains directly to tune by hand)
# =============================================================================
# Physical role:
#   kp             - Proportional gain: immediate extra squeeze in response to slip velocity.
#   ki             - Integral gain: accumulates squeeze pressure against steady slow slip.
#   kd             - Derivative gain: dampens sudden onset / jerk of slip.
#   threshold      - Deadband (m/s): slip velocities below this do not trigger extra squeeze.
#   correction_max - Maximum allowable delta-pressure added to antagonist (kPa).
# =============================================================================

SHOULDER_PID  =  {"kp": 50.0, "ki": 0.0, "kd": 0.0}
ELBOW_PID     =  {"kp": 50.0, "ki": 0.0, "kd": 0.0}
WRIST_PID     =  {"kp": 50.0, "ki": 0.0, "kd": 0.0}
THRESHOLD     =  0.02
CORRECTION_MAX = 149.0


HANDTUNED_PID_PARAMS = {
    # ── Shoulder / Proximal Joint (J0): Main squeezing authority ──
    'left_j0': {
        'kp': SHOULDER_PID["kp"], 'ki': SHOULDER_PID["ki"], 'kd': SHOULDER_PID["kd"],
        'threshold': THRESHOLD, 'correction_max': CORRECTION_MAX,
    },
    'right_j0': {
        'kp': SHOULDER_PID["kp"], 'ki': SHOULDER_PID["ki"], 'kd': SHOULDER_PID["kd"],
        'threshold': THRESHOLD, 'correction_max': CORRECTION_MAX,
    },

    # ── Elbow / Middle Joint (J1): Contact wrapping around box ──
    'left_j1': {
        'kp': ELBOW_PID["kp"], 'ki': ELBOW_PID["ki"], 'kd': ELBOW_PID["kd"],
        'threshold': THRESHOLD, 'correction_max': CORRECTION_MAX,
    },
    'right_j1': {
        'kp': ELBOW_PID["kp"], 'ki': ELBOW_PID["ki"], 'kd': ELBOW_PID["kd"],
        'threshold': THRESHOLD, 'correction_max': CORRECTION_MAX,
    },

    # ── Wrist / Distal Joint (J2): Fine tip closure (keep lower to avoid pop-out) ──
    'left_j2': {
        'kp': WRIST_PID["kp"], 'ki': WRIST_PID["ki"], 'kd': WRIST_PID["kd"],
        'threshold': THRESHOLD, 'correction_max': CORRECTION_MAX,
    },
    'right_j2': {
        'kp': WRIST_PID["kp"], 'ki': WRIST_PID["ki"], 'kd': WRIST_PID["kd"],
        'threshold': THRESHOLD, 'correction_max': CORRECTION_MAX,
    },
}

N_OPEN_LOOP_STEPS = 50   # Steps for the open-loop trajectory phases
CTRL_TIMESTEP     = 0.05 # 20 Hz control loop
MAX_STEPS         = 1200 # 60 seconds
# =============================================================================


def _resolve_box_setup():
    """Resolve box geometry/mass from CLI index or fallback default."""
    if HAS_LHS and len(sys.argv) > 1 and sys.argv[1].isdigit():
        lhs_samples = load_or_generate_lhs_samples(1000, seed=42)
        idx = int(sys.argv[1])
        x, y, z, m, xp, r = lhs_samples[idx]
        zrot = np.degrees(r)
        print(f"[Hand-Tuned PID] Using LHS box {idx}: size=({x:.3f},{y:.3f},{z:.3f}) mass={m:.1f}kg xpos={xp:.3f} zrot={zrot:.1f}°")
        return (x, y, z), m, xp, zrot

    print("[Hand-Tuned PID] Using default test box: size=(0.3, 0.3, 0.8), mass=3.0kg")
    return (0.3, 0.3, 0.8), 3.0, 0.0, 0.0


def run_handtuned_pid():
    object_size, object_mass, object_xpos, object_zrot = _resolve_box_setup()
    env = BalooV9(
        render_mode='human',
        camera_name='frontcam',
        ctrl_timestep=CTRL_TIMESTEP,
        render_width=800,
        render_height=600,
        randomize_initial_height=False,
        randomize_object_size=False,
        randomize_object_mass=False,
        object_size=object_size,
        object_mass=object_mass,
        object_xpos=object_xpos,
        object_zrotation=object_zrot,
    )

    obs, _ = env.reset()
    env.render()
    viewer = env.unwrapped.mujoco_renderer._viewers.get('human')
    if viewer:
        viewer.cam.azimuth   = -105.0
        viewer.cam.elevation = -35.0
        viewer.cam.distance  = 3.2
        viewer.cam.lookat[0] = 0.0
        viewer.cam.lookat[1] = 0.0
        viewer.cam.lookat[2] = 0.5

    # Instantiate handtuned PID policy
    policy = OpenLoopHuggerPolicy(
        N=N_OPEN_LOOP_STEPS,
        per_joint_pid_params=HANDTUNED_PID_PARAMS
    )
    policy.restart()

    print("[Hand-Tuned PID] Active gains per joint pair:")
    for j_name, params in HANDTUNED_PID_PARAMS.items():
        print(f"  {j_name:8s} -> Kp={params['kp']:5.1f}, Ki={params['ki']:4.1f}, Kd={params['kd']:4.1f}, Deadband={params['threshold']:.3f}m/s, MaxCap={params['correction_max']:5.1f}kPa")
    print("-" * 75)

    initial_z = get_box_position(env.unwrapped.model, env.unwrapped.data)[2]
    monitor = PressureMonitor()
    box_tag = f"box{sys.argv[1]}" if (HAS_LHS and len(sys.argv) > 1 and sys.argv[1].isdigit()) else "default"
    step = 0
    done = False

    try:
        while not done and step < MAX_STEPS:
            model = env.unwrapped.model
            data  = env.unwrapped.data
            current_z = get_box_position(model, data)[2]
            
            # Policy step (1-to-1 match with Optuna PID evaluation)
            action, _ = policy.predict(obs, exact_box_z=current_z)
            obs, reward, terminated, truncated, info = env.step(action)
            monitor.record(model, data, phase=policy.state)
            env.render()
            done = terminated or truncated
            step += 1

            current_z = get_box_position(model, data)[2]
            delta_z = current_z - initial_z
            
            # Calculate current box tilt
            quat  = get_box_quat(model, data)
            rot   = R.from_quat(np.roll(quat, -1))
            box_z = rot.apply([0, 0, 1])
            tilt_deg = np.degrees(np.arccos(np.clip(np.dot(box_z, [0, 0, 1]), -1, 1)))

            if step % 5 == 0:
                pid_active = policy.slip_pid.active if hasattr(policy, 'slip_pid') else False
                print(f"Step {step:4d} | State: {policy.state:8s} | Box z={current_z:.3f}m (Δz={delta_z:+.3f}m) | Tilt={tilt_deg:4.1f}° | ElevCmd={action[0]:.2f}")

        print("-" * 75)
        final_z = get_box_position(env.unwrapped.model, env.unwrapped.data)[2]
        is_success = (final_z - initial_z) >= 0.5
        print(f"Result: {'SUCCESS (+0.5m lift reached!)' if is_success else 'FAILED'} | Final Box z={final_z:.3f}m | Total Steps={step}")
    finally:
        monitor.print_summary(controller_label=f"Hand-Tuned PID ({box_tag})")
        hist_path = Path(__file__).resolve().parents[5] / "evaluation_results" / "handtuned_plots" / f"pid_{box_tag}_pressure_hist.png"
        monitor.save_histogram(
            hist_path,
            title=f"Chamber Pressure Distribution — Hand-Tuned PID ({box_tag}, {object_mass:.1f} kg)",
        )
        env.close()

if __name__ == '__main__':
    run_handtuned_pid()
