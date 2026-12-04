#!/usr/bin/env python3
"""
Baloo MPPI Controller — Hand-Tuning Workspace
==============================================
Dedicated file for manually tuning MPPI hyperparameters to establish a clean
hand-tuned baseline against Curtis's hand-tuned RL model (lucky-silence-739).

Usage:
    # Run interactive 3D simulation with default box:
    python -m baloo_mujoco_sim.controllers.mpc.mpc_controller_handtuned

    # Run interactive 3D simulation with a specific LHS box sample (0 to 999):
    python -m baloo_mujoco_sim.controllers.mpc.mpc_controller_handtuned 0
    python -m baloo_mujoco_sim.controllers.mpc.mpc_controller_handtuned 73   # Heavy / challenging box
"""

import sys
import time
import numpy as np
import mujoco
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool
from scipy.spatial.transform import Rotation as R

from baloo_gym.envs.baloo_v9 import BalooV9
from baloo_gym.policies.open_loop_hugger import OpenLoopHuggerPolicy
from pathlib import Path
from baloo_mujoco_sim.utils.baloo_mj_api import (
    get_box_position, get_box_quat,
    set_elevator_cmd, set_joint_pressure_commands,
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
# HAND-TUNING HYPERPARAMETERS (Adjust these values to tune by hand)
# =============================================================================
# 1. Rollout Search Parameters:
N_SAMPLES     = 32        # Number of parallel candidate trajectories (K)
HORIZON       = 16        # Lookahead horizon in steps (16 * 0.05s = 0.8s)
SIGMA         = 0.20      # Exploration perturbation noise std dev (action in [-1, 1])
LAMBDA_TEMP   = 2.50      # Softmax temperature (higher = smoother, lower = aggressive)

# 2. Guidance & Prior Weights:
N_OPEN_LOOP   = 50        # Open-loop steps before handing off to MPPI
W_GUIDE       = 0.15      # Penalty for deviating from open-loop hugger primitive (c_guide)

# 3. Task Performance Weights:
W_HEIGHT      = 120.0     # Continuous upward lift slope multiplier (r_task)
R_LIFT        = 10.0      # Discrete bonus when box crosses +0.5m threshold
R_TIP         = -5.0      # Discrete penalty if box tilts > 80 degrees

# 4. System / Timing:
CTRL_TIMESTEP = 0.05      # Controller update interval (20 Hz)
N_WORKERS     = 16        # Number of parallel CPU worker processes
MAX_STEPS     = 1200      # 60s timeout at 20 Hz
# =============================================================================


# --- Box Setup ---
if HAS_LHS and len(sys.argv) > 1 and sys.argv[1].isdigit():
    lhs_samples = load_or_generate_lhs_samples(1000, seed=42)
    _idx = int(sys.argv[1])
    _x, _y, _z, _m, _xp, _r = lhs_samples[_idx]
    OBJECT_SIZE = (_x, _y, _z)
    OBJECT_MASS = _m
    OBJECT_XPOS = _xp
    OBJECT_ZROT = np.degrees(_r)
    BOX_TAG = f"box{_idx}"
    print(f"[Hand-Tuned MPPI] Using LHS box {_idx}: size=({_x:.3f},{_y:.3f},{_z:.3f}) mass={_m:.1f}kg xpos={_xp:.3f} zrot={OBJECT_ZROT:.1f}°")
else:
    OBJECT_SIZE = (0.3, 0.3, 0.8)
    OBJECT_MASS = 3.0
    OBJECT_XPOS = 0.0
    OBJECT_ZROT = 0.0
    BOX_TAG = "default"
    print("[Hand-Tuned MPPI] Using default test box: size=(0.3, 0.3, 0.8), mass=3.0kg")

_worker_model = None

def worker_init(xml_path, object_size, object_mass):
    global _worker_model
    from baloo_mujoco_sim.utils.baloo_mj_api import set_box_size, set_box_mass
    try:
        spec = mujoco.MjSpec.from_file(xml_path)
    except TypeError:
        spec = mujoco.MjSpec()
        spec.from_file(xml_path)
    if object_size is not None:
        set_box_size(spec, *object_size)
    if object_mass is not None:
        set_box_mass(spec, object_mass)
    _worker_model = spec.compile()

def box_tipped(model, data):
    quat  = get_box_quat(model, data)
    rot   = R.from_quat(np.roll(quat, -1))
    box_z = rot.apply([0, 0, 1])
    return np.degrees(np.arccos(np.clip(np.dot(box_z, [0, 0, 1]), -1, 1))) > 80

def box_lifted(model, data, threshold=0.5):
    return get_box_position(model, data)[2] > threshold

def guide_cost(action, nominal_action):
    diff = action - nominal_action
    return -W_GUIDE * np.exp(-0.5 * np.dot(diff, diff))

def task_reward(model, data, init_z=0.0):
    box_z = get_box_position(model, data)[2]
    r = W_HEIGHT * (box_z - init_z)
    if box_tipped(model, data): r += R_TIP
    if box_lifted(model, data): r += R_LIFT
    return r

def apply_normalized_action(model, data, a):
    a = np.clip(a, -1, 1)
    pressure_deltas = a[1:] * 150
    set_elevator_cmd(model, data, (a[0] + 1) / 2 * (-900))
    for side_idx, side in enumerate(['left', 'right']):
        for j in range(3):
            idx = side_idx * 6 + j * 2
            set_joint_pressure_commands(model, data, side, j, np.array([
                150 + pressure_deltas[idx],
                150 - pressure_deltas[idx],
                150 + pressure_deltas[idx + 1],
                150 - pressure_deltas[idx + 1],
            ]))

def rollout_worker(args):
    global _worker_model
    data_state, action_seq, nominal_seq, step_idx = args
    data = mujoco.MjData(_worker_model)
    mujoco.mj_setState(_worker_model, data, data_state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    init_z = get_box_position(_worker_model, data)[2]
    total_cost = 0.0
    for t in range(len(action_seq)):
        apply_normalized_action(_worker_model, data, action_seq[t])
        mujoco.mj_step(_worker_model, data)
        total_cost += guide_cost(np.clip(action_seq[t], -1, 1), nominal_seq[t])
    total_cost -= task_reward(_worker_model, data, init_z)
    return total_cost

def _compute_nominal_actions(object_size, object_mass, object_xpos, object_zrot, max_steps):
    nom_env = BalooV9(
        render_mode=None, camera_name='frontcam', ctrl_timestep=CTRL_TIMESTEP,
        randomize_initial_height=False, randomize_object_size=False,
        randomize_object_mass=False, object_size=object_size,
        object_mass=object_mass, object_xpos=object_xpos, object_zrotation=object_zrot
    )
    nom_obs, _ = nom_env.reset()
    policy = OpenLoopHuggerPolicy(N=N_OPEN_LOOP)
    actions = []
    for _ in range(max_steps):
        a, _ = policy.predict(nom_obs)
        actions.append(a.copy())
        nom_obs, _, t, tr, _ = nom_env.step(a)
    nom_env.close()
    return np.array(actions)

def run_handtuned_mpc():
    xml_path = str(baloo_mujoco_sim.XML_PATH)

    env = BalooV9(
        render_mode='human',
        camera_name='frontcam',
        ctrl_timestep=CTRL_TIMESTEP,
        render_width=800,
        render_height=600,
        randomize_initial_height=False,
        randomize_object_size=False,
        randomize_object_mass=False,
        object_size=OBJECT_SIZE,
        object_mass=OBJECT_MASS,
        object_xpos=OBJECT_XPOS,
        object_zrotation=OBJECT_ZROT,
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

    nom_policy = OpenLoopHuggerPolicy(N=N_OPEN_LOOP)

    print(f"Starting worker pool with {N_WORKERS} processes...")
    pool = Pool(N_WORKERS, initializer=worker_init, initargs=(xml_path, OBJECT_SIZE, OBJECT_MASS))

    nominal_thread_pool = ThreadPool(1)
    nominal_future = nominal_thread_pool.apply_async(
        _compute_nominal_actions,
        (OBJECT_SIZE, OBJECT_MASS, OBJECT_XPOS, OBJECT_ZROT, MAX_STEPS)
    )

    monitor = PressureMonitor()
    print("[Phase 1] Executing open-loop approach and pre-grasp...")
    step = 0
    try:
        while nom_policy.state != "LIFT" and step < MAX_STEPS:
            a, _ = nom_policy.predict(obs)
            obs, _, terminated, truncated, _ = env.step(a)
            monitor.record(env.unwrapped.model, env.unwrapped.data, phase=nom_policy.state)
            env.render()
            step += 1
            if terminated or truncated:
                break

        print(f"[Phase 2] Handing off to Hand-Tuned MPPI at step {step} (State: LIFT)...")
        nominal_actions = nominal_future.get()
        nominal_thread_pool.close()

        print(f"MPPI Configuration: K={N_SAMPLES}, H={HORIZON}, Sigma={SIGMA}, Lambda={LAMBDA_TEMP}, W_Guide={W_GUIDE}, W_Height={W_HEIGHT}")
        print("-" * 75)

        done = False
        rng = np.random.default_rng(42)
        t0 = time.time()
        initial_z = get_box_position(env.unwrapped.model, env.unwrapped.data)[2]

        with pool:
            while not done and step < MAX_STEPS:
                model = env.unwrapped.model
                data  = env.unwrapped.data

                state_size = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
                data_state = np.zeros(state_size)
                mujoco.mj_getState(model, data, data_state, mujoco.mjtState.mjSTATE_FULLPHYSICS)

                t_end      = min(step + HORIZON, len(nominal_actions))
                nom_window = nominal_actions[step:t_end]

                perturbations = rng.normal(0, SIGMA, size=(N_SAMPLES, len(nom_window), 13))
                candidates    = nom_window[None] + perturbations

                args    = [(data_state, candidates[i], nom_window, step) for i in range(N_SAMPLES)]
                costs   = np.array(pool.map(rollout_worker, args))

                weights = np.exp(-(costs - costs.min()) / LAMBDA_TEMP)
                weights /= weights.sum()
                best_action = np.sum(weights[:, None] * candidates[:, 0, :], axis=0)

                obs, reward, terminated, truncated, info = env.step(best_action)
                monitor.record(model, data, phase="MPPI")
                env.render()
                done = terminated or truncated
                step += 1

                current_z = get_box_position(model, data)[2]
                delta_z = current_z - initial_z

                if step % 5 == 0:
                    print(f"Step {step:4d} | Box z={current_z:.3f}m (Δz={delta_z:+.3f}m) | MinCost={costs.min():6.2f} | ElevCmd={best_action[0]:.2f}")

        print("-" * 75)
        final_z = get_box_position(env.unwrapped.model, env.unwrapped.data)[2]
        is_success = (final_z - initial_z) >= 0.5
        print(f"Result: {'SUCCESS (+0.5m lift reached!)' if is_success else 'FAILED'} | Final Box z={final_z:.3f}m | Total Steps={step}")
    finally:
        monitor.print_summary(controller_label=f"Hand-Tuned MPPI ({BOX_TAG})")
        hist_path = Path(__file__).resolve().parents[5] / "evaluation_results" / "handtuned_plots" / f"mppi_{BOX_TAG}_pressure_hist.png"
        monitor.save_histogram(
            hist_path,
            title=f"Chamber Pressure Distribution — Hand-Tuned MPPI ({BOX_TAG}, {OBJECT_MASS:.1f} kg)",
        )
        env.close()

if __name__ == '__main__':
    run_handtuned_mpc()
