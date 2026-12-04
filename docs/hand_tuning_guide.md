# Baloo Controller Hand-Tuning Guide: PID & MPPI

This guide provides a complete, principled engineering workflow for manually tuning the **6-Joint Slip-Correction PID** and **Model Predictive Path Integral (MPPI)** controllers on the Baloo dual-arm soft robot.

---

## 1. Motivation: Why Hand-Tune?

In our paper benchmarking study, the trained Reinforcement Learning (RL) policy (`lucky-silence-739`) was tuned **by hand** by Curtis (adjusting reward weights, imitation decay rates, and action boundaries). However, initial baselines for PID and MPPI utilized automated **Optuna** Bayesian optimization over thousands of simulation trials.

To establish a **clean, fair, and scientifically rigorous comparison**, we provide human-engineered, hand-tuned configurations for both PID and MPPI. 

> **Preservation of Optuna Files:**  
> The original Optuna scripts (`mpc_controller.py`, `mpc_controller_optuna.py`, and `EvaluatePID_1000WithHistogramsAnd6PIDControllers.py`) are kept **100% untouched** for later automated optimization studies. All manual tuning takes place in the dedicated `*_handtuned.py` files.

---

## 2. Dedicated Hand-Tuning Files

| Controller | Dedicated Hand-Tuning File | Configuration Lines |
| :--- | :--- | :--- |
| **PID** | [`baloo-mujoco-sim/src/baloo_mujoco_sim/controllers/PID/pid_controller_handtuned.py`](file:///home/radlab/baloo-ws/baloo-mujoco-sim/src/baloo_mujoco_sim/controllers/PID/pid_controller_handtuned.py) | Lines 48–80 (`HANDTUNED_PID_PARAMS`) |
| **MPPI** | [`baloo-mujoco-sim/src/baloo_mujoco_sim/controllers/mpc/mpc_controller_handtuned.py`](file:///home/radlab/baloo-ws/baloo-mujoco-sim/src/baloo_mujoco_sim/controllers/mpc/mpc_controller_handtuned.py) | Lines 40–56 (Hyperparameter block) |

---

## 3. Systematic Hand-Tuning Methodologies

### A. 6-Joint Slip-Correction PID Controller

#### The Physical Mechanism
During the `APPROACH` and `GRASP` phases, Baloo follows an open-loop motion primitive. Once the arms grasp the box and enter the `LIFT` phase, the PID controller arms. It continuously monitors relative slip velocity between the elevator and the box:
$$v_{\text{slip}} = v_{\text{elevator}} - v_{\text{box}}$$

If the box drops or sags ($v_{\text{box}} < v_{\text{elevator}}$), the controller outputs extra pressure $\Delta P$:
$$u_{\text{squeeze}} = K_p \, v_{\text{slip}} + K_i \int v_{\text{slip}} \, dt + K_d \, \dot{v}_{\text{slip}}$$
This $\Delta P$ is **added to the antagonist chambers** and **subtracted from the agonist chambers** across the joints, tightening the bilateral hugging grip.

#### Step-by-Step Tuning Sequence:
1. **Enforce Symmetry & Group by Joint Function:**
   Do not tune 18 independent gains simultaneously. Group them into symmetrical pairs:
   * **Shoulder / Proximal (`j0`):** Provides the primary squeeze torque and arm closure.
   * **Elbow / Middle (`j1`):** Wraps around the body of the box to maximize contact surface area.
   * **Wrist / Distal (`j2`):** Tip closure. *Keep gains lower here* to avoid curling inward and levering the box out of the grasp.
2. **Step 1: Set $K_i = 0, K_d = 0$, Tune $K_p$ (Proportional Stiffness):**
   * Start with $K_p = 50$, then test $100 \to 150$.
   * *Too Low:* The box slips through the arms as soon as the elevator ascends.
   * *Too High:* The arms squeeze so violently that they pop the box out or trigger roll oscillations.
   * *Target:* Find the minimum $K_p$ that immediately arrests downward slip.
3. **Step 2: Add $K_d$ (Slip Damping):**
   * Set $K_d = 2.0 \to 5.0$.
   * $K_d$ responds to slip *acceleration*. It dampens rapid slip onsets and prevents chattering when bilateral contact is formed.
4. **Step 3: Add Small $K_i$ (Eliminate Steady Sag / Creeping):**
   * Set $K_i = 2.0 \to 10.0$.
   * If a heavy box slowly creeps downward over 2–3 seconds, $K_i$ gradually ramps up squeeze pressure to stop the steady-state sag.
5. **Step 4: Deadband `threshold`:**
   * Set `threshold = 0.03 - 0.05 m/s`. This ignores micro-vibrations so the controller does not over-squeeze when the box is firmly held.

---

### B. Model Predictive Path Integral (MPPI) Controller

#### The Physical Mechanism
MPPI simulates $K=32$ parallel candidate rollouts in MuJoCo over a lookahead horizon of $H=16$ steps ($0.8\text{s}$) by perturbing actions around the open-loop trajectory ($a_t = a_{\text{nom}, t} + \epsilon_t$). It scores each rollout using the trajectory cost:
$$S_k = \sum_{t=0}^{H-1} c_{\text{guide}}(a_t^{(k)}, a_{\text{nom}, t}) - r_{\text{task}}(s_H^{(k)})$$
and computes the executed action via a softmax importance-weighted consensus:
$$w_k = \frac{\exp\left(-\frac{S_k - \min S}{\lambda}\right)}{\sum \exp\left(-\frac{S_i - \min S}{\lambda}\right)}, \qquad a_0^* = \sum_{k=1}^K w_k \, a_0^{(k)}$$

#### Step-by-Step Tuning Sequence:
1. **Fix Computational Architecture:**
   * Keep $H = 16$ ($0.8\text{s}$ lookahead) and $K = 32$ parallel rollouts (16 CPU workers). This guarantees a responsive 20 Hz control rate.
2. **Tune $W_{\text{height}}$ (Continuous Vertical Lift Slope):**
   * This is the primary engine of MPPI.
   * Test $W_{\text{height}} = 80 \to 120 \to 160$.
   * *Too Low ($<50$):* Rollouts see no gradient within the local 0.8s window and fail to lift.
   * *Too High ($>250$):* The controller yanks the elevator up before bilateral friction is settled, tearing the arms off the box.
3. **Tune $W_{\text{guide}}$ (Nominal Prior Anchor):**
   * Test $W_{\text{guide}} = 0.10 \to 0.15 \to 0.20$.
   * *Too Low ($<0.05$):* Arms deform erratically and lose coordinated hugging posture.
   * *Too High ($>0.30$):* Controller rigidly adheres to the open-loop primitive and cannot modulate pressures for heavy boxes.
4. **Tune Exploration Noise $\Sigma$ and Softmax Temperature $\lambda$:**
   * Set $\Sigma = 0.20$. Increase to $0.25$ if more aggressive exploration is needed for off-center boxes.
   * Set $\lambda = 2.5 \to 3.5$. Higher $\lambda$ averages more rollouts to eliminate actuator chatter; lower $\lambda$ makes the controller react decisively.

---

## 4. Test Archetypes & Specific LHS Box Numbers

To avoid overfitting to one box geometry, always test your tuning across **three distinct physical archetypes** drawn from the 1,000 Latin Hypercube Sampling (LHS) dataset (`1000_lhs_samples.txt`):

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                            TESTING ARCHETYPES                               │
├─────────────────────┬──────────────────────┬────────────────────────────────┤
│ Archetype A         │ Archetype B          │ Archetype C                    │
│ Nominal Base        │ Heavy Slip Challenge │ Rotated & Offset               │
│ ~3 kg, centered     │ 7 - 9.5 kg           │ Yaw 35° - 50°, Offset > 5 cm   │
└─────────────────────┴──────────────────────┴────────────────────────────────┘
```

### Archetype A: Nominal / Base Functionality (~3 kg, centered, upright)
* **Default Box (No index passed):**
  $$\text{Mass} = 3.0\text{ kg}, \quad \text{Size} = (0.30, 0.30, 0.80)\text{ m}, \quad \text{Offset} = 0.0\text{ m}, \quad \text{Yaw} = 0.0^\circ$$
* **LHS Box 126:**
  $$\text{Mass} = 3.12\text{ kg}, \quad \text{Size} = (0.22, 0.35, 1.03)\text{ m}, \quad \text{Offset} = +0.001\text{ m}, \quad \text{Yaw} = +3.0^\circ$$
* **LHS Box 614:**
  $$\text{Mass} = 3.66\text{ kg}, \quad \text{Size} = (0.38, 0.35, 0.88)\text{ m}, \quad \text{Offset} = +0.002\text{ m}, \quad \text{Yaw} = -2.9^\circ$$
* **Goal:** Verify bilateral contact formation, clean elevator synchronization, and stable baseline lifting.

---

### Archetype B: Heavy Challenge (7.0 – 9.5 kg, slip arrest test)
* **LHS Box 419 (Pure Vertical Slip Test — Over 9 kg, Zero Rotation):**
  $$\text{Mass} = \mathbf{9.12\text{ kg}}, \quad \text{Size} = (0.23, 0.23, 0.64)\text{ m}, \quad \text{Offset} = +0.023\text{ m}, \quad \text{Yaw} = \mathbf{-0.5^\circ}$$
* **LHS Box 499 (Heavy + Tall Box):**
  $$\text{Mass} = \mathbf{9.27\text{ kg}}, \quad \text{Size} = (0.32, 0.20, 1.13)\text{ m}, \quad \text{Offset} = -0.009\text{ m}, \quad \text{Yaw} = +7.7^\circ$$
* **Goal:** Open loop fails here immediately. Verify that PID ($K_p, K_i$) or MPPI ($W_{\text{height}}$) ramps up squeeze pressure to halt the downward slide.

---

### Archetype C: Rotated & Offset (35° – 50° yaw, tipping & corner grip test)
* **LHS Box 336 (Sharp 50° Diagonal Yaw Twist):**
  $$\text{Mass} = 4.31\text{ kg}, \quad \text{Size} = (0.43, 0.27, 1.10)\text{ m}, \quad \text{Offset} = +0.028\text{ m}, \quad \text{Yaw} = \mathbf{+49.4^\circ}$$
* **LHS Box 4 (Severe Lateral Offset + 40° Yaw):**
  $$\text{Mass} = 4.94\text{ kg}, \quad \text{Size} = (0.51, 0.36, 1.01)\text{ m}, \quad \text{Offset} = \mathbf{-0.082\text{ m}}\text{ (8.2 cm off-center!)}, \quad \text{Yaw} = \mathbf{+40.6^\circ}$$
* **Goal:** Diagonal box corners present to the chest. Verify that asymmetric arm wrapping does not torque the box or cause roll tipping ($\theta_{\text{tilt}} > 80^\circ$).

---

## 5. Execution Commands & Visual Verification

### Step 1: Activate Environment
```bash
cd /home/radlab/baloo-ws
source baloo-gym/.venv/bin/activate
```

### Step 2: Interactive 3D Real-Time Simulation
Run the dedicated visualizer with either the default box or a specific LHS box index:

```bash
# --- PID Testing ---
python -m baloo_mujoco_sim.controllers.PID.pid_controller_handtuned        # Default 3kg box
python -m baloo_mujoco_sim.controllers.PID.pid_controller_handtuned 126    # Nominal LHS box
python -m baloo_mujoco_sim.controllers.PID.pid_controller_handtuned 419    # Heavy 9.1kg box
python -m baloo_mujoco_sim.controllers.PID.pid_controller_handtuned 336    # Rotated 49° box

# --- MPPI Testing ---
python -m baloo_mujoco_sim.controllers.mpc.mpc_controller_handtuned        # Default 3kg box
python -m baloo_mujoco_sim.controllers.mpc.mpc_controller_handtuned 126    # Nominal LHS box
python -m baloo_mujoco_sim.controllers.mpc.mpc_controller_handtuned 419    # Heavy 9.1kg box
python -m baloo_mujoco_sim.controllers.mpc.mpc_controller_handtuned 336    # Rotated 49° box
```

### Step 3: What to Watch For
* **In the 3D Viewer:**
  * **Grip Formation:** Check if arms enclose the box firmly during `GRAB`.
  * **Slip:** Observe if the box slides relative to the chest during `LIFT`.
  * **Tilt:** Observe if the box leans sideways ($>80^\circ$ is a tip failure).
* **In the Terminal Telemetry:**
  ```text
  Step  120 | State: LIFT     | Box z=0.742m (Δz=+0.242m) | Tilt= 3.2° | ElevCmd=-0.45
  Step  125 | State: LIFT     | Box z=0.890m (Δz=+0.390m) | Tilt= 4.1° | ElevCmd=-0.60
  Step  130 | State: LIFT     | Box z=1.002m (Δz=+0.502m) | Tilt= 4.5° | ElevCmd=-0.75
  ---------------------------------------------------------------------------
  Result: SUCCESS (+0.5m lift reached!) | Final Box z=1.002m
  ```
  * $\mathbf{\Delta z}$ must steadily climb to **$+0.500\text{ m}$**.
  * $\mathbf{Tilt}$ should stay below $20^\circ$ throughout the lift.

---

## 6. Quantitative Batch Validation (Statistical Verification)

Once your visual checks succeed on individual boxes, verify statistical generalization across a headless batch of 20 LHS trials. Add `--no_save` during tuning iterations to print results to the terminal only (forcing a fresh run without using cached `summary.json` files or writing CSVs, plots, and videos):

```bash
# Evaluate Hand-Tuned PID across 20 LHS boxes (terminal-only):
python evaluate_unified.py --controller pid --percentile p99 --condition nopert --num_trials 20 --no_save

# Evaluate Hand-Tuned MPPI across 20 LHS boxes (terminal-only):
python evaluate_unified.py --controller mppi --percentile p99 --condition nopert --num_trials 20 --no_save
```

Omit `--no_save` whenever you want to persist `trials.csv`, `summary.json`, histograms, and videos under `evaluation_results/unified/`.

The evaluator runs headlessly in parallel across CPU cores and prints an immediate scoreboard:
* **Success Rate (%)** (Goal: $>85\%$)
* **Slip Rate (%)** (Target: $<10\%$)
* **Tip Rate (%)** (Target: $<5\%$)
* **Mean Return & Mean Steps**

Once satisfied, run the full 1,000-trial weekend evaluation to generate publication data:
```bash
bash run_weekend_eval.sh
```
