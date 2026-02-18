# Reinforcement Learning Based Autonomous PID Gain Tuning in ROS2

[![ROS2](https://img.shields.io/badge/ROS2-Humble-blue)](https://docs.ros.org/en/humble/)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

## Overview

Classical PID controllers remain the dominant feedback control strategy across industrial and robotic systems. However, their performance is highly sensitive to the choice of gains (Kp, Ki, Kd), which are traditionally tuned manually or via heuristic methods such as Ziegler–Nichols. These approaches are inherently brittle: they assume linear, time-invariant plant dynamics and fail to generalize across operating conditions, payload variations, or external disturbances.

This project proposes a **model-free, continuous-action Reinforcement Learning framework** for autonomous PID gain scheduling in real-time, integrated with the **Robot Operating System 2 (ROS2)**. A Soft Actor-Critic (SAC) agent observes the closed-loop system state and outputs optimal gain adjustments online, eliminating the need for manual re-tuning.

---

## Problem Statement

- PID tuning is a manual, time-consuming process requiring domain expertise
- Fixed gains perform poorly under nonlinear dynamics and changing operating conditions
- Ziegler–Nichols and similar rule-based methods produce suboptimal performance and may cause instability
- No single set of gains guarantees robustness across the full operating envelope
- Disturbances and model uncertainty require adaptive compensation

---

## Proposed Solution

A **Soft Actor-Critic (SAC)** agent continuously observes the closed-loop system state and outputs updated PID gains in real time.

**State vector:**
```
s_t = [e(t), ė(t), ∫e(t)dt, y(t), ẏ(t), u(t)]
```

**Action space (continuous):**
```
a_t = [ΔKp, ΔKi, ΔKd] ∈ ℝ³
```
Gains are bounded via hyperbolic tangent output layers and clipped to stability regions.

**Reward function:**
```
r = -α·e² - β·u² - γ·max(0, overshoot) - δ·𝟙[unstable]
```

Where:
- `e` — tracking error
- `u` — control effort
- `overshoot` — excess beyond reference
- `α, β, γ, δ` — tunable weighting coefficients

---

## System Architecture

```
┌─────────────┐     r(t)     ┌─────────────────┐    u(t)    ┌───────┐
│  Reference  │─────────────▶│  PID Controller  │───────────▶│ Plant │
│  Generator  │              │  [Kp, Ki, Kd]   │            └───┬───┘
└─────────────┘              └────────┬─────────┘                │
                                      │                    y(t)  │
                             ┌────────▼─────────┐                │
                             │    RL Agent      │◀───────────────┘
                             │  (SAC Policy)    │
                             └────────┬─────────┘
                                      │ [ΔKp, ΔKi, ΔKd]
                                      ▼
                             ┌─────────────────┐
                             │  Gain Scheduler  │
                             │  + Safety Clip   │
                             └─────────────────┘
```

---

## ROS2 Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/reference` | `std_msgs/Float64` | Desired setpoint |
| `/state` | `std_msgs/Float64MultiArray` | Plant output and derivatives |
| `/pid_gains` | `std_msgs/Float64MultiArray` | Current [Kp, Ki, Kd] |
| `/rl_action` | `std_msgs/Float64MultiArray` | Gain delta from agent |
| `/reward` | `std_msgs/Float64` | Instantaneous reward signal |
| `/control_effort` | `std_msgs/Float64` | PID output u(t) |

---

## RL Algorithm: Soft Actor-Critic (SAC)

SAC is chosen over DDPG and PPO for its superior sample efficiency and built-in entropy regularization, which encourages exploration and prevents premature convergence to suboptimal gain schedules.

Key properties:
- Off-policy learning with experience replay
- Maximum entropy objective for robust policy optimization
- Automatic entropy coefficient tuning
- Stable training without deterministic policy collapse

---

## Performance Metrics

| Metric | Description |
|--------|-------------|
| IAE | Integral of Absolute Error |
| ISE | Integral of Squared Error |
| Settling Time | Time to reach ±2% of setpoint |
| Overshoot % | Peak deviation above reference |
| Control Effort | RMS of u(t) |

---

## Stability Constraints

Gain bounds enforced by the gain scheduler:

```
0 < Kp < 100
0 < Ki < 50
0 < Kd < 20
```

A Lyapunov-inspired penalty term is included in the reward to penalize gain combinations that produce unstable closed-loop poles. Oscillation magnitude is monitored and triggers a hard reset if divergence is detected.

---

## Comparison Baselines

- **Ziegler–Nichols (ZN)**: Classic heuristic tuning
- **Fixed Manual Gains**: Static expert-tuned values
- **SAC (proposed)**: Online adaptive tuning

---

## Ablation Studies

| Configuration | IAE | Settling Time | Overshoot |
|--------------|-----|--------------|-----------|
| SAC + stability penalty | best | best | low |
| SAC without stability penalty | mid | mid | high |
| ZN baseline | high | high | medium |

---

## Repository Structure

```
ros2_rl_pid_autotuner/
├── README.md
├── docs/
│   ├── architecture.md
│   ├── theory.md
│   └── stability_constraints.md
├── ros2_ws/
│   └── src/
│       └── rl_agent_pkg/
├── training/
│   ├── train_sac.py
│   ├── reward_design.py
│   └── environment_wrapper.py
├── configs/
│   ├── pid_params.yaml
│   └── rl_config.yaml
├── results/
│   ├── plots/
│   └── logs/
├── launch/
│   ├── rl_training.launch.py
│   └── evaluation.launch.py
└── requirements.txt
```

---

## Installation

```bash
git clone https://github.com/yourname/ros2_rl_pid_autotuner.git
cd ros2_rl_pid_autotuner
pip install -r requirements.txt

cd ros2_ws
colcon build
source install/setup.bash
```

---

## Training

```bash
python training/train_sac.py --config configs/rl_config.yaml
```

## Evaluation

```bash
ros2 launch launch/evaluation.launch.py
```

---

## Dependencies

- ROS2 Humble
- Python 3.10+
- PyTorch 2.x
- stable-baselines3
- gymnasium
- numpy, scipy, matplotlib

---

## License

MIT License. See [LICENSE](LICENSE).
