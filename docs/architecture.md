# System Architecture

## High-Level Overview

The system consists of four major subsystems communicating over ROS2 topics:

```
┌──────────────────────────────────────────────────────────────────┐
│                        ROS2 Ecosystem                            │
│                                                                  │
│  ┌─────────────┐   /reference   ┌──────────────────────────┐    │
│  │  Reference  │───────────────▶│     PID Controller        │    │
│  │  Generator  │                │  pid_controller_pkg       │    │
│  └─────────────┘   /state  ┌───│  [Kp, Ki, Kd] → u(t)    │    │
│                             │   └────────────┬─────────────┘    │
│                             │                │ /control_effort   │
│                             │                ▼                   │
│                             │   ┌────────────────────────┐      │
│                             │   │   Plant / Simulation    │      │
│                             │   │   simulation_pkg        │      │
│                             │   │   (2nd order + noise)  │      │
│                             │   └────────────┬───────────┘      │
│                             │                │ /state            │
│  ┌─────────────────────┐    │                │                   │
│  │    RL Agent          │◀───────────────────┘                   │
│  │    rl_agent_pkg      │                                        │
│  │    SAC Policy        │───────────────▶ /pid_gains             │
│  └─────────────────────┘   /rl_action                           │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

---

## ROS2 Node Graph

### rl_agent_node

**Subscriptions:**
- `/state` — Float64MultiArray: [e, ė, ∫e, y, ẏ, u]
- `/reference` — Float64: current setpoint r(t)

**Publications:**
- `/pid_gains` — Float64MultiArray: [Kp, Ki, Kd]
- `/reward` — Float64: instantaneous reward

**Services:**
- `/reset_episode` — Trigger episode reset
- `/save_model` — Checkpoint policy weights

**Parameters:**
- `model_path` — Path to saved SAC weights
- `inference_rate` — Hz at which gains are updated
- `exploration_noise` — Enable/disable during evaluation

---

## Training Pipeline

```
┌───────────────────────────────────────────┐
│            Training Loop                   │
│                                           │
│  Episode Start                            │
│       │                                   │
│       ▼                                   │
│  Randomize plant params (domain rand.)    │
│       │                                   │
│       ▼                                   │
│  Reset environment → s₀                   │
│       │                                   │
│       ▼                                   │
│  ┌─── For each timestep t ───┐            │
│  │                           │            │
│  │  π(a_t | s_t) → gains    │            │
│  │       │                   │            │
│  │       ▼                   │            │
│  │  Apply to PID controller  │            │
│  │       │                   │            │
│  │       ▼                   │            │
│  │  Observe s_{t+1}, r_t     │            │
│  │       │                   │            │
│  │       ▼                   │            │
│  │  Store (s,a,r,s') in      │            │
│  │  replay buffer            │            │
│  │       │                   │            │
│  │       ▼                   │            │
│  │  Sample minibatch         │            │
│  │  Update Q, π, α           │            │
│  └───────────────────────────┘            │
│                                           │
│  Episode End → Log metrics                │
└───────────────────────────────────────────┘
```

---

## Network Architecture

### Actor Network (Policy)

```
Input: s ∈ ℝ⁶
  │
  ▼
Linear(6, 256) → LayerNorm → ReLU
  │
  ▼
Linear(256, 256) → LayerNorm → ReLU
  │
  ├──▶ Linear(256, 3) → μ(s)         [mean of action distribution]
  └──▶ Linear(256, 3) → log σ(s)     [log std, clamped to [-20, 2]]
         │
         ▼
    Reparameterization: a = tanh(μ + σ·ε),  ε ~ N(0,I)
```

### Critic Network (Q-function, twin)

```
Input: [s ∈ ℝ⁶, a ∈ ℝ³] → ℝ⁹
  │
  ▼
Linear(9, 256) → ReLU
  │
  ▼
Linear(256, 256) → ReLU
  │
  ▼
Linear(256, 1) → Q(s,a)
```

Two independent critics; minimum used for actor update.

---

## Gain Scheduler

Enforces hard constraints on gain values post-action:

```
Kp ← clip(Kp + ΔKp, KP_MIN, KP_MAX)
Ki ← clip(Ki + ΔKi, KI_MIN, KI_MAX)
Kd ← clip(Kd + ΔKd, KD_MIN, KD_MAX)
```

Rate limiting is applied to prevent abrupt gain jumps:

```
ΔK_effective = clip(ΔK_requested, -Δmax_per_step, Δmax_per_step)
```
