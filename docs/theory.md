# Theoretical Foundation

## 1. PID Control

The PID controller computes a control signal u(t) as:

u(t) = Kp·e(t) + Ki·∫e(τ)dτ + Kd·ė(t)


where `e(t) = r(t) - y(t)` is the tracking error, `r(t)` is the reference, and `y(t)` is the plant output.

In discrete time with sample period T:

u[k] = Kp·e[k] + Ki·T·∑e[i] + Kd·(e[k] - e[k-1])/T


The three gains govern fundamentally different aspects of system behavior:

- **Kp** — Proportional gain: reduces steady-state error, but excessive values cause oscillation
- **Ki** — Integral gain: eliminates steady-state error, but introduces phase lag and windup risk
- **Kd** — Derivative gain: dampens oscillation and improves transient response, but amplifies noise



## 2. Classical Tuning Limitations

### Ziegler–Nichols (ZN) Method

The ZN method identifies the ultimate gain Ku and ultimate period Pu by bringing the closed-loop system to the verge of sustained oscillation, then applies empirical formulas:

Kp = 0.6·Ku
Ki = 2·Kp/Pu
Kd = Kp·Pu/8


**Limitations:**
- Requires manual open-loop or closed-loop experiments
- Produces fixed gains that do not adapt to plant changes
- Assumes linear, time-invariant (LTI) plant dynamics
- Often results in 25–50% overshoot by design
- Completely invalid for nonlinear, time-varying, or multi-modal systems

### Cohen–Coon and IMC Methods

Similarly rule-based, these methods require an accurate first-order plus dead-time (FOPDT) plant model, which is often unavailable or varies with operating conditions.



## 3. Reinforcement Learning Formulation

### 3.1 Markov Decision Process

The gain tuning problem is cast as a continuous-action Markov Decision Process (MDP):


M = (S, A, P, R, γ)


Where:
- **S ⊂ ℝ⁶** — State space
- **A ⊂ ℝ³** — Action space (gain deltas)
- **P: S × A → S** — Transition dynamics (plant + controller)
- **R: S × A → ℝ** — Reward function
- **γ ∈ [0,1)** — Discount factor (γ = 0.99)

### 3.2 State Space

s_t = [e(t), ė(t), ∫e(t)dt, y(t), ẏ(t), u(t)] ∈ ℝ⁶


The state is fully observable from standard sensor measurements and controller internals.

### 3.3 Action Space

a_t = [ΔKp, ΔKi, ΔKd] ∈ [-Δmax, Δmax]³


Actions are gain increments rather than absolute values. This formulation provides smoother gain trajectories and avoids abrupt transients.

### 3.4 Reward Function

r_t = -α·e²(t) - β·u²(t) - γ·max(0, overshoot(t)) - δ·𝟙[diverging]


| Term | Role |

 `-α·e²` | Minimize tracking error (ISE criterion) 
 `-β·u²` | Penalize excessive control effort 
 `-γ·overshoot` | Penalize overshoot above reference 
 `-δ·𝟙[diverging]` | Hard penalty for unstable behavior 

Default coefficients: α = 1.0, β = 0.01, γ = 0.5, δ = 10.0



## 4. Soft Actor-Critic (SAC)

SAC optimizes a maximum entropy objective:

J(π) = Σ_t E[(r_t + α·H(π(·|s_t)))]


Where H(π) is the policy entropy. This encourages exploration and prevents deterministic collapse.

SAC maintains:
- **Actor network** π_θ(a|s): outputs mean and log-variance of Gaussian policy
- **Twin critic networks** Q_φ₁, Q_φ₂: value estimation with clipped double-Q trick
- **Target networks** with soft update: φ_target ← τ·φ + (1-τ)·φ_target
- **Automatic entropy tuning**: adapts temperature α during training

### Update Equations

**Critic update:**
```
L(φ) = E[(Q_φ(s,a) - y)²]
y = r + γ·min(Q_φ'(s',a')) - α·log π(a'|s')
```

**Actor update:**
```
L(θ) = E[α·log π_θ(a|s) - Q_φ(s,a)]
```

**Temperature update:**
```
L(α) = E[-α·(log π(a|s) + H_target)]
```

---

## 5. Why SAC Over Alternatives


SAC's entropy maximization naturally handles the exploration-exploitation tradeoff critical for gain tuning across varied operating conditions.

---

## 6. Domain Randomization

During training, plant parameters are randomized per episode:

- Plant gain: K ~ Uniform(0.8, 1.2)
- Time constant: τ ~ Uniform(0.5, 2.0)
- Dead time: L ~ Uniform(0.0, 0.2)
- Disturbance magnitude: d ~ Uniform(-0.1, 0.1)

This forces the agent to learn a robust gain scheduling policy rather than overfitting to nominal plant dynamics.
