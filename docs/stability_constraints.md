# Stability Constraints

## 1. Gain Bounds

All PID gains are constrained within empirically validated stability regions:

```
0.1  ≤ Kp ≤ 100.0
0.0  ≤ Ki ≤ 50.0
0.0  ≤ Kd ≤ 20.0
```

These bounds are enforced at two levels:
1. **Actor output layer**: tanh activation scales raw outputs to normalized range
2. **Gain scheduler node**: hard clip applied before gains are sent to the PID controller

---

## 2. Lyapunov-Inspired Penalty

A stability penalty term is derived from a candidate Lyapunov function V(e) = e²:

```
V̇ = 2e·ė
```

If V̇ > 0 (error is growing), the system is locally diverging. The penalty term:

```
r_stability = -δ · max(0, V̇)  =  -δ · max(0, 2·e·ė)
```

is included in the reward to discourage gain combinations that destabilize the loop.

---

## 3. Divergence Detection

An online divergence detector monitors:

- Rolling RMS of tracking error over a sliding window
- If RMS error exceeds threshold `e_max` for more than `T_max` consecutive steps → episode terminated with large negative reward

```python
if rms_error > E_MAX_THRESHOLD and consecutive_violations > T_MAX:
    reward -= DIVERGENCE_PENALTY
    done = True
```

---

## 4. Rate Limiting

To prevent step discontinuities in control effort caused by large gain jumps:

```
|ΔKp| ≤ Δ_max_kp  per timestep
|ΔKi| ≤ Δ_max_ki  per timestep  
|ΔKd| ≤ Δ_max_kd  per timestep
```

Default limits: Δ_max_kp = 5.0, Δ_max_ki = 2.0, Δ_max_kd = 1.0

---

## 5. Anti-Windup

Integral windup is prevented by clamping the integral state when the control signal saturates:

```
if |u(t)| ≥ u_max:
    integral ← integral - e(t)·T   # undo last integration step
```

---

## 6. Oscillation Penalty

Excessive oscillation is detected via sign changes in error derivative:

```
if sign(ė[k]) ≠ sign(ė[k-1]):
    zero_crossing_count += 1
    
if zero_crossing_count > ZC_THRESHOLD in sliding window:
    reward -= OSCILLATION_PENALTY
```

---

## 7. Gain Stability Margin Analysis

For each gain set [Kp, Ki, Kd], the closed-loop characteristic polynomial can be evaluated analytically for a second-order plant:

```
G(s) = K / (τs + 1)²
```

Closed-loop poles under PID control lie at roots of:

```
τ²s³ + (2τ + Kd·K)s² + (1 + Kp·K)s + Ki·K = 0
```

By the Routh–Hurwitz criterion, stability requires all coefficients positive and:

```
(2τ + Kd·K)(1 + Kp·K) > τ²·Ki·K
```

This condition is evaluated at each step and violations contribute to the stability penalty.

---

## 8. Summary of Penalties


| Tracking error | ISE term in reward | α = 1.0 
| Control effort | L2 penalty on u(t) | β = 0.01 
| Overshoot | max(0, overshoot) | γ = 0.5 
| Lyapunov violation | max(0, 2eė) | δ = 1.0
| Divergence | Binary episode termination | 10.0 
| Oscillation | Zero-crossing rate | 0.3 
