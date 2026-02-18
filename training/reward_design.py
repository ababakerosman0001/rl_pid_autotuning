import numpy as np
from dataclasses import dataclass


@dataclass
class RewardWeights:
    alpha: float = 1.0
    beta: float = 0.01
    gamma: float = 0.5
    delta: float = 1.0
    divergence_penalty: float = 10.0
    oscillation_penalty: float = 0.3


class RewardFunction:
    def __init__(self, weights: RewardWeights = None):
        self.weights = weights or RewardWeights()
        self._prev_error = 0.0
        self._zero_crossing_window = []
        self._zero_crossing_window_size = 20
        self._zero_crossing_threshold = 8
        self._error_rms_window = []
        self._rms_window_size = 50
        self.E_MAX_THRESHOLD = 5.0
        self.consecutive_violations = 0
        self.T_MAX_VIOLATIONS = 20

    def reset(self):
        self._prev_error = 0.0
        self._zero_crossing_window = []
        self._error_rms_window = []
        self.consecutive_violations = 0

    def compute(
        self,
        error: float,
        error_dot: float,
        control_effort: float,
        reference: float,
        output: float,
        gains: np.ndarray,
    ) -> tuple[float, dict, bool]:
        w = self.weights
        done = False

        ise_penalty = -w.alpha * (error ** 2)

        effort_penalty = -w.beta * (control_effort ** 2)

        overshoot = output - reference if reference > 0 else reference - output
        overshoot_penalty = -w.gamma * max(0.0, overshoot)

        lyapunov_dot = 2.0 * error * error_dot
        lyapunov_penalty = -w.delta * max(0.0, lyapunov_dot)

        sign_changed = np.sign(error_dot) != np.sign(self._prev_error)
        self._zero_crossing_window.append(int(sign_changed))
        if len(self._zero_crossing_window) > self._zero_crossing_window_size:
            self._zero_crossing_window.pop(0)
        oscillation_count = sum(self._zero_crossing_window)
        oscillation_penalty = 0.0
        if oscillation_count > self._zero_crossing_threshold:
            oscillation_penalty = -w.oscillation_penalty * (
                oscillation_count - self._zero_crossing_threshold
            )

        self._error_rms_window.append(error ** 2)
        if len(self._error_rms_window) > self._rms_window_size:
            self._error_rms_window.pop(0)
        rms_error = np.sqrt(np.mean(self._error_rms_window))

        divergence_penalty = 0.0
        if rms_error > self.E_MAX_THRESHOLD:
            self.consecutive_violations += 1
        else:
            self.consecutive_violations = 0

        if self.consecutive_violations > self.T_MAX_VIOLATIONS:
            divergence_penalty = -w.divergence_penalty
            done = True

        total_reward = (
            ise_penalty
            + effort_penalty
            + overshoot_penalty
            + lyapunov_penalty
            + oscillation_penalty
            + divergence_penalty
        )

        self._prev_error = error_dot

        info = {
            "ise_penalty": ise_penalty,
            "effort_penalty": effort_penalty,
            "overshoot_penalty": overshoot_penalty,
            "lyapunov_penalty": lyapunov_penalty,
            "oscillation_penalty": oscillation_penalty,
            "divergence_penalty": divergence_penalty,
            "rms_error": rms_error,
            "oscillation_count": oscillation_count,
        }

        return total_reward, info, done


def routh_hurwitz_stable(kp: float, ki: float, kd: float, K: float = 1.0, tau: float = 1.0) -> bool:
    a0 = tau ** 2
    a1 = 2 * tau + kd * K
    a2 = 1 + kp * K
    a3 = ki * K

    if any(c <= 0 for c in [a0, a1, a2, a3]):
        return False

    return a1 * a2 > a0 * a3
