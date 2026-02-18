import numpy as np

KP_BOUNDS = (0.1, 100.0)
KI_BOUNDS = (0.0, 50.0)
KD_BOUNDS = (0.0, 20.0)

DELTA_LIMITS = {"kp": 5.0, "ki": 2.0, "kd": 1.0}


class GainScheduler:
    def __init__(self, kp: float = 1.0, ki: float = 0.1, kd: float = 0.05):
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)

    def apply_delta(self, delta: np.ndarray) -> np.ndarray:
        d_kp = float(np.clip(delta[0], -DELTA_LIMITS["kp"], DELTA_LIMITS["kp"]))
        d_ki = float(np.clip(delta[1], -DELTA_LIMITS["ki"], DELTA_LIMITS["ki"]))
        d_kd = float(np.clip(delta[2], -DELTA_LIMITS["kd"], DELTA_LIMITS["kd"]))

        self.kp = float(np.clip(self.kp + d_kp, *KP_BOUNDS))
        self.ki = float(np.clip(self.ki + d_ki, *KI_BOUNDS))
        self.kd = float(np.clip(self.kd + d_kd, *KD_BOUNDS))

        return np.array([self.kp, self.ki, self.kd], dtype=np.float32)

    def set_absolute(self, kp: float, ki: float, kd: float):
        self.kp = float(np.clip(kp, *KP_BOUNDS))
        self.ki = float(np.clip(ki, *KI_BOUNDS))
        self.kd = float(np.clip(kd, *KD_BOUNDS))

    def reset(self, kp: float = 1.0, ki: float = 0.1, kd: float = 0.05):
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)

    def as_array(self) -> np.ndarray:
        return np.array([self.kp, self.ki, self.kd], dtype=np.float32)

    def routh_hurwitz_stable(self, K: float = 1.0, tau: float = 1.0) -> bool:
        a0 = tau ** 2
        a1 = 2 * tau + self.kd * K
        a2 = 1 + self.kp * K
        a3 = self.ki * K
        if any(c <= 0 for c in [a0, a1, a2, a3]):
            return False
        return float(a1 * a2) > float(a0 * a3)
