import numpy as np
import gymnasium as gym
from gymnasium import spaces
from reward_design import RewardFunction, RewardWeights, routh_hurwitz_stable


GAIN_BOUNDS = {
    "kp": (0.1, 100.0),
    "ki": (0.0, 50.0),
    "kd": (0.0, 20.0),
}

DELTA_BOUNDS = {
    "kp": 5.0,
    "ki": 2.0,
    "kd": 1.0,
}


class SecondOrderPlant:
    def __init__(self, K: float = 1.0, tau: float = 1.0, zeta: float = 0.7, dt: float = 0.01):
        self.K = K
        self.tau = tau
        self.zeta = zeta
        self.dt = dt
        self.y = 0.0
        self.y_dot = 0.0
        self.y_ddot = 0.0

    def reset(self, K=None, tau=None, zeta=None):
        self.K = K if K is not None else self.K
        self.tau = tau if tau is not None else self.tau
        self.zeta = zeta if zeta is not None else self.zeta
        self.y = 0.0
        self.y_dot = 0.0
        self.y_ddot = 0.0

    def step(self, u: float, disturbance: float = 0.0) -> tuple[float, float]:
        wn = 1.0 / self.tau
        self.y_ddot = (
            self.K * wn ** 2 * (u + disturbance)
            - 2 * self.zeta * wn * self.y_dot
            - wn ** 2 * self.y
        )
        self.y_dot += self.y_ddot * self.dt
        self.y += self.y_dot * self.dt
        noise = np.random.normal(0, 0.001)
        return self.y + noise, self.y_dot


class PIDController:
    def __init__(self, kp: float = 1.0, ki: float = 0.1, kd: float = 0.05, dt: float = 0.01):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.dt = dt
        self.integral = 0.0
        self.prev_error = 0.0
        self.u_max = 10.0

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0

    def update_gains(self, kp: float, ki: float, kd: float):
        self.kp = np.clip(kp, *GAIN_BOUNDS["kp"])
        self.ki = np.clip(ki, *GAIN_BOUNDS["ki"])
        self.kd = np.clip(kd, *GAIN_BOUNDS["kd"])

    def compute(self, error: float) -> tuple[float, float]:
        self.integral += error * self.dt
        error_dot = (error - self.prev_error) / self.dt
        u = self.kp * error + self.ki * self.integral + self.kd * error_dot

        if abs(u) >= self.u_max:
            self.integral -= error * self.dt

        u = np.clip(u, -self.u_max, self.u_max)
        self.prev_error = error
        return u, error_dot


class PIDTuningEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: dict = None):
        super().__init__()
        cfg = config or {}
        self.dt = cfg.get("dt", 0.01)
        self.episode_steps = cfg.get("episode_steps", 500)
        self.domain_randomization = cfg.get("domain_randomization", True)

        self.plant = SecondOrderPlant(dt=self.dt)
        self.pid = PIDController(dt=self.dt)
        self.reward_fn = RewardFunction(RewardWeights(**cfg.get("reward_weights", {})))

        self.action_space = spaces.Box(
            low=np.array([-DELTA_BOUNDS["kp"], -DELTA_BOUNDS["ki"], -DELTA_BOUNDS["kd"]]),
            high=np.array([DELTA_BOUNDS["kp"], DELTA_BOUNDS["ki"], DELTA_BOUNDS["kd"]]),
            dtype=np.float32,
        )

        obs_high = np.array([
            np.inf,
            np.inf,
            np.inf,
            np.inf,
            np.inf,
            np.inf,
            GAIN_BOUNDS["kp"][1],
            GAIN_BOUNDS["ki"][1],
            GAIN_BOUNDS["kd"][1],
        ], dtype=np.float32)

        self.observation_space = spaces.Box(
            low=-obs_high,
            high=obs_high,
            dtype=np.float32,
        )

        self.reference = 1.0
        self.current_step = 0
        self.integral_error = 0.0

    def _get_obs(self, error: float, error_dot: float, y: float, y_dot: float, u: float) -> np.ndarray:
        return np.array([
            error,
            error_dot,
            self.integral_error,
            y,
            y_dot,
            u,
            self.pid.kp,
            self.pid.ki,
            self.pid.kd,
        ], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.integral_error = 0.0
        self.reward_fn.reset()

        if self.domain_randomization:
            K = np.random.uniform(0.8, 1.2)
            tau = np.random.uniform(0.5, 2.0)
            zeta = np.random.uniform(0.4, 0.9)
            self.reference = np.random.choice([0.5, 1.0, 1.5, 2.0])
            self.disturbance_mag = np.random.uniform(0.0, 0.1)
        else:
            K, tau, zeta = 1.0, 1.0, 0.7
            self.reference = 1.0
            self.disturbance_mag = 0.0

        self.plant.reset(K=K, tau=tau, zeta=zeta)
        self.pid.reset()
        self.pid.update_gains(1.0, 0.1, 0.05)

        obs = self._get_obs(self.reference, 0.0, 0.0, 0.0, 0.0)
        return obs, {}

    def step(self, action: np.ndarray):
        new_kp = self.pid.kp + float(action[0])
        new_ki = self.pid.ki + float(action[1])
        new_kd = self.pid.kd + float(action[2])
        self.pid.update_gains(new_kp, new_ki, new_kd)

        disturbance = np.random.normal(0, self.disturbance_mag)
        error = self.reference - self.plant.y
        u, error_dot = self.pid.compute(error)
        y, y_dot = self.plant.step(u, disturbance)
        self.integral_error += error * self.dt

        reward, info, diverged = self.reward_fn.compute(
            error=error,
            error_dot=error_dot,
            control_effort=u,
            reference=self.reference,
            output=y,
            gains=np.array([self.pid.kp, self.pid.ki, self.pid.kd]),
        )

        self.current_step += 1
        terminated = diverged
        truncated = self.current_step >= self.episode_steps

        obs = self._get_obs(error, error_dot, y, y_dot, u)
        info["gains"] = [self.pid.kp, self.pid.ki, self.pid.kd]
        info["step"] = self.current_step

        return obs, reward, terminated, truncated, info

    def compute_metrics(self) -> dict:
        return {
            "iae": float(np.abs(self.integral_error)),
            "settling_time": None,
            "overshoot_pct": None,
        }
