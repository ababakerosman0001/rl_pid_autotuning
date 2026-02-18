import os
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Float64MultiArray
from std_srvs.srv import Trigger
from rcl_interfaces.msg import SetParametersResult

from rl_agent_pkg.gain_scheduler import GainScheduler


class RLAgentNode(Node):
    def __init__(self):
        super().__init__("rl_agent_node")

        self.declare_parameter("model_path", "results/best_model/best_model.zip")
        self.declare_parameter("vec_normalize_path", "results/vec_normalize.pkl")
        self.declare_parameter("inference_rate_hz", 10.0)
        self.declare_parameter("deterministic", True)
        self.declare_parameter("initial_kp", 1.0)
        self.declare_parameter("initial_ki", 0.1)
        self.declare_parameter("initial_kd", 0.05)
        self.declare_parameter("enabled", True)

        self._deterministic = self.get_parameter("deterministic").value
        self._enabled = self.get_parameter("enabled").value

        kp0 = self.get_parameter("initial_kp").value
        ki0 = self.get_parameter("initial_ki").value
        kd0 = self.get_parameter("initial_kd").value
        self._scheduler = GainScheduler(kp0, ki0, kd0)

        self._state = np.zeros(9, dtype=np.float32)
        self._model = None
        self._vec_normalize = None

        model_path = self.get_parameter("model_path").value
        vec_path = self.get_parameter("vec_normalize_path").value
        self._load_model(model_path, vec_path)

        self._sub_state = self.create_subscription(
            Float64MultiArray, "/state", self._cb_state, 10
        )

        self._pub_gains = self.create_publisher(Float64MultiArray, "/pid_gains", 10)
        self._pub_action = self.create_publisher(Float64MultiArray, "/rl_action", 10)
        self._pub_reward = self.create_publisher(Float64, "/reward", 10)
        self._pub_stable = self.create_publisher(Float64, "/stability_flag", 10)

        self._srv_reset = self.create_service(
            Trigger, "/rl_agent/reset", self._cb_reset
        )
        self._srv_save = self.create_service(
            Trigger, "/rl_agent/save_checkpoint", self._cb_save
        )
        self._srv_enable = self.create_service(
            Trigger, "/rl_agent/enable", self._cb_enable
        )
        self._srv_disable = self.create_service(
            Trigger, "/rl_agent/disable", self._cb_disable
        )

        rate = self.get_parameter("inference_rate_hz").value
        self._timer = self.create_timer(1.0 / rate, self._inference_step)

        self.add_on_set_parameters_callback(self._param_callback)
        self.get_logger().info(
            f"RL Agent Node started | model={'loaded' if self._model else 'NOT FOUND'}"
        )

    def _load_model(self, model_path: str, vec_path: str):
        try:
            from stable_baselines3 import SAC
            from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

            zip_path = model_path if model_path.endswith(".zip") else model_path + ".zip"
            if not os.path.exists(zip_path):
                self.get_logger().warn(f"Model not found: {zip_path}")
                return

            if os.path.exists(vec_path):
                import sys, os as _os
                sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "../../../../training"))
                from environment_wrapper import PIDTuningEnv
                dummy = DummyVecEnv([lambda: PIDTuningEnv()])
                self._vec_normalize = VecNormalize.load(vec_path, dummy)
                self._vec_normalize.training = False
                self._vec_normalize.norm_reward = False
                self._model = SAC.load(model_path, env=self._vec_normalize)
            else:
                self._model = SAC.load(model_path)

            self.get_logger().info("SAC policy loaded successfully")
        except Exception as exc:
            self.get_logger().error(f"Model load failed: {exc}")

    def _cb_state(self, msg: Float64MultiArray):
        data = list(msg.data)
        gains = self._scheduler.as_array()
        padded = (data + [0.0] * 9)[:6]
        self._state = np.array(padded + gains.tolist(), dtype=np.float32)

    def _inference_step(self):
        if not self._enabled:
            return

        if self._model is None:
            self._publish_gains_only()
            return

        obs = self._state.reshape(1, -1)
        if self._vec_normalize is not None:
            obs = self._vec_normalize.normalize_obs(obs)

        action, _ = self._model.predict(obs, deterministic=self._deterministic)
        action = np.squeeze(action).astype(np.float32)

        new_gains = self._scheduler.apply_delta(action)

        gains_msg = Float64MultiArray()
        gains_msg.data = new_gains.tolist()
        self._pub_gains.publish(gains_msg)

        action_msg = Float64MultiArray()
        action_msg.data = action.tolist()
        self._pub_action.publish(action_msg)

        reward = self._compute_reward()
        self._pub_reward.publish(Float64(data=reward))

        stable = float(self._scheduler.routh_hurwitz_stable())
        self._pub_stable.publish(Float64(data=stable))

    def _publish_gains_only(self):
        msg = Float64MultiArray()
        msg.data = self._scheduler.as_array().tolist()
        self._pub_gains.publish(msg)

    def _compute_reward(self) -> float:
        error = float(self._state[0])
        error_dot = float(self._state[1])
        u = float(self._state[5])
        ref = 1.0
        output = ref - error
        overshoot = max(0.0, output - ref)
        lyapunov_dot = 2.0 * error * error_dot
        return (
            -1.0 * error ** 2
            - 0.01 * u ** 2
            - 0.5 * overshoot
            - 1.0 * max(0.0, lyapunov_dot)
        )

    def _cb_reset(self, request, response):
        self._state = np.zeros(9, dtype=np.float32)
        self._scheduler.reset(
            self.get_parameter("initial_kp").value,
            self.get_parameter("initial_ki").value,
            self.get_parameter("initial_kd").value,
        )
        response.success = True
        response.message = "RL agent state reset"
        self.get_logger().info("Agent reset")
        return response

    def _cb_save(self, request, response):
        if self._model is not None:
            path = "results/checkpoint_runtime"
            self._model.save(path)
            response.success = True
            response.message = f"Checkpoint saved to {path}.zip"
        else:
            response.success = False
            response.message = "No model loaded"
        return response

    def _cb_enable(self, request, response):
        self._enabled = True
        response.success = True
        response.message = "RL agent enabled"
        self.get_logger().info("Agent enabled")
        return response

    def _cb_disable(self, request, response):
        self._enabled = False
        response.success = True
        response.message = "RL agent disabled — gains frozen"
        self.get_logger().info("Agent disabled")
        return response

    def _param_callback(self, params):
        for p in params:
            if p.name == "deterministic":
                self._deterministic = p.value
            elif p.name == "enabled":
                self._enabled = p.value
        return SetParametersResult(successful=True)


def main(args=None):
    rclpy.init(args=args)
    node = RLAgentNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
