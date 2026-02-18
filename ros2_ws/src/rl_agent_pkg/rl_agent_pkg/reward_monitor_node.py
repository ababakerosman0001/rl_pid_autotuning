import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Float64MultiArray
from std_srvs.srv import Trigger
from rcl_interfaces.msg import SetParametersResult


class RewardMonitorNode(Node):
    def __init__(self):
        super().__init__("reward_monitor_node")

        self.declare_parameter("alpha", 1.0)
        self.declare_parameter("beta", 0.01)
        self.declare_parameter("gamma_overshoot", 0.5)
        self.declare_parameter("delta_lyapunov", 1.0)
        self.declare_parameter("oscillation_penalty", 0.3)
        self.declare_parameter("divergence_penalty", 10.0)
        self.declare_parameter("e_max_threshold", 5.0)
        self.declare_parameter("t_max_violations", 20)
        self.declare_parameter("publish_rate_hz", 20.0)

        self._alpha = self.get_parameter("alpha").value
        self._beta = self.get_parameter("beta").value
        self._gamma = self.get_parameter("gamma_overshoot").value
        self._delta = self.get_parameter("delta_lyapunov").value
        self._osc_penalty = self.get_parameter("oscillation_penalty").value
        self._div_penalty = self.get_parameter("divergence_penalty").value
        self._e_max = self.get_parameter("e_max_threshold").value
        self._t_max = self.get_parameter("t_max_violations").value

        self._state = [0.0] * 6
        self._reference = 0.0
        self._prev_error_dot = 0.0
        self._rms_window = []
        self._zc_window = []
        self._consecutive_violations = 0
        self._episode_reward = 0.0
        self._episode_steps = 0

        self._sub_state = self.create_subscription(
            Float64MultiArray, "/state", self._cb_state, 10
        )
        self._sub_ref = self.create_subscription(
            Float64, "/reference", self._cb_ref, 10
        )

        self._pub_reward = self.create_publisher(Float64, "/reward", 10)
        self._pub_ise = self.create_publisher(Float64, "/metrics/ise_term", 10)
        self._pub_effort = self.create_publisher(Float64, "/metrics/effort_term", 10)
        self._pub_overshoot = self.create_publisher(Float64, "/metrics/overshoot_term", 10)
        self._pub_lyapunov = self.create_publisher(Float64, "/metrics/lyapunov_term", 10)
        self._pub_osc = self.create_publisher(Float64, "/metrics/oscillation_term", 10)
        self._pub_rms_error = self.create_publisher(Float64, "/metrics/rms_error", 10)
        self._pub_episode_reward = self.create_publisher(Float64, "/metrics/episode_reward", 10)

        self._srv_reset_episode = self.create_service(
            Trigger, "/reward_monitor/reset_episode", self._cb_reset_episode
        )

        rate = self.get_parameter("publish_rate_hz").value
        self._timer = self.create_timer(1.0 / rate, self._compute_and_publish)

        self.add_on_set_parameters_callback(self._param_callback)
        self.get_logger().info("Reward Monitor Node started")

    def _cb_state(self, msg: Float64MultiArray):
        self._state = list(msg.data) + [0.0] * 6
        self._state = self._state[:6]

    def _cb_ref(self, msg: Float64):
        self._reference = msg.data

    def _compute_and_publish(self):
        error = self._state[0]
        error_dot = self._state[1]
        u = self._state[5]
        output = self._reference - error

        ise_term = -self._alpha * (error ** 2)
        effort_term = -self._beta * (u ** 2)

        overshoot = output - self._reference if self._reference >= 0 else self._reference - output
        overshoot_term = -self._gamma * max(0.0, overshoot)

        lyapunov_dot = 2.0 * error * error_dot
        lyapunov_term = -self._delta * max(0.0, lyapunov_dot)

        sign_changed = int(np.sign(error_dot) != np.sign(self._prev_error_dot))
        self._zc_window.append(sign_changed)
        if len(self._zc_window) > 20:
            self._zc_window.pop(0)
        zc_count = sum(self._zc_window)
        osc_term = -self._osc_penalty * max(0.0, zc_count - 8) if zc_count > 8 else 0.0

        self._rms_window.append(error ** 2)
        if len(self._rms_window) > 50:
            self._rms_window.pop(0)
        rms_error = float(np.sqrt(np.mean(self._rms_window))) if self._rms_window else 0.0

        if rms_error > self._e_max:
            self._consecutive_violations += 1
        else:
            self._consecutive_violations = 0

        div_term = 0.0
        if self._consecutive_violations > self._t_max:
            div_term = -self._div_penalty
            self.get_logger().warn("DIVERGENCE DETECTED — episode should be terminated")

        total = ise_term + effort_term + overshoot_term + lyapunov_term + osc_term + div_term
        self._episode_reward += total
        self._episode_steps += 1
        self._prev_error_dot = error_dot

        self._pub_reward.publish(Float64(data=total))
        self._pub_ise.publish(Float64(data=ise_term))
        self._pub_effort.publish(Float64(data=effort_term))
        self._pub_overshoot.publish(Float64(data=overshoot_term))
        self._pub_lyapunov.publish(Float64(data=lyapunov_term))
        self._pub_osc.publish(Float64(data=osc_term))
        self._pub_rms_error.publish(Float64(data=rms_error))
        self._pub_episode_reward.publish(Float64(data=self._episode_reward))

    def _cb_reset_episode(self, request, response):
        self._rms_window.clear()
        self._zc_window.clear()
        self._consecutive_violations = 0
        self._episode_reward = 0.0
        self._episode_steps = 0
        self._prev_error_dot = 0.0
        response.success = True
        response.message = f"Episode reset after {self._episode_steps} steps"
        self.get_logger().info("Episode counters reset")
        return response

    def _param_callback(self, params):
        for p in params:
            if p.name == "alpha":
                self._alpha = p.value
            elif p.name == "beta":
                self._beta = p.value
            elif p.name == "gamma_overshoot":
                self._gamma = p.value
            elif p.name == "delta_lyapunov":
                self._delta = p.value
            elif p.name == "oscillation_penalty":
                self._osc_penalty = p.value
            elif p.name == "divergence_penalty":
                self._div_penalty = p.value
            elif p.name == "e_max_threshold":
                self._e_max = p.value
            elif p.name == "t_max_violations":
                self._t_max = p.value
        return SetParametersResult(successful=True)


def main(args=None):
    rclpy.init(args=args)
    node = RewardMonitorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
