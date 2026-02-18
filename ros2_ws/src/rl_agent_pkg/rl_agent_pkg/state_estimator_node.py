import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Float64MultiArray
from rcl_interfaces.msg import SetParametersResult


class StateEstimatorNode(Node):
    def __init__(self):
        super().__init__("state_estimator_node")

        self.declare_parameter("dt", 0.01)
        self.declare_parameter("derivative_filter_N", 10.0)
        self.declare_parameter("integral_clamp", 100.0)

        self._dt = self.get_parameter("dt").value
        self._N = self.get_parameter("derivative_filter_N").value
        self._integral_clamp = self.get_parameter("integral_clamp").value

        self._reference = 0.0
        self._output = 0.0
        self._output_dot = 0.0
        self._prev_output = 0.0
        self._prev_error = 0.0
        self._integral_error = 0.0
        self._filtered_error_dot = 0.0
        self._control_effort = 0.0

        self._sub_ref = self.create_subscription(
            Float64, "/reference", self._cb_reference, 10
        )
        self._sub_out = self.create_subscription(
            Float64, "/plant_output", self._cb_output, 10
        )
        self._sub_control = self.create_subscription(
            Float64, "/control_effort", self._cb_control, 10
        )

        self._pub_state = self.create_publisher(Float64MultiArray, "/state", 10)
        self._pub_error = self.create_publisher(Float64, "/tracking_error", 10)

        self._timer = self.create_timer(self._dt, self._publish_state)

        self.add_on_set_parameters_callback(self._param_callback)
        self.get_logger().info("State Estimator Node started")

    def _cb_reference(self, msg: Float64):
        self._reference = msg.data

    def _cb_output(self, msg: Float64):
        self._output_dot = (msg.data - self._prev_output) / self._dt
        self._prev_output = self._output
        self._output = msg.data

    def _cb_control(self, msg: Float64):
        self._control_effort = msg.data

    def _publish_state(self):
        error = self._reference - self._output
        error_dot_raw = (error - self._prev_error) / self._dt

        alpha = self._N * self._dt / (1.0 + self._N * self._dt)
        self._filtered_error_dot = (
            alpha * error_dot_raw + (1.0 - alpha) * self._filtered_error_dot
        )

        self._integral_error += error * self._dt
        self._integral_error = float(
            np.clip(self._integral_error, -self._integral_clamp, self._integral_clamp)
        )

        self._prev_error = error

        state_msg = Float64MultiArray()
        state_msg.data = [
            error,
            self._filtered_error_dot,
            self._integral_error,
            self._output,
            self._output_dot,
            self._control_effort,
        ]
        self._pub_state.publish(state_msg)

        error_msg = Float64()
        error_msg.data = error
        self._pub_error.publish(error_msg)

    def _param_callback(self, params):
        for p in params:
            if p.name == "dt":
                self._dt = p.value
            elif p.name == "derivative_filter_N":
                self._N = p.value
            elif p.name == "integral_clamp":
                self._integral_clamp = p.value
        return SetParametersResult(successful=True)


def main(args=None):
    rclpy.init(args=args)
    node = StateEstimatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
