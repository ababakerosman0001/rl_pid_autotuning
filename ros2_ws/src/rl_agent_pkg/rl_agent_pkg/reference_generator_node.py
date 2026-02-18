import math
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
from std_srvs.srv import Trigger
from rcl_interfaces.msg import SetParametersResult


SIGNAL_TYPES = ("step", "ramp", "sine", "multi_step", "square")


class ReferenceGeneratorNode(Node):
    def __init__(self):
        super().__init__("reference_generator_node")

        self.declare_parameter("signal_type", "step")
        self.declare_parameter("amplitude", 1.0)
        self.declare_parameter("frequency_hz", 0.1)
        self.declare_parameter("ramp_rate", 0.5)
        self.declare_parameter("publish_rate_hz", 100.0)
        self.declare_parameter("step_sequence", [1.0, 0.5, 1.5, 0.0, 2.0])
        self.declare_parameter("step_duration_s", 5.0)
        self.declare_parameter("offset", 0.0)

        self._signal_type = self.get_parameter("signal_type").value
        self._amplitude = self.get_parameter("amplitude").value
        self._freq = self.get_parameter("frequency_hz").value
        self._ramp_rate = self.get_parameter("ramp_rate").value
        self._step_sequence = list(self.get_parameter("step_sequence").value)
        self._step_duration = self.get_parameter("step_duration_s").value
        self._offset = self.get_parameter("offset").value

        self._pub = self.create_publisher(Float64, "/reference", 10)

        self._srv_reset = self.create_service(
            Trigger, "/reference_generator/reset", self._cb_reset
        )

        self._t = 0.0
        self._ramp_value = 0.0
        self._step_index = 0

        rate = self.get_parameter("publish_rate_hz").value
        self._dt = 1.0 / rate
        self._timer = self.create_timer(self._dt, self._publish)

        self.add_on_set_parameters_callback(self._param_callback)
        self.get_logger().info(
            f"Reference Generator Node started | type={self._signal_type}"
        )

    def _compute_reference(self) -> float:
        if self._signal_type == "step":
            return self._amplitude + self._offset

        if self._signal_type == "sine":
            return self._amplitude * math.sin(2.0 * math.pi * self._freq * self._t) + self._offset

        if self._signal_type == "square":
            period = 1.0 / max(self._freq, 1e-6)
            phase = self._t % period
            return (self._amplitude if phase < period / 2.0 else -self._amplitude) + self._offset

        if self._signal_type == "ramp":
            self._ramp_value += self._ramp_rate * self._dt
            return self._ramp_value + self._offset

        if self._signal_type == "multi_step":
            if not self._step_sequence:
                return self._offset
            self._step_index = int(self._t / self._step_duration) % len(self._step_sequence)
            return self._step_sequence[self._step_index] + self._offset

        return self._offset

    def _publish(self):
        ref = self._compute_reference()
        self._pub.publish(Float64(data=ref))
        self._t += self._dt

    def _cb_reset(self, request, response):
        self._t = 0.0
        self._ramp_value = 0.0
        self._step_index = 0
        response.success = True
        response.message = "Reference generator reset"
        self.get_logger().info("Reference generator reset")
        return response

    def _param_callback(self, params):
        for p in params:
            if p.name == "signal_type" and p.value in SIGNAL_TYPES:
                self._signal_type = p.value
                self._t = 0.0
            elif p.name == "amplitude":
                self._amplitude = p.value
            elif p.name == "frequency_hz":
                self._freq = p.value
            elif p.name == "ramp_rate":
                self._ramp_rate = p.value
            elif p.name == "step_sequence":
                self._step_sequence = list(p.value)
            elif p.name == "step_duration_s":
                self._step_duration = p.value
            elif p.name == "offset":
                self._offset = p.value
        return SetParametersResult(successful=True)


def main(args=None):
    rclpy.init(args=args)
    node = ReferenceGeneratorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
