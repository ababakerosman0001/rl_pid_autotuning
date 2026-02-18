import os
import csv
import time
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Float64MultiArray
from std_srvs.srv import Trigger


class MetricsLoggerNode(Node):
    def __init__(self):
        super().__init__("metrics_logger_node")

        self.declare_parameter("log_dir", "results/logs")
        self.declare_parameter("settling_band", 0.02)
        self.declare_parameter("publish_rate_hz", 10.0)

        self._log_dir = self.get_parameter("log_dir").value
        self._settling_band = self.get_parameter("settling_band").value

        os.makedirs(self._log_dir, exist_ok=True)
        log_file = os.path.join(self._log_dir, f"run_{int(time.time())}.csv")
        self._csv_file = open(log_file, "w", newline="")
        self._writer = csv.writer(self._csv_file)
        self._writer.writerow([
            "timestamp", "step", "reference", "output", "error",
            "iae", "ise", "control_effort_rms",
            "kp", "ki", "kd",
            "settled", "overshoot_pct",
        ])

        self._reference = 0.0
        self._output = 0.0
        self._error = 0.0
        self._control_effort = 0.0
        self._gains = [1.0, 0.1, 0.05]

        self._iae = 0.0
        self._ise = 0.0
        self._effort_sq_sum = 0.0
        self._peak_output = 0.0
        self._step = 0
        self._settled = False
        self._settle_start = None
        self._settle_steps_required = 50
        self._settle_counter = 0
        self._dt = 1.0 / self.get_parameter("publish_rate_hz").value

        self._sub_ref = self.create_subscription(
            Float64, "/reference", self._cb_ref, 10
        )
        self._sub_out = self.create_subscription(
            Float64, "/plant_output", self._cb_output, 10
        )
        self._sub_control = self.create_subscription(
            Float64, "/control_effort", self._cb_control, 10
        )
        self._sub_gains = self.create_subscription(
            Float64MultiArray, "/pid_gains", self._cb_gains, 10
        )

        self._pub_iae = self.create_publisher(Float64, "/metrics/iae", 10)
        self._pub_ise = self.create_publisher(Float64, "/metrics/ise", 10)
        self._pub_settling = self.create_publisher(Float64, "/metrics/settling_time", 10)
        self._pub_overshoot = self.create_publisher(Float64, "/metrics/overshoot_pct", 10)

        self._srv_reset = self.create_service(
            Trigger, "/metrics_logger/reset", self._cb_reset
        )
        self._srv_flush = self.create_service(
            Trigger, "/metrics_logger/flush", self._cb_flush
        )

        rate = self.get_parameter("publish_rate_hz").value
        self._timer = self.create_timer(1.0 / rate, self._update)

        self.get_logger().info(f"Metrics Logger Node started | log: {log_file}")

    def _cb_ref(self, msg: Float64):
        if msg.data != self._reference:
            self._settled = False
            self._settle_counter = 0
            self._peak_output = self._output
        self._reference = msg.data

    def _cb_output(self, msg: Float64):
        self._output = msg.data
        if msg.data > self._peak_output:
            self._peak_output = msg.data

    def _cb_control(self, msg: Float64):
        self._control_effort = msg.data

    def _cb_gains(self, msg: Float64MultiArray):
        self._gains = list(msg.data)[:3]

    def _update(self):
        self._error = self._reference - self._output
        self._iae += abs(self._error) * self._dt
        self._ise += (self._error ** 2) * self._dt
        self._effort_sq_sum += (self._control_effort ** 2) * self._dt
        self._step += 1

        within_band = abs(self._error) <= abs(self._reference) * self._settling_band + 1e-6
        if within_band:
            self._settle_counter += 1
        else:
            self._settle_counter = 0

        if not self._settled and self._settle_counter >= self._settle_steps_required:
            self._settled = True
            self._settle_start = self._step

        settling_time = (
            (self._settle_start * self._dt) if self._settled else float("inf")
        )
        overshoot_pct = (
            100.0 * (self._peak_output - self._reference) / max(abs(self._reference), 1e-6)
            if self._reference != 0 else 0.0
        )
        effort_rms = float(np.sqrt(self._effort_sq_sum / max(self._step, 1)))

        self._pub_iae.publish(Float64(data=self._iae))
        self._pub_ise.publish(Float64(data=self._ise))
        self._pub_settling.publish(Float64(data=settling_time if np.isfinite(settling_time) else -1.0))
        self._pub_overshoot.publish(Float64(data=overshoot_pct))

        self._writer.writerow([
            time.time(),
            self._step,
            self._reference,
            self._output,
            self._error,
            self._iae,
            self._ise,
            effort_rms,
            self._gains[0] if len(self._gains) > 0 else 0.0,
            self._gains[1] if len(self._gains) > 1 else 0.0,
            self._gains[2] if len(self._gains) > 2 else 0.0,
            int(self._settled),
            overshoot_pct,
        ])

    def _cb_reset(self, request, response):
        self._iae = 0.0
        self._ise = 0.0
        self._effort_sq_sum = 0.0
        self._peak_output = self._output
        self._step = 0
        self._settled = False
        self._settle_counter = 0
        self._settle_start = None
        response.success = True
        response.message = "Metrics reset"
        self.get_logger().info("Metrics reset")
        return response

    def _cb_flush(self, request, response):
        self._csv_file.flush()
        response.success = True
        response.message = "CSV flushed to disk"
        return response

    def destroy_node(self):
        self._csv_file.flush()
        self._csv_file.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = MetricsLoggerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
