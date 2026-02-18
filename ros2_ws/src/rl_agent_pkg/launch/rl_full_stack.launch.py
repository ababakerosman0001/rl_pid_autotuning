import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, LogInfo
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_share = get_package_share_directory("rl_agent_pkg")
    default_config = os.path.join(pkg_share, "config", "agent_params.yaml")

    model_path_arg = DeclareLaunchArgument(
        "model_path",
        default_value="results/best_model/best_model.zip",
    )
    vec_norm_arg = DeclareLaunchArgument(
        "vec_normalize_path",
        default_value="results/vec_normalize.pkl",
    )
    signal_type_arg = DeclareLaunchArgument(
        "signal_type",
        default_value="multi_step",
        description="Reference signal type: step | ramp | sine | square | multi_step",
    )
    deterministic_arg = DeclareLaunchArgument(
        "deterministic",
        default_value="True",
    )

    reference_generator = Node(
        package="rl_agent_pkg",
        executable="reference_generator_node",
        name="reference_generator_node",
        output="screen",
        parameters=[{
            "signal_type": LaunchConfiguration("signal_type"),
            "amplitude": 1.0,
            "frequency_hz": 0.1,
            "step_sequence": [1.0, 0.5, 1.5, 0.0, 2.0],
            "step_duration_s": 5.0,
            "publish_rate_hz": 100.0,
        }],
    )

    state_estimator = Node(
        package="rl_agent_pkg",
        executable="state_estimator_node",
        name="state_estimator_node",
        output="screen",
        parameters=[{
            "dt": 0.01,
            "derivative_filter_N": 10.0,
            "integral_clamp": 100.0,
        }],
    )

    rl_agent = Node(
        package="rl_agent_pkg",
        executable="rl_agent_node",
        name="rl_agent_node",
        output="screen",
        parameters=[{
            "model_path": LaunchConfiguration("model_path"),
            "vec_normalize_path": LaunchConfiguration("vec_normalize_path"),
            "inference_rate_hz": 10.0,
            "deterministic": LaunchConfiguration("deterministic"),
            "initial_kp": 1.0,
            "initial_ki": 0.1,
            "initial_kd": 0.05,
            "enabled": True,
        }],
    )

    reward_monitor = Node(
        package="rl_agent_pkg",
        executable="reward_monitor_node",
        name="reward_monitor_node",
        output="screen",
        parameters=[{
            "alpha": 1.0,
            "beta": 0.01,
            "gamma_overshoot": 0.5,
            "delta_lyapunov": 1.0,
            "oscillation_penalty": 0.3,
            "divergence_penalty": 10.0,
            "e_max_threshold": 5.0,
            "t_max_violations": 20,
            "publish_rate_hz": 20.0,
        }],
    )

    metrics_logger = Node(
        package="rl_agent_pkg",
        executable="metrics_logger_node",
        name="metrics_logger_node",
        output="screen",
        parameters=[{
            "log_dir": "results/logs",
            "settling_band": 0.02,
            "publish_rate_hz": 10.0,
        }],
    )

    return LaunchDescription([
        model_path_arg,
        vec_norm_arg,
        signal_type_arg,
        deterministic_arg,
        LogInfo(msg="Launching RL PID Autotuner full stack..."),
        reference_generator,
        state_estimator,
        rl_agent,
        reward_monitor,
        metrics_logger,
    ])
