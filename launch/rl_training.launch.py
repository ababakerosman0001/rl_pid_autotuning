import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, LogInfo
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    config_dir = os.path.join(
        get_package_share_directory("rl_agent_pkg"), "config"
    )

    model_path_arg = DeclareLaunchArgument(
        "model_path",
        default_value="results/best_model/best_model.zip",
        description="Path to saved SAC model weights",
    )

    vec_normalize_arg = DeclareLaunchArgument(
        "vec_normalize_path",
        default_value="results/vec_normalize.pkl",
        description="Path to saved VecNormalize statistics",
    )

    inference_rate_arg = DeclareLaunchArgument(
        "inference_rate",
        default_value="10.0",
        description="Rate (Hz) at which RL agent updates PID gains",
    )

    deterministic_arg = DeclareLaunchArgument(
        "deterministic",
        default_value="True",
        description="Use deterministic policy (True) or stochastic (False)",
    )

    rl_agent_node = Node(
        package="rl_agent_pkg",
        executable="rl_agent_node",
        name="rl_agent_node",
        output="screen",
        parameters=[
            {
                "model_path": LaunchConfiguration("model_path"),
                "vec_normalize_path": LaunchConfiguration("vec_normalize_path"),
                "inference_rate": LaunchConfiguration("inference_rate"),
                "deterministic": LaunchConfiguration("deterministic"),
                "initial_kp": 1.0,
                "initial_ki": 0.1,
                "initial_kd": 0.05,
            }
        ],
        remappings=[],
    )

    return LaunchDescription([
        model_path_arg,
        vec_normalize_arg,
        inference_rate_arg,
        deterministic_arg,
        rl_agent_node,
        LogInfo(msg="RL PID Autotuner training launch started"),
    ])
