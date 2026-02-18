import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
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

    rl_agent_node = Node(
        package="rl_agent_pkg",
        executable="rl_agent_node",
        name="rl_agent_node",
        output="screen",
        parameters=[
            {
                "model_path": LaunchConfiguration("model_path"),
                "vec_normalize_path": LaunchConfiguration("vec_normalize_path"),
                "inference_rate": 20.0,
                "deterministic": True,
                "initial_kp": 1.0,
                "initial_ki": 0.1,
                "initial_kd": 0.05,
            }
        ],
    )

    return LaunchDescription([
        model_path_arg,
        vec_normalize_arg,
        rl_agent_node,
        LogInfo(msg="RL PID Autotuner evaluation launch started"),
    ])
