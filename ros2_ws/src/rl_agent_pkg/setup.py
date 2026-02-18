from setuptools import find_packages, setup
import os
from glob import glob

package_name = "rl_agent_pkg"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="your_name",
    maintainer_email="your@email.com",
    description="RL-based PID gain autotuner ROS2 package",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "rl_agent_node = rl_agent_pkg.rl_agent_node:main",
        ],
    },
)
