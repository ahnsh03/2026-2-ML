source /opt/ros/noetic/setup.bash
export ROS_PACKAGE_PATH="${ML_ROS_REPO:-/workspace}/ros/src:${ROS_PACKAGE_PATH:-}"
export PYTHONPATH="${ML_ROS_REPO:-/workspace}/src:${PYTHONPATH:-}"
