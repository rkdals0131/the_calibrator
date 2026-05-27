"""Launch the focus/FOV GUI."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Create the ROS 2 launch description."""
    return LaunchDescription([
        DeclareLaunchArgument('sensors_config', default_value=''),
        DeclareLaunchArgument('calibration_config', default_value=''),
        DeclareLaunchArgument('vehicle_view_config', default_value=''),
        Node(
            package='the_calibrator',
            executable='calibrator_gui',
            name='the_calibrator_focus',
            output='screen',
            arguments=[
                '--sensors-config', LaunchConfiguration('sensors_config'),
                '--calibration-config', LaunchConfiguration('calibration_config'),
                '--vehicle-view-config', LaunchConfiguration('vehicle_view_config'),
            ],
        ),
    ])
