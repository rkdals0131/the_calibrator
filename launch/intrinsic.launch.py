"""Launch the ChArUco intrinsic calibration tool."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _launch_value(context, name: str) -> str:
    return LaunchConfiguration(name).perform(context)


def _append_optional(context, arguments: list[str], launch_name: str,
                     cli_name: str) -> None:
    value = _launch_value(context, launch_name)
    if value:
        arguments.extend([cli_name, value])


def _intrinsic_node(context):
    arguments = [
        '--camera', _launch_value(context, 'camera'),
        '--target', _launch_value(context, 'target'),
    ]
    _append_optional(context, arguments, 'sensors_config', '--sensors-config')
    _append_optional(context, arguments, 'calibration_config',
                     '--calibration-config')
    _append_optional(context, arguments, 'output', '--output')
    _append_optional(context, arguments, 'calib_dir', '--calib-dir')
    _append_optional(context, arguments, 'min_captures', '--min-captures')
    return [
        Node(
            package='the_calibrator',
            executable='intrinsic_calibrator',
            name='the_calibrator_intrinsic',
            output='screen',
            arguments=arguments,
        )
    ]


def generate_launch_description():
    """Create the ROS 2 launch description."""
    return LaunchDescription([
        DeclareLaunchArgument('camera', default_value='camera'),
        DeclareLaunchArgument(
            'target',
            default_value='checkerboard',
            choices=['charuco', 'checkerboard'],
        ),
        DeclareLaunchArgument('sensors_config', default_value=''),
        DeclareLaunchArgument('calibration_config', default_value=''),
        DeclareLaunchArgument('output', default_value=''),
        DeclareLaunchArgument('calib_dir', default_value=''),
        DeclareLaunchArgument('min_captures', default_value=''),
        OpaqueFunction(function=_intrinsic_node),
    ])
