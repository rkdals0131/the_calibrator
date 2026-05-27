"""Launch the camera-LiDAR extrinsic calibration tool."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


TRUE_VALUES = {'1', 'true', 'yes', 'on'}


def _launch_value(context, name: str) -> str:
    return LaunchConfiguration(name).perform(context)


def _append_optional(context, arguments: list[str], launch_name: str,
                     cli_name: str) -> None:
    value = _launch_value(context, launch_name)
    if value:
        arguments.extend([cli_name, value])


def _append_flag(context, arguments: list[str], launch_name: str,
                 cli_name: str) -> None:
    if _launch_value(context, launch_name).lower() in TRUE_VALUES:
        arguments.append(cli_name)


def _extrinsic_node(context):
    arguments = [
        '--camera', _launch_value(context, 'camera'),
        '--min-correspondences', _launch_value(context, 'min_correspondences'),
        '--timeout-sec', _launch_value(context, 'timeout_sec'),
    ]
    _append_optional(context, arguments, 'sensors_config', '--sensors-config')
    _append_optional(context, arguments, 'intrinsic', '--intrinsic')
    _append_optional(context, arguments, 'correspondences', '--correspondences')
    _append_optional(context, arguments, 'output', '--output')
    _append_flag(context, arguments, 'new_session', '--new-session')
    _append_flag(context, arguments, 'solve_only', '--solve-only')
    return [
        Node(
            package='the_calibrator',
            executable='extrinsic_calibrator',
            name='the_calibrator_extrinsic',
            output='screen',
            arguments=arguments,
        )
    ]


def generate_launch_description():
    """Create the ROS 2 launch description."""
    return LaunchDescription([
        DeclareLaunchArgument('camera', default_value='left'),
        DeclareLaunchArgument('sensors_config', default_value=''),
        DeclareLaunchArgument('intrinsic', default_value=''),
        DeclareLaunchArgument('correspondences', default_value=''),
        DeclareLaunchArgument('output', default_value=''),
        DeclareLaunchArgument('min_correspondences', default_value='6'),
        DeclareLaunchArgument('timeout_sec', default_value='30.0'),
        DeclareLaunchArgument('new_session', default_value='false'),
        DeclareLaunchArgument('solve_only', default_value='false'),
        OpaqueFunction(function=_extrinsic_node),
    ])
