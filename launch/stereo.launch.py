"""Launch synchronized left/right ChArUco stereo calibration."""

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


def _stereo_node(context):
    arguments = [
        '--min-captures', _launch_value(context, 'min_captures'),
    ]
    _append_optional(context, arguments, 'sensors_config', '--sensors-config')
    _append_optional(
        context, arguments, 'calibration_config', '--calibration-config'
    )
    _append_optional(context, arguments, 'calib_dir', '--calib-dir')
    _append_optional(
        context, arguments, 'min_common_corners', '--min-common-corners'
    )
    return [
        Node(
            package='the_calibrator',
            executable='stereo_calibrator',
            name='the_calibrator_stereo',
            output='screen',
            arguments=arguments,
        )
    ]


def generate_launch_description():
    """Create the stereo calibration launch description."""
    return LaunchDescription([
        DeclareLaunchArgument('sensors_config', default_value=''),
        DeclareLaunchArgument('calibration_config', default_value=''),
        DeclareLaunchArgument('calib_dir', default_value=''),
        DeclareLaunchArgument('min_captures', default_value='10'),
        DeclareLaunchArgument('min_common_corners', default_value=''),
        OpaqueFunction(function=_stereo_node),
    ])
