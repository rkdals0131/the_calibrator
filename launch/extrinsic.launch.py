"""Launch the camera-LiDAR extrinsic calibration tool."""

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


def _extrinsic_node(context):
    arguments = [
        '--camera', _launch_value(context, 'camera'),
        '--source', _launch_value(context, 'source'),
        '--min-correspondences', _launch_value(context, 'min_correspondences'),
        '--timeout-sec', _launch_value(context, 'timeout_sec'),
    ]
    _append_optional(context, arguments, 'sensors_config', '--sensors-config')
    _append_optional(context, arguments, 'intrinsic', '--intrinsic')
    _append_optional(context, arguments, 'output', '--output')
    _append_optional(context, arguments, 'device', '--device')
    _append_optional(context, arguments, 'width', '--width')
    _append_optional(context, arguments, 'height', '--height')
    _append_optional(context, arguments, 'fps', '--fps')
    _append_optional(context, arguments, 'fourcc', '--fourcc')
    _append_optional(context, arguments, 'exposure', '--exposure')
    _append_optional(context, arguments, 'gain', '--gain')
    return [
        Node(
            package='the_calibrator',
            executable='extrinsic_calibrator',
            output='screen',
            arguments=arguments,
        )
    ]


def generate_launch_description():
    """Create the ROS 2 launch description."""
    return LaunchDescription([
        DeclareLaunchArgument('camera', default_value='right'),  # left | right
        DeclareLaunchArgument('source', default_value='ros'),  # ros | v4l2
        DeclareLaunchArgument('sensors_config', default_value=''),
        DeclareLaunchArgument('intrinsic', default_value=''),
        DeclareLaunchArgument('output', default_value=''),
        DeclareLaunchArgument('min_correspondences', default_value='6'),
        DeclareLaunchArgument('timeout_sec', default_value='30.0'),
        DeclareLaunchArgument('device', default_value=''),
        DeclareLaunchArgument('width', default_value=''),
        DeclareLaunchArgument('height', default_value=''),
        DeclareLaunchArgument('fps', default_value=''),
        DeclareLaunchArgument('fourcc', default_value=''),
        DeclareLaunchArgument('exposure', default_value=''),
        DeclareLaunchArgument('gain', default_value=''),
        OpaqueFunction(function=_extrinsic_node),
    ])
