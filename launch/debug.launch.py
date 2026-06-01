"""Launch the camera-LiDAR projection debug image publisher."""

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


def _debug_node(context):
    arguments = [
        '--camera', _launch_value(context, 'camera'),
        '--max-points', _launch_value(context, 'max_points'),
        '--publish-hz', _launch_value(context, 'publish_hz'),
        '--point-radius', _launch_value(context, 'point_radius'),
    ]
    _append_optional(context, arguments, 'sensors_config', '--sensors-config')
    _append_optional(context, arguments, 'calibration_config', '--calibration-config')
    _append_optional(context, arguments, 'intrinsic', '--intrinsic')
    _append_optional(context, arguments, 'extrinsic', '--extrinsic')
    _append_optional(context, arguments, 'output_topic', '--output-topic')
    _append_optional(context, arguments, 'min_depth_m', '--min-depth-m')
    _append_optional(context, arguments, 'queue_size', '--queue-size')
    _append_optional(context, arguments, 'slop_sec', '--slop-sec')
    return [
        Node(
            package='the_calibrator',
            executable='projection_debugger',
            name='the_calibrator_projection_debug',
            output='screen',
            arguments=arguments,
        )
    ]


def generate_launch_description():
    """Create the ROS 2 launch description."""
    return LaunchDescription([
        DeclareLaunchArgument('camera', default_value='left'),  # left | right
        DeclareLaunchArgument('sensors_config', default_value=''),
        DeclareLaunchArgument('calibration_config', default_value=''),
        DeclareLaunchArgument('intrinsic', default_value=''),
        DeclareLaunchArgument('extrinsic', default_value=''),
        DeclareLaunchArgument('output_topic', default_value=''),
        DeclareLaunchArgument('min_depth_m', default_value=''),
        DeclareLaunchArgument('max_points', default_value='30000'),
        DeclareLaunchArgument('publish_hz', default_value='3.0'),
        DeclareLaunchArgument('point_radius', default_value='2'),
        DeclareLaunchArgument('queue_size', default_value='5'),
        DeclareLaunchArgument('slop_sec', default_value=''),
        OpaqueFunction(function=_debug_node),
    ])
