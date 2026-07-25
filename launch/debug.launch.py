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


def _append_flag(context, arguments: list[str], launch_name: str,
                 cli_name: str) -> None:
    if _launch_value(context, launch_name).lower() in {'1', 'true', 'yes'}:
        arguments.append(cli_name)


def _debug_node(context):
    selected_camera = _launch_value(context, 'camera')
    cameras = ('left', 'right') if selected_camera == 'both' else (selected_camera,)
    nodes = []
    for camera in cameras:
        arguments = [
            '--camera', camera,
            '--max-points', _launch_value(context, 'max_points'),
            '--publish-hz', _launch_value(context, 'publish_hz'),
            '--point-radius', _launch_value(context, 'point_radius'),
        ]
        _append_optional(context, arguments, 'sensors_config', '--sensors-config')
        _append_optional(context, arguments, 'calib_dir', '--calib-dir')
        _append_optional(context, arguments, 'calibration_config',
                         '--calibration-config')
        if selected_camera != 'both':
            _append_optional(context, arguments, 'intrinsic', '--intrinsic')
            _append_optional(context, arguments, 'extrinsic', '--extrinsic')
            _append_optional(context, arguments, 'output_topic', '--output-topic')
        _append_optional(context, arguments, 'min_depth_m', '--min-depth-m')
        _append_optional(context, arguments, 'color_max_depth_m',
                         '--color-max-depth-m')
        _append_optional(context, arguments, 'queue_size', '--queue-size')
        _append_optional(context, arguments, 'slop_sec', '--slop-sec')
        _append_flag(context, arguments, 'allow_legacy_artifacts',
                     '--allow-legacy-artifacts')
        _append_flag(context, arguments, 'allow_stale_intrinsic',
                     '--allow-stale-intrinsic')
        _append_flag(context, arguments, 'allow_image_scaling',
                     '--allow-image-scaling')
        nodes.append(
            Node(
                package='the_calibrator',
                executable='projection_debugger',
                name=f'the_calibrator_projection_debug_{camera}',
                output='screen',
                arguments=arguments,
            )
        )
    return nodes


def generate_launch_description():
    """Create the ROS 2 launch description."""
    return LaunchDescription([
        DeclareLaunchArgument(
            'camera',
            default_value='both',
            choices=['left', 'right', 'both'],
        ),
        DeclareLaunchArgument('sensors_config', default_value=''),
        DeclareLaunchArgument('calibration_config', default_value=''),
        DeclareLaunchArgument('calib_dir', default_value=''),
        DeclareLaunchArgument('intrinsic', default_value=''),
        DeclareLaunchArgument('extrinsic', default_value=''),
        DeclareLaunchArgument('output_topic', default_value=''),
        DeclareLaunchArgument('min_depth_m', default_value=''),
        DeclareLaunchArgument('color_max_depth_m', default_value=''),
        DeclareLaunchArgument('max_points', default_value='30000'),
        DeclareLaunchArgument('publish_hz', default_value='3.0'),
        DeclareLaunchArgument('point_radius', default_value='2'),
        DeclareLaunchArgument('queue_size', default_value='5'),
        DeclareLaunchArgument('slop_sec', default_value=''),
        DeclareLaunchArgument('allow_legacy_artifacts', default_value='false'),
        DeclareLaunchArgument('allow_stale_intrinsic', default_value='false'),
        DeclareLaunchArgument('allow_image_scaling', default_value='false'),
        OpaqueFunction(function=_debug_node),
    ])
