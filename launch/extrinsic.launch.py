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
        '--timeout-sec', _launch_value(context, 'timeout_sec'),
    ]
    _append_optional(context, arguments, 'sensors_config', '--sensors-config')
    _append_optional(context, arguments, 'calibration_config',
                     '--calibration-config')
    _append_optional(context, arguments, 'calib_dir', '--calib-dir')
    _append_optional(context, arguments, 'intrinsic', '--intrinsic')
    _append_optional(context, arguments, 'output', '--output')
    _append_optional(context, arguments, 'min_correspondences',
                     '--min-correspondences')
    _append_optional(context, arguments, 'resume_correspondences',
                     '--resume-correspondences')
    _append_optional(context, arguments, 'device', '--device')
    _append_optional(context, arguments, 'width', '--width')
    _append_optional(context, arguments, 'height', '--height')
    _append_optional(context, arguments, 'fps', '--fps')
    _append_optional(context, arguments, 'fourcc', '--fourcc')
    _append_optional(context, arguments, 'exposure', '--exposure')
    _append_optional(context, arguments, 'gain', '--gain')
    _append_optional(context, arguments, 'cloud_accumulation_frames',
                     '--cloud-accumulation-frames')
    for axis in ('x', 'y', 'z'):
        _append_optional(context, arguments, f'roi_{axis}_min', f'--roi-{axis}-min')
        _append_optional(context, arguments, f'roi_{axis}_max', f'--roi-{axis}-max')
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
        DeclareLaunchArgument('calibration_config', default_value=''),
        DeclareLaunchArgument('calib_dir', default_value=''),
        DeclareLaunchArgument('intrinsic', default_value=''),
        DeclareLaunchArgument('output', default_value=''),
        DeclareLaunchArgument('min_correspondences', default_value=''),
        DeclareLaunchArgument('resume_correspondences', default_value=''),
        DeclareLaunchArgument('timeout_sec', default_value='30.0'),
        DeclareLaunchArgument('device', default_value=''),
        DeclareLaunchArgument('width', default_value=''),
        DeclareLaunchArgument('height', default_value=''),
        DeclareLaunchArgument('fps', default_value=''),
        DeclareLaunchArgument('fourcc', default_value=''),
        DeclareLaunchArgument('exposure', default_value=''),
        DeclareLaunchArgument('gain', default_value=''),
        DeclareLaunchArgument('cloud_accumulation_frames', default_value='1'),
        DeclareLaunchArgument('roi_x_min', default_value=''),
        DeclareLaunchArgument('roi_x_max', default_value=''),
        DeclareLaunchArgument('roi_y_min', default_value=''),
        DeclareLaunchArgument('roi_y_max', default_value=''),
        DeclareLaunchArgument('roi_z_min', default_value=''),
        DeclareLaunchArgument('roi_z_max', default_value=''),
        OpaqueFunction(function=_extrinsic_node),
    ])
