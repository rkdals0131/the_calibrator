"""Launch one USB camera and the generic intrinsic calibration session."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _value(context, name: str) -> str:
    return LaunchConfiguration(name).perform(context)


def _append_optional(
    context,
    arguments: list[str],
    launch_name: str,
    cli_name: str,
) -> None:
    value = _value(context, launch_name)
    if value:
        arguments.extend([cli_name, value])


def _bringup(context):
    usb_cam_share = Path(get_package_share_directory('usb_cam'))
    camera = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(usb_cam_share / 'launch' / 'single_camera.launch.py')
        ),
        launch_arguments={
            'video_device': _value(context, 'device'),
            'camera_name': 'calibration_camera',
            'frame_id': 'calibration_camera_optical_frame',
            'raw_topic': '/the_calibrator/camera/image_raw',
            'compressed_topic': (
                '/the_calibrator/camera/image_raw/compressed'
            ),
            'camera_info_topic': '/the_calibrator/camera/camera_info',
        }.items(),
    )

    arguments = [
        '--camera', 'camera',
        '--target', _value(context, 'target'),
    ]
    _append_optional(context, arguments, 'sensors_config', '--sensors-config')
    _append_optional(
        context, arguments, 'calibration_config', '--calibration-config'
    )
    _append_optional(context, arguments, 'output', '--output')
    _append_optional(context, arguments, 'calib_dir', '--calib-dir')
    _append_optional(context, arguments, 'min_captures', '--min-captures')
    calibrator = Node(
        package='the_calibrator',
        executable='intrinsic_calibrator',
        name='the_calibrator_intrinsic',
        output='screen',
        arguments=arguments,
    )
    stop_when_calibrator_exits = RegisterEventHandler(
        OnProcessExit(
            target_action=calibrator,
            on_exit=[
                EmitEvent(event=Shutdown(reason='intrinsic session exited'))
            ],
        )
    )
    return [camera, calibrator, stop_when_calibrator_exits]


def generate_launch_description():
    """Create the one-command camera and intrinsic workflow."""
    return LaunchDescription([
        DeclareLaunchArgument('device', default_value='/dev/video2'),
        DeclareLaunchArgument(
            'target',
            default_value='checkerboard',
            choices=['checkerboard', 'charuco'],
        ),
        DeclareLaunchArgument('sensors_config', default_value=''),
        DeclareLaunchArgument('calibration_config', default_value=''),
        DeclareLaunchArgument('output', default_value=''),
        DeclareLaunchArgument('calib_dir', default_value=''),
        DeclareLaunchArgument('min_captures', default_value=''),
        OpaqueFunction(function=_bringup),
    ])
