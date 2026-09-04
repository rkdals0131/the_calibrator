"""Run both cameras and publish camera-LiDAR projection debug images."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from the_calibrator.config.loader import load_config_set
from the_calibrator.storage.artifacts import bound_artifact, load_latest_run
from the_calibrator.storage.calibration_paths import calibration_root


def _value(context, name: str) -> str:
    return LaunchConfiguration(name).perform(context)


def _runtime_nodes(context):
    common_arguments = [
        '--publish-hz', _value(context, 'publish_hz'),
        '--color-transformer', _value(context, 'color_transformer'),
        '--y-min-value', _value(context, 'y_min_value'),
        '--y-max-value', _value(context, 'y_max_value'),
    ]
    for launch_name, cli_name in (
        ('sensors_config', '--sensors-config'),
        ('calibration_config', '--calibration-config'),
        ('calib_dir', '--calib-dir'),
    ):
        value = _value(context, launch_name)
        if value:
            common_arguments.extend([cli_name, value])

    configs = load_config_set(
        sensors_path=_value(context, 'sensors_config') or None,
        calibration_path=_value(context, 'calibration_config') or None,
        calib_dir=_value(context, 'calib_dir') or None,
    )
    images = configs.sensors.get('images', {})
    transport = str(images.get('image_transport', 'raw'))
    usb_cam_config = Path(get_package_share_directory('usb_cam')) / 'config'
    calib_root = calibration_root(configs.sensors)

    camera_nodes = []
    for camera, device_argument, params_file in (
        ('left', 'left_device', 'params_left.yaml'),
        ('right', 'right_device', 'params_right.yaml'),
    ):
        camera_config = images.get(camera, {})
        base_topic = f'/perception/camera/{camera}/source'
        intrinsic_run = load_latest_run(calib_root, camera, 'intrinsic')
        intrinsic_path = bound_artifact(
            intrinsic_run, 'intrinsic_artifact', 'intrinsic_sha256'
        ).resolve()
        parameters = {
            'video_device': ParameterValue(
                _value(context, device_argument), value_type=str
            ),
            'camera_name': f'{camera}_source_camera',
            'camera_info_url': ParameterValue(
                intrinsic_path.as_uri(), value_type=str
            ),
            'frame_id': str(
                camera_config.get(
                    'optical_frame', f'{camera}_cam_optical_frame'
                )
            ),
        }
        if transport == 'raw':
            parameters['pixel_format'] = 'mjpeg2rgb'
        camera_nodes.append(Node(
            package='usb_cam',
            executable='usb_cam_node_exe',
            name=f'{camera}_source_camera',
            output='screen',
            parameters=[usb_cam_config / params_file, parameters],
            remappings=[
                (
                    'image_raw',
                    str(camera_config.get('raw_topic', f'{base_topic}/image_raw')),
                ),
                (
                    'image_raw/compressed',
                    str(camera_config.get(
                        'compressed_topic', f'{base_topic}/image_raw/compressed'
                    )),
                ),
                (
                    'camera_info',
                    str(camera_config.get(
                        'camera_info_topic', f'{base_topic}/camera_info'
                    )),
                ),
            ],
        ))

    debug_nodes = [
        Node(
            package='the_calibrator',
            executable='projection_debugger',
            name=f'the_calibrator_projection_debug_{camera}',
            output='screen',
            arguments=['--camera', camera, *common_arguments],
        )
        for camera in ('left', 'right')
    ]
    return [*camera_nodes, *debug_nodes]


def generate_launch_description():
    """Launch both cameras and projection publishers; LiDAR stays external."""
    return LaunchDescription([
        DeclareLaunchArgument('left_device', default_value='/dev/video2'),
        DeclareLaunchArgument('right_device', default_value='/dev/video4'),
        DeclareLaunchArgument('publish_hz', default_value='0'),
        DeclareLaunchArgument(
            'color_transformer', default_value='Y',
            choices=['intensity', 'Y'],
        ),
        DeclareLaunchArgument('y_min_value', default_value='-1.85'),
        DeclareLaunchArgument('y_max_value', default_value='7.3'),
        DeclareLaunchArgument('sensors_config', default_value=''),
        DeclareLaunchArgument('calibration_config', default_value=''),
        DeclareLaunchArgument('calib_dir', default_value=''),
        OpaqueFunction(function=_runtime_nodes),
    ])
