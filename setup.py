"""Package and install the calibration command-line tools."""

from glob import glob

from setuptools import find_packages, setup

package_name = 'the_calibrator'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/docs', glob('docs/*.md')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='user1',
    maintainer_email='kikiws70@gmail.com',
    description='Offline camera and LiDAR calibration tools for Formula Student AVs.',
    license='Apache-2.0',
    extras_require={
        'gui': [
            'PySide6',
        ],
        'extrinsic-picker': [
            'open3d',
        ],
        'dev': [
            'pytest',
            'ruff',
        ],
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'calibrator_gui = the_calibrator.app.gui_main:main',
            'live_focus_fov = the_calibrator.tools.live_focus_fov:main',
            'fov_simulator = the_calibrator.tools.fov_simulator:main',
            'intrinsic_calibrator = the_calibrator.tools.intrinsic_calibrator:main',
            'stereo_calibrator = the_calibrator.tools.stereo_calibrator:main',
            'extrinsic_calibrator = the_calibrator.tools.extrinsic_calibrator:main',
            'projection_debugger = the_calibrator.tools.projection_debugger:main',
            'calib_home = the_calibrator.tools.calib_home:main',
        ],
    },
)
