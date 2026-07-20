> 역사적 문서 (2026-07-21 보관). 현재 동작의 기준은 README.md, docs/ARCHITECTURE.md, docs/CONVENTIONS.md이며, 이 문서의 설정값·요구사항은 최신이 아닐 수 있다.

# the_calibrator PRD Draft

## 1. Product summary

`the_calibrator` is an offline ROS 2 Humble calibration toolset for a Formula Student autonomous vehicle. Camera lens tuning and FOV simulation remain in a small GUI, while intrinsic calibration, sample capture, point picking, and extrinsic solving run as separate `ros2 run` tools.

---

## 2. Users

Primary users:

- Student autonomous vehicle team members
- Members who understand ROS topics but should not need to modify calibration code
- Operators manually rotating zoom/focus rings and clicking calibration correspondences

---

## 3. Core requirements

### R1. Package and runtime

- Package name: `the_calibrator`
- Build type: `ament_python`
- ROS 2 distro: Humble
- OS: Ubuntu 22.04
- Native install only
- No Docker
- Not an rqt plugin

### R2. Input topics

Default current test topics:

```text
/perception/camera/left/source/image_raw
/perception/camera/right/source/image_raw
/ouster/points
```

Long-term recommended topics:

```text
/perception/camera/left/source/image_raw
/perception/camera/left/source/image_raw/compressed
/perception/camera/left/source/camera_info
/perception/camera/right/source/image_raw
/perception/camera/right/source/image_raw/compressed
/perception/camera/right/source/camera_info
/ouster/points
```

### R3. Camera support

- Primary workflow assumes two front cameras: left and right.
- Single-camera operation should still be possible by disabling one camera in config.
- Resolution fixed to 1600x1200 for this vehicle.
- Raw `rgb8` input and future compressed MJPEG/JPEG-like transport must both be supported.
- Internally normalize images to OpenCV BGR.

### R4. LiDAR support

- Default topic: `/ouster/points`
- Type: `sensor_msgs/msg/PointCloud2`
- Fields include at least x/y/z; intensity/reflectivity/ring/range may be used for visualization or experimental board-plane detection.
- Actual cloud frame should be read from `header.frame_id`, currently `os_lidar`.

### R5. ChArUco board

Known board config:

```text
squares_x = 7
squares_y = 11
square_length = 0.06 m
marker_length = 0.045 m
dictionary family = 5x5
```

Open item:

```text
Exact dictionary count: DICT_5X5_50 / 100 / 250 / 1000
```

### R6. Focus/FOV tuning

- Run through V4L2/OpenCV direct camera capture, not ROS image topics.
- Request 1600x1200 and 60 FPS or higher when supported by the camera.
- Show live focus score, higher is better.
- Show time plot.
- Use image-only metrics when ChArUco is not visible.
- Fuse ChArUco detection quality when visible.
- Use log compression, rolling percentile normalization, gamma, and EMA smoothing so score changes do not saturate too aggressively.
- No auto-save of best focus frame.

### R7. Intrinsic calibration

- Separate OpenCV-window tool launched with `ros2 launch the_calibrator intrinsic.launch.py`.
- Default input is direct V4L2/OpenCV capture from `images.v4l2.<camera>`.
- ROS image topic input remains available with `--source ros`.
- Primary output: pinhole + plumb_bob.
- Keyboard capture/save workflow: capture with `space`/`c`, undo with `u`, solve and save with `s`.
- Save RMS, valid image count, corner coverage heatmap, and camera_info-compatible YAML.
- Optional warning labels:
  - RMS < 0.5 px: good
  - RMS 0.5-1.0 px: usable
  - RMS > 1.0 px: check again

### R8. Synchronized capture

- No GUI snapshot tab.
- Synchronized sample capture is part of `ros2 launch the_calibrator extrinsic.launch.py`.
- Keep synchronized left image, right image, and LiDAR cloud only in memory while picking.
- Use approximate time synchronization.
- Do not persist sample PNG/PCD/meta/index files.

### R9. Extrinsic calibration

- One interactive OpenCV/Open3D tool handles live image preview, sample capture, point picking, correspondence latest save, and solve.
- Manual 2D image point ↔ 3D LiDAR point correspondence.
- Minimum 6 pairs, recommend 10+.
- Allow ChArUco points and arbitrary environmental points.
- Use Open3D for point cloud picker.
- Single point selection, no cluster average in MVP.
- Support image-point undo/redo, wheel zoom, and drag pan.
- Save camera-specific latest correspondences as `[x, y, z, u, v]` rows.
- Show point numbers clearly.
- Save primary transform from LiDAR frame to camera optical frame.

### R10. Projection verification

- Project LiDAR points onto image.
- Publish projection debug image topic.
- Save projection verification image.
- Show selected point reprojection errors as support information.
- Main acceptance is visual alignment, not RMS alone.

### R11. FOV simulator

- Vehicle top-view icon.
- Metric lane width.
- Camera baseline fixed default 0.08m.
- HFOV and yaw sliders.
- 30m traffic light object in scale.
- Approximate traffic light pixel footprint on 1600x1200 image.

---

## 4. Non-functional requirements

- GUI should remain responsive while ROS callbacks run.
- Heavy computations should run in worker threads.
- Config-driven behavior; no GUI config editor.
- All outputs must be easy to inspect with a normal file browser.
- Important calculations and coordinate conventions must be documented.
- Tests should cover projection math, YAML IO, focus metric normalization, and PointCloud2 parsing.

---

## 5. Acceptance checklist

A build is considered usable when:

- `ros2 launch the_calibrator focus.launch.py` opens the GUI.
- Left and right live images are displayed without RGB/BGR inversion.
- `/ouster/points` is received and a cloud summary is shown.
- Focus score increases/decreases sensibly as the focus ring is swept.
- ChArUco board is detected with the configured board parameters.
- Intrinsic calibration produces a camera_info-compatible YAML.
- Extrinsic capture keeps synchronized image/cloud samples in memory without raw file persistence.
- Extrinsic picker can create at least 6 correspondence pairs.
- Extrinsic solver saves a transform YAML.
- Projection overlay image is saved and published as a ROS 2 image topic.
- FOV simulator updates camera sectors and traffic light pixel estimate from sliders.
