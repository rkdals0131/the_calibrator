# the_calibrator PRD Draft

## 1. Product summary

`the_calibrator` is an offline ROS 2 Humble calibration workstation for a Formula Student autonomous vehicle. It integrates camera lens tuning, camera intrinsic calibration, camera-LiDAR extrinsic calibration, synchronized data capture, and projection verification into a single GUI.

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
/left/image_raw
/right/image_raw
/ouster/points
```

Long-term recommended topics:

```text
/perception/camera/left/image_raw
/perception/camera/left/image_raw/compressed
/perception/camera/left/camera_info
/perception/camera/right/image_raw
/perception/camera/right/image_raw/compressed
/perception/camera/right/camera_info
/ouster/points
```

### R3. Camera support

- Primary workflow assumes two front cameras: left and right.
- Single-camera operation should still be possible by disabling one camera in config.
- Resolution fixed to 800x600 for this vehicle.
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

- Show live focus score, higher is better.
- Show time plot.
- Use image-only metrics when ChArUco is not visible.
- Fuse ChArUco detection quality when visible.
- Show approximate `fx`, `fy`, HFOV, VFOV, diagonal FOV.
- Hold last valid FOV when ChArUco disappears.
- No auto-save of best focus frame.

### R7. Intrinsic calibration

- Live capture only.
- Primary output: pinhole + plumb_bob.
- Also compute fisheye candidate and show comparison.
- Show RMS, valid image count, corner coverage heatmap.
- Optional warning labels:
  - RMS < 0.5 px: good
  - RMS 0.5-1.0 px: usable
  - RMS > 1.0 px: check again

### R8. Snapshot storage

- Store synchronized left image, right image, and LiDAR cloud.
- Use approximate time synchronization.
- Store images as PNG by default.
- Store LiDAR as PCD.
- Store metadata and index as YAML.
- Use a flat current session folder.

### R9. Extrinsic calibration

- Manual 2D image point ↔ 3D LiDAR point correspondence.
- Minimum 6 pairs, recommend 10+.
- Allow ChArUco points and arbitrary environmental points.
- Use Open3D for point cloud picker.
- Single point selection, no cluster average in MVP.
- Support undo/redo/delete.
- Show point numbers clearly.
- Save correspondences.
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
- Approximate traffic light pixel footprint on 800x600 image.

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

- `ros2 launch the_calibrator calibrator_gui.launch.py` opens the GUI.
- Left and right live images are displayed without RGB/BGR inversion.
- `/ouster/points` is received and a cloud summary is shown.
- Focus score increases/decreases sensibly as the focus ring is swept.
- ChArUco board is detected with the configured board parameters.
- Intrinsic calibration produces a camera_info-compatible YAML.
- Snapshot button saves left image, right image, cloud PCD, and YAML metadata.
- Extrinsic picker can create at least 6 correspondence pairs.
- Extrinsic solver saves a transform YAML.
- Projection overlay image is saved and published as a ROS 2 image topic.
- FOV simulator updates camera sectors and traffic light pixel estimate from sliders.
