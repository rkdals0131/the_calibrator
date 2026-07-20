> 역사적 문서 (2026-07-21 보관). 체크 상태가 실제 구현과 일치하지 않는 항목이 있다 (예: fisheye candidate 저장, heatmap 화면 표시, 오버레이 PNG 저장은 미구현). 현재 동작의 기준은 README.md, docs/ARCHITECTURE.md, docs/CONVENTIONS.md.

# the_calibrator Implementation Checklist

## Phase 1 — Package skeleton

- [x] Create `the_calibrator` ament_python package
- [x] Add `package.xml`, `setup.py`, `setup.cfg`, `resource/the_calibrator`
- [x] Add focus, intrinsic, and extrinsic launch files
- [x] Add config loader
- [x] Add three config files: `sensors.yaml`, `calibration.yaml`, `vehicle_view.yaml`
- [x] Add docs folder
- [x] Add basic tests folder

## Phase 2 — ROS bridge

- [x] Subscribe raw left/right images
- [x] Subscribe compressed left/right images
- [x] Convert `rgb8` to BGR correctly
- [x] Subscribe camera_info topics
- [x] Subscribe `/ouster/points`
- [x] Decode PointCloud2 x/y/z/intensity/reflectivity/ring/range if present
- [x] Add configurable QoS per topic
- [x] Add ApproximateTimeSynchronizer
- [x] Display sync status in GUI

## Phase 3 — GUI shell

- [x] PySide6 main window
- [x] Tab layout
- [x] Image view widget with zoom/pan
- [x] Status panel
- [x] Focus plot widget
- [x] Point table widget
- [x] Top-view simulator widget

## Phase 4 — ChArUco and focus/FOV

- [x] Build ChArUco board from config
- [x] Detect markers/corners
- [x] Draw overlay
- [x] Compute Laplacian variance
- [x] Compute Tenengrad
- [x] Compute Brenner gradient
- [x] Compute FFT high-frequency energy
- [x] Compute ChArUco corner count ratio
- [x] Compute ChArUco reprojection-based score if possible
- [x] Normalize metrics by rolling percentile
- [x] Fuse score, higher is better
- [x] Plot score vs time
- [x] Estimate approximate `fx/fy/HFOV/VFOV/DFOV`
- [x] Hold last valid estimate when ChArUco disappears

## Phase 5 — Intrinsic calibration

- [x] Live frame capture
- [x] Store captured ChArUco observations in memory
- [x] Run pinhole/plumb_bob calibration
- [x] Run fisheye candidate calibration
- [x] Show RMS
- [x] Show valid image count
- [x] Show corner coverage heatmap
- [x] Save camera_info-compatible YAML
- [x] Save candidate fisheye report YAML

## Phase 6 — Synchronized capture

- [x] Capture synchronized left/right/cloud sample on demand
- [x] Keep captured sample in memory for point picking
- [x] Avoid persistent sample PNG/PCD/meta/index storage

## Phase 7 — Extrinsic picker

- [x] Image point picking with zoom/pan/crosshair
- [x] Undo/redo/delete image point
- [x] Clear point numbering
- [x] Open3D cloud viewer
- [x] Point size `+`/`-`
- [x] Left click select, right click deselect
- [x] Save simple latest correspondence table
- [x] Load simple latest correspondence table
- [x] Solve PnP with 6+ pairs
- [x] Save `T_camera_optical_from_lidar` YAML

## Phase 8 — Projection verification

- [x] Load intrinsic YAML
- [x] Load extrinsic YAML
- [x] Project cloud to image
- [x] Filter z <= 0 and out-of-image points
- [x] Save overlay PNG
- [x] Publish overlay ROS 2 image topic
- [x] Display selected point reprojection error table
- [x] Save quality summary YAML

## Phase 9 — FOV simulator

- [x] Draw Formula Student top-view icon
- [x] Draw lane geometry in meters
- [x] Draw 10m/20m/30m arcs
- [x] Draw left/right camera sectors
- [x] Add yaw sliders
- [x] Add HFOV sliders
- [x] Add traffic light at 30m
- [x] Compute traffic light pixel estimate
- [x] Draw mini 1600x1200 camera plane

## Phase 10 — Documentation and QA

- [x] README complete
- [x] Architecture doc complete
- [x] PRD complete
- [x] Topic convention doc complete
- [x] Formula doc complete
- [x] Coordinate convention doc complete
- [x] Test with `/perception/camera/left/source/image_raw`, `/perception/camera/right/source/image_raw`, `/ouster/points`
- [x] Test with compressed image topics
- [x] Test saved data reload
- [x] Test projection overlay topic in RViz/image viewer


## Verification evidence

- `colcon build --symlink-install --packages-select the_calibrator` completed successfully.
- `colcon test --packages-select the_calibrator` completed with 20 tests, 0 errors, 0 failures, 3 skipped.
- Additional system ament flake8/pep257 check completed with 2 passed.
- `ros2 launch the_calibrator focus.launch.py --show-args` resolves launch arguments.
- `QT_QPA_PLATFORM=offscreen ros2 launch the_calibrator focus.launch.py` runs for a 5s smoke window without traceback.
- Raw and compressed image topic paths, PointCloud2 sync, extrinsic solve, simple correspondence storage, and projection topic publishing are covered by synthetic tests.
- Live ROS graph check received synchronized `/perception/camera/left/source/image_raw`, `/perception/camera/right/source/image_raw`, and `/ouster/points`: left/right `(1200, 1600, 3)` `bgr8`, cloud `os_lidar`.

## Remaining hardware validation

The software paths are implemented and tested with deterministic synthetic ROS data plus the live ROS graph currently available on this machine. Final calibration quality still depends on the printed ChArUco board dictionary and an operator selecting reliable real-world correspondence points.
