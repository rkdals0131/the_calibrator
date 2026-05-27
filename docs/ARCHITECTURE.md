# the_calibrator Architecture Draft

## 1. Design goals

`the_calibrator`는 ROS 2 Humble에서 동작하는 offline calibration toolset입니다. 핵심 목표는 다음과 같습니다.

1. 카메라 intrinsic calibration을 ChArUco 기반으로 수행한다.
2. 수동 줌/포커스 렌즈 세팅 중 V4L2/OpenCV 기반 focus score를 실시간으로 보여준다.
3. 좌/우 카메라 image와 Ouster LiDAR PointCloud2를 timestamp 기준으로 동기화해 저장한다.
4. 저장된 sample에서 이미지 2D 점과 LiDAR 3D 점을 찍고 camera-LiDAR extrinsic을 계산한다.
5. Formula Student 차량 top-view와 차선/신호등 스케일 simulator로 카메라 배치 감을 제공한다.

---

## 2. High-level architecture

작업별 도구로 분리하고, GUI는 렌즈 세팅과 FOV simulator만 제공합니다.

```text
ros2 launch the_calibrator focus.launch.py
ros2 launch the_calibrator intrinsic.launch.py camera:=left
ros2 launch the_calibrator extrinsic.launch.py camera:=left
```

내부 구조:

```text
Tool entry points
├── PySide6 utility GUI
│   ├── Live Focus / FOV
│   └── FOV Simulator
├── ROS Bridge Worker
│   ├── Image subscribers: raw or compressed
│   ├── PointCloud2 subscriber
│   └── Approximate synchronizer for extrinsic capture
│
├── Calibration Core
│   ├── ChArUco detector
│   ├── Focus scorer
│   ├── FOV estimator
│   ├── Intrinsic calibrator
│   ├── Extrinsic solver
│   └── Projection engine
│
├── Storage Layer
│   ├── session/current manager
│   ├── image writer
│   ├── pcd writer
│   ├── yaml writer
│   └── correspondence writer
│
└── Video Layer
    └── OpenCV/V4L2 capture for live_focus_fov
```

캘리브레이션 로직은 OpenCV/Open3D 창 기반 CLI에서 실행하고, 핵심 계산 로직은 headless test가 가능하도록 GUI와 분리합니다.

---

## 3. Proposed package tree

```text
the_calibrator/
├── package.xml
├── setup.py
├── setup.cfg
├── resource/
│   └── the_calibrator
├── launch/
│   ├── focus.launch.py
│   ├── intrinsic.launch.py
│   └── extrinsic.launch.py
├── config/
│   ├── sensors.yaml
│   ├── calibration.yaml
│   └── vehicle_view.yaml
├── docs/
│   ├── PRD.md
│   ├── ARCHITECTURE.md
│   ├── CHECKLIST.md
│   ├── TOPIC_CONVENTIONS.md
│   └── FORMULAS.md
├── the_calibrator/
│   ├── __init__.py
│   ├── app/
│   │   ├── gui_main.py
│   │   ├── app_state.py
│   │   └── theme.py
│   ├── ros/
│   │   ├── ros_bridge.py
│   │   ├── qos.py
│   │   ├── image_subscriber.py
│   │   ├── compressed_image_subscriber.py
│   │   ├── pointcloud_subscriber.py
│   │   └── projection_publisher.py
│   ├── charuco/
│   │   ├── board.py
│   │   ├── detector.py
│   │   └── quality.py
│   ├── focus/
│   │   ├── metrics.py
│   │   ├── normalizer.py
│   │   └── scorer.py
│   ├── calibration/
│   │   ├── intrinsic.py
│   │   ├── fisheye_candidate.py
│   │   ├── focal_fov_estimator.py
│   │   ├── extrinsic.py
│   │   └── projection.py
│   ├── pointcloud/
│   │   ├── pointcloud2_decode.py
│   │   ├── pcd_io.py
│   │   ├── filters.py
│   │   └── board_plane.py
│   ├── storage/
│   │   ├── session.py
│   │   ├── snapshot.py
│   │   └── yaml_io.py
│   ├── tools/
│   │   ├── live_focus_fov.py
│   │   ├── fov_simulator.py
│   │   ├── intrinsic_calibrator.py
│   │   └── extrinsic_calibrator.py
│   ├── video/
│   │   └── v4l2_capture.py
│   ├── gui/
│   │   ├── widgets/
│   │   │   ├── image_view.py
│   │   │   ├── plot_widget.py
│   │   │   ├── top_view_widget.py
│   │   │   └── status_panel.py
│   │   ├── tabs/
│   │   │   ├── focus_fov_tab.py
│   │   │   └── fov_simulator_tab.py
│   └── config/
│       ├── schema.py
│       └── loader.py
└── tests/
    ├── test_focus_metrics.py
    ├── test_projection.py
    ├── test_yaml_io.py
    └── test_pointcloud2_decode.py
```

---

## 4. Config split

사용자가 원한 대로 config는 최대 3개로 제한합니다.

### 4.1 `config/sensors.yaml`

- topic names
- frame names
- image transport mode
- encoding assumptions
- QoS
- synchronization tolerance
- storage paths

### 4.2 `config/calibration.yaml`

- ChArUco board parameters
- intrinsic model options
- focus score weights
- extrinsic solver options
- projection filter options

### 4.3 `config/vehicle_view.yaml`

- vehicle dimensions
- camera baseline and nominal mount positions
- lane width
- signal light dimensions
- FOV simulator slider ranges

---

## 5. ROS I/O design

### 5.1 Inputs

```text
left_image_topic:  /perception/camera/left/image_raw
right_image_topic: /perception/camera/right/image_raw
left_info_topic:   /perception/camera/left/camera_info
right_info_topic:  /perception/camera/right/camera_info
lidar_topic:       /ouster/points
```

For current test data:

```text
/left/image_raw
/right/image_raw
/ouster/points
```

### 5.2 Raw and compressed image support

`image_transport` style topic layout is supported at config level.

```yaml
image_transport: raw        # raw | compressed
left_image_topic: /perception/camera/left/image_raw
```

If `image_transport=compressed`, subscribe to:

```text
/perception/camera/left/image_raw/compressed
/perception/camera/right/image_raw/compressed
```

Python implementation can directly subscribe to `sensor_msgs/msg/CompressedImage` and use `cv2.imdecode`. For raw `sensor_msgs/msg/Image`, use `cv_bridge` and normalize to OpenCV BGR internally.

### 5.3 Encoding policy

Internal OpenCV image format is always `BGR uint8`.

Accepted raw encodings:

```text
rgb8 -> convert RGB to BGR
bgr8 -> keep
mono8 -> gray to BGR for overlay, gray for focus metrics
bgra8/rgba8 -> strip alpha, convert if needed
```

The GUI should expose a small status label:

```text
Input encoding: rgb8
Internal format: bgr8
```

This prevents RGB/BGR confusion.

### 5.4 Synchronization

Snapshot capture uses approximate timestamp synchronization over left image, right image, and LiDAR cloud.

Default:

```yaml
sync:
  queue_size: 20
  slop_sec: 0.05
```

Because Ouster point clouds are often BEST_EFFORT while camera publishers may be RELIABLE, QoS is configurable per input. The initial config should match observed publishers.

---

## 6. Focus scoring

Score is always “higher is better”.

### 6.1 Image-only metrics

Computed on the full image by default.

1. Laplacian variance
2. Tenengrad / Sobel gradient energy
3. Brenner gradient
4. FFT high-frequency energy

### 6.2 ChArUco-assisted metrics

Used only when ChArUco is detected.

5. ChArUco corner count ratio
6. subpixel/corner quality proxy
7. reprojection residual converted to positive score

### 6.3 Score fusion

Default weighting:

```text
image metrics:
  Laplacian variance: 0.35
  Tenengrad:          0.25
  Brenner:            0.10
  FFT high freq:      0.10

charuco metrics, if visible:
  corner count:       0.10
  corner quality:     0.05
  reproj score:       0.05
```

If ChArUco is not visible, ChArUco weights are dropped and image metric weights are renormalized.

Each raw metric is normalized by rolling robust min/max or rolling percentile so that the plot is useful during manual sweep.

```text
score_norm = clip((x - p05) / (p95 - p05 + eps), 0, 1)
```

---

## 7. Approximate focal/FOV estimator

This is a lens tuning helper, not the final intrinsic result.

### 7.1 Output

```text
fx_px
fy_px
f_avg_px
HFOV_deg
VFOV_deg
DFOV_deg
status: LIVE_CHARUCO | LAST_VALID | NO_ESTIMATE
```

### 7.2 Method

Preferred method:

1. Detect ChArUco corners.
2. Match detected 2D corners to known board coordinates.
3. Use current/previous intrinsic seed or image center principal point.
4. Use LiDAR-estimated board distance as a soft constraint.
5. Optimize `fx`, `fy`, `rvec`, `tvec` to reduce reprojection error.
6. Convert `fx/fy` to FOV.

Important limitation:

- Before camera-LiDAR extrinsic is known, LiDAR board distance is not exactly camera-to-board distance.
- The estimator is therefore approximate.
- After an extrinsic is available, the board plane can be transformed into camera frame and the FOV estimator can become more accurate.

### 7.3 FOV formula

```text
HFOV = 2 * atan(image_width  / (2 * fx))
VFOV = 2 * atan(image_height / (2 * fy))
DFOV = 2 * atan(diagonal_px / (2 * f_avg))
```

---

## 8. Intrinsic calibration

The operator-facing default reads the camera directly through OpenCV/V4L2
using `images.v4l2.<camera>` from `sensors.yaml`. ROS topic input is still
available for replay/debugging with `--source ros`.

### 8.1 Primary model

```text
pinhole + plumb_bob
K = [[fx, 0,  cx],
     [0,  fy, cy],
     [0,  0,  1]]
D = [k1, k2, p1, p2, k3]
```

### 8.2 Secondary candidate

Run fisheye calibration in parallel as a candidate report, not as default output. The GUI shows both RMS results. The saved default camera_info-compatible output remains pinhole/plumb_bob unless the user explicitly chooses fisheye.

### 8.3 Quality display

- RMS reprojection error
- valid image count
- corner coverage heatmap
- toggle overlay hotkey

Suggested label:

```text
RMS < 0.5 px: GOOD
0.5 <= RMS < 1.0 px: USABLE
RMS >= 1.0 px: CHECK AGAIN
```

---

## 9. Snapshot storage

### 9.1 Session policy

Use a flat current session folder:

```text
calib_data/current/
```

On launch:

- if empty: use as-is
- if non-empty: archive to `calib_data/archive/<timestamp>/` unless config says `overwrite_current: true`

### 9.2 File naming

```text
000001_1779849365.300071_left.png
000001_1779849365.300071_right.png
000001_1779849365.300071_cloud.pcd
000001_1779849365.300071_meta.yaml
```

`index.yaml` tracks all records.

### 9.3 Metadata

```yaml
id: 1
sync_stamp_sec: 1779849365.300071
left:
  path: 000001_1779849365.300071_left.png
  topic: /left/image_raw
  frame_id: camera_c
  stamp_sec: 1779849365.298419
right:
  path: 000001_1779849365.300071_right.png
  topic: /right/image_raw
  frame_id: camera_c
  stamp_sec: 1779849365.282143
cloud:
  path: 000001_1779849365.300071_cloud.pcd
  topic: /ouster/points
  frame_id: os_lidar
  stamp_sec: 1779849365.300071
```

---

## 10. Extrinsic calibration

### 10.1 Correspondence model

Each pair:

```yaml
- id: 0
  image_uv: [421.3, 233.8]
  lidar_xyz: [3.210, -0.440, 0.720]
  source: manual
```

Minimum: 6 pairs.
Recommended: 10+ pairs.

Allowed targets:

- ChArUco corners
- board outer corners
- board center or edge points
- environmental points, if reliable

### 10.2 Transform direction

Primary output:

```text
T_<camera_optical_frame>_from_<lidar_frame>
```

Example:

```text
T_left_cam_optical_frame_from_os_lidar
```

This maps LiDAR points into camera optical frame and can be used directly for projection.

```text
p_cam = R * p_lidar + t
```

If the final online pipeline wants TF from `os_sensor` instead of `os_lidar`, the tool composes the transform only when `T_os_lidar_from_os_sensor` is available through TF or config.

### 10.3 Solver

Initial implementation:

- OpenCV `solvePnP` with manually selected 3D-2D pairs
- optional RANSAC warning mode
- iterative refinement

No manual transform slider. If projection is bad, add or correct correspondences.

### 10.4 Verification

Output:

- overlay image
- projection debug image topic
- per selected point reprojection error
- mean/median/max reprojection error
- number of correspondences
- intrinsic file used
- snapshot id used

---

## 11. Projection overlay

Projection uses:

```text
p_cam = T_camera_from_lidar * p_lidar
u = fx * x/z + cx
v = fy * y/z + cy
```

Filter:

```text
z > min_depth_m
0 <= u < image_width
0 <= v < image_height
```

Default debug topics:

```text
/the_calibrator/projection/left/image
/the_calibrator/projection/right/image
```

---

## 12. FOV simulator

Use a custom PySide6 `QGraphicsView`/`QGraphicsScene` widget, not matplotlib.

### 12.1 Inputs

```yaml
vehicle:
  length_m: 2.8
  width_m: 1.4
  camera_baseline_m: 0.08

road:
  lane_width_m: 3.5
  lane_count_each_side: 1

traffic_light:
  distance_m: 30.0
  lamp_diameter_m: 0.30
  housing_width_m: 1.0
  housing_height_m: 0.45
```

### 12.2 Sliders

```text
left_yaw_deg
right_yaw_deg
left_hfov_deg
right_hfov_deg
range_m
```

### 12.3 Pixel-size simulator

Approximate object pixel size:

```text
fx = image_width / (2 * tan(HFOV / 2))
object_px = fx * object_m / distance_m
```

The simulator shows a mini 800x600 camera plane with the approximate traffic light footprint.

---

## 13. Future idea: one ChArUco seen by both cameras and LiDAR

This is useful, but should be treated as Phase 7 or experimental.

Possible workflow:

1. Left camera detects ChArUco pose: `T_left_cam_from_board`.
2. Right camera detects ChArUco pose: `T_right_cam_from_board`.
3. LiDAR segments board plane using intensity/reflectivity and geometry.
4. If board boundary/corners can be estimated in LiDAR, compute `T_lidar_from_board`.
5. Then derive camera-LiDAR extrinsics through the shared board frame.

Caution:

- LiDAR has sparse board observations, especially with 32-channel data.
- Plane alone gives normal and distance but not full in-plane rotation/translation.
- Intensity pattern may help, but robust automatic board corner extraction from LiDAR is not guaranteed.

Recommended path:

- MVP keeps manual point picking.
- Experimental tab can provide board plane detection and distance estimate for FOV tuning.
- Later, assisted extrinsic calibration can use ChArUco camera pose + LiDAR board plane as constraints.
