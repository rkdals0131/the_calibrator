# the_calibrator

ROS 2 Humble용 카메라-라이다 캘리브레이션/렌즈 셋업 툴 모음입니다.

`the_calibrator`는 주행 중 perception node가 아니라, 센서 장착 후 오프라인에서 작업별로 실행하는 동아리 전용 도구입니다.

- ChArUco 기반 카메라 intrinsic calibration
- OpenCV/V4L2 기반 live focus 모니터링
- 좌/우 카메라 + LiDAR 동기 샘플 저장
- 이미지 2D 점과 LiDAR 3D 점 수동 대응점 기반 extrinsic calibration
- Formula Student 차량 top-view 기반 FOV/차선/신호등 스케일 시뮬레이터

> 실제 ROS 2 package name은 소문자 컨벤션에 맞춰 `the_calibrator`를 사용합니다. 프로젝트 표시명이나 저장소명은 필요하면 `the_Calibrator`로 둘 수 있습니다.

---

## Target Environment

- OS: Ubuntu 22.04
- ROS 2: Humble
- Build type: `ament_python`
- 실행 방식: native only, Docker 사용하지 않음
- Python dependency 관리: `uv` 권장

ROS 2 apt 패키지의 `rclpy`, `sensor_msgs`, `cv_bridge` 등을 uv venv 안에서 쓰려면 다음처럼 system site packages를 보이게 만드는 방식을 권장합니다.

```bash
uv venv --system-site-packages .venv
source .venv/bin/activate
```

---

## Recommended topic convention

현재 샘플 토픽은 다음과 같습니다.

```text
/left/image_raw     sensor_msgs/msg/Image, 800x600, rgb8
/right/image_raw    sensor_msgs/msg/Image, 800x600, rgb8
/ouster/points      sensor_msgs/msg/PointCloud2, frame_id=os_lidar
```

최종 네임스페이스는 아래 형태를 권장합니다.

```text
/perception/camera/left/image_raw
/perception/camera/left/image_raw/compressed
/perception/camera/left/camera_info

/perception/camera/right/image_raw
/perception/camera/right/image_raw/compressed
/perception/camera/right/camera_info

/ouster/points
```

`/perception/camera/image_raw/left`보다 `/perception/camera/left/image_raw`가 낫습니다. 한 카메라의 raw image, compressed image, camera_info가 같은 namespace 아래에 모이기 때문입니다.

---

## Quick start

```bash
cd ~/ros2_ws/src
# repo clone 후
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select the_calibrator
source install/setup.bash

ros2 launch the_calibrator calibrator_gui.launch.py

# 또는 작업별 실행
ros2 run the_calibrator live_focus_fov
ros2 run the_calibrator intrinsic_calibrator --camera left
ros2 run the_calibrator extrinsic_calibrator --camera left
```

launch는 기본적으로 세 개 config를 읽습니다.

```text
config/sensors.yaml
config/calibration.yaml
config/vehicle_view.yaml
```

GUI 안에서 config를 수정하지 않습니다. 동아리원은 config 파일을 직접 수정한 뒤 launch하는 방식으로 사용합니다.

---

## Tools

### 1. `calibrator_gui`

GUI는 이제 두 탭만 제공합니다.

- `Live Focus / FOV`: V4L2 카메라를 OpenCV로 직접 읽어 focus score와 ChArUco overlay를 표시합니다.
- `FOV Simulator`: 차량 top-view, HFOV/yaw slider, 신호등 픽셀 크기 근사를 표시합니다.

### 2. `live_focus_fov`

목적: 렌즈 줌링/포커스링을 손으로 돌리면서 초점을 빠르게 확인합니다. ROS topic을 거치지 않고 V4L2 장치를 직접 열기 때문에 프레임레이트를 우선합니다.

기본 설정:

- `/dev/video0`, `/dev/video1`
- 800x600
- MJPG
- 60 FPS 요청
- 실제 negotiated resolution/FPS/FOURCC 화면 표시

표시값:

- left/right live image
- ChArUco detection overlay
- focus score, 높을수록 좋음
- measured display FPS
- ChArUco visible 상태

### 3. `intrinsic_calibrator`

목적: 각 카메라별 ChArUco intrinsic calibration을 OpenCV 창에서 수행합니다.
기본 입력은 `config/sensors.yaml`의 `images.v4l2.<camera>` 장치입니다.

사용 예:

```bash
ros2 run the_calibrator intrinsic_calibrator --camera left
ros2 run the_calibrator intrinsic_calibrator --camera right
ros2 run the_calibrator intrinsic_calibrator --camera left --device /dev/video4
```

ROS image topic으로 강제로 실행하려면 `--source ros`를 붙입니다.

단축키:

- `space`/`c`: 현재 유효한 ChArUco frame 캡처
- `u`: 마지막 캡처 취소
- `s`: 계산 후 YAML 저장
- `q`/`esc`: 종료

### 4. `extrinsic_calibrator`

목적: extrinsic calibration을 한 도구 안에서 진행합니다.

흐름:

1. 선택한 카메라의 live image를 OpenCV 창에 표시합니다.
2. `space`/`c`를 누르면 좌/우 이미지와 LiDAR cloud의 동기화 sample을 저장합니다.
3. 캡처 직후 같은 이미지에서 pixel point를 찍습니다.
4. 이어서 Open3D 창에서 같은 순서로 LiDAR point를 찍습니다.
5. 대응쌍은 같은 correspondence YAML 아래에 바로 누적 저장됩니다.
6. 충분히 모이면 live 창에서 `s`를 눌러 현재 YAML로 solvePnP를 실행합니다.

Live 창 단축키:

- `space`/`c`: synchronized sample 캡처 후 2D/3D point picking 시작
- `s`: 현재 correspondence YAML로 extrinsic 계산 및 저장
- `q`/`esc`: 종료

Image picker:

- 좌클릭: pixel point 추가
- wheel: zoom
- 우클릭/중클릭 drag: pan
- `u`: undo
- `r`: redo
- `q`/`esc`: 완료

LiDAR picker:

- Open3D `VisualizerWithEditing`
- shift + left click: point 선택
- shift + right click: 마지막 선택 취소
- `q`/`esc`: 완료

출력:

- sample PNG/PCD/YAML metadata
- 누적 correspondence YAML
- `T_camera_optical_from_lidar`
- legacy 호환 `extrinsic_matrix`
- mean/max reprojection error

이미 만들어 둔 correspondence YAML만 다시 풀고 싶으면:

```bash
ros2 run the_calibrator extrinsic_calibrator --camera left --solve-only
```

### 5. `fov_simulator`

목적: 카메라 화각, 카메라 사이각, 차선폭, 30m 전방 신호등 스케일을 직관적으로 확인합니다.

표시:

- Formula Student 차량 top-view icon
- 좌/우 카메라 위치, baseline 0.08m
- 좌/우 카메라 yaw slider
- 좌/우 HFOV slider
- 실제 스케일 lane width
- 10m/20m/30m range arc
- 30m 전방 신호등 geometry
- 현재 HFOV에서 신호등이 800x600 이미지에서 대략 몇 픽셀로 보이는지

픽셀 크기 근사는 다음 공식을 사용합니다.

```text
fx = image_width / (2 * tan(HFOV / 2))
object_size_px ~= fx * object_size_m / distance_m
```

예를 들어 등화 원형 렌즈 지름을 0.3m, 거리를 30m로 두면 `diameter_px ~= fx * 0.01`입니다.

---

## Default board config

```yaml
charuco:
  squares_x: 7
  squares_y: 11
  square_length_m: 0.06
  marker_length_m: 0.045
  dictionary: DICT_5X5_100  # TODO: 실제 출력 보드 dictionary count 확인 필요
```

사용자 입력으로 확정된 것은 `5x5` 계열이라는 점입니다. OpenCV dictionary는 `DICT_5X5_50`, `DICT_5X5_100`, `DICT_5X5_250`, `DICT_5X5_1000`처럼 marker 개수 suffix가 있으므로 실제 보드 생성 파일 또는 검출 테스트로 최종 확정합니다.

---

## Default frames

```text
left camera optical frame:  left_cam_optical_frame
right camera optical frame: right_cam_optical_frame
LiDAR cloud frame:          os_lidar, from /ouster/points header.frame_id
Preferred base LiDAR frame: os_sensor, if TF os_sensor <-> os_lidar is available
```

extrinsic 계산은 선택한 point cloud의 실제 `header.frame_id`를 source frame으로 사용합니다. 현재 샘플 기준 `/ouster/points`는 `os_lidar`입니다. `os_sensor` 기준 transform이 필요하면 TF tree에서 `os_sensor -> os_lidar`를 읽어 합성합니다. TF가 없으면 임의로 변환하지 않습니다.

---

## Output files

```text
calib_data/
  current/
    index.yaml
    000001_1779849365.300071_left.png
    000001_1779849365.300071_right.png
    000001_1779849365.300071_cloud.pcd
    000001_1779849365.300071_meta.yaml

outputs/
  intrinsics/
    left_camera_intrinsic.yaml
    right_camera_intrinsic.yaml
    left_camera_intrinsic_fisheye_candidate.yaml
    right_camera_intrinsic_fisheye_candidate.yaml

  extrinsics/
    left_cam_from_os_lidar.yaml
    right_cam_from_os_lidar.yaml
    correspondence_left.yaml
    correspondence_right.yaml

  verification/
    left_projection_000001.png
    right_projection_000001.png
```

`calib_data/current`는 마지막 작업 세션을 바로 보기 쉽게 하기 위한 폴더입니다. 안전을 위해 새 GUI launch 시 기존 `current`는 삭제하지 않고 `calib_data/archive/<timestamp>`로 옮기는 정책을 기본값으로 둡니다.

---

## Development phases

### Phase 1. Skeleton + config + live subscriber

- `ament_python` package 생성
- config 3개 로딩
- raw/compressed image decode
- PointCloud2 decode
- ApproximateTimeSynchronizer 연결은 sample capture CLI에서 사용
- GUI 기본 shell은 live focus/FOV와 FOV simulator만 유지

### Phase 2. Focus/FOV tuner

- ChArUco detection
- focus objective function
- V4L2/OpenCV direct capture
- gamma/EMA 보정 focus score
- FOV simulator tab

### Phase 3. Intrinsic calibration

- ROS2/OpenCV 창 기반 live frame capture
- pinhole/plumb_bob calibration
- RMS/count/coverage heatmap 저장
- camera_info 호환 YAML 저장

### Phase 4. Integrated sample storage

- `extrinsic_calibrator` 안에서 좌/우 image + cloud synchronized capture
- flat timestamp file 저장
- PCD/YAML index 저장

### Phase 5. Integrated extrinsic calibration

- live image preview
- capture-to-pick workflow
- OpenCV image picker with zoom/pan/undo/redo
- Open3D point picker
- correspondence YAML append
- solvePnP 기반 extrinsic 계산
- YAML 저장

---

## Non-goals

- 주행 중 perception pipeline 대체
- online calibration 자동화
- focus best frame 자동 저장
- GUI 안에서 config 파일 수정
- rqt plugin
- Docker 지원
- 수동 대응점 이후 transform slider 미세조정

---

## License note

기존 `ros2_camera_lidar_fusion` 코드를 일부 가져오는 경우 원 라이선스와 출처를 `NOTICE` 또는 `docs/REFERENCES.md`에 남깁니다. 새 구조는 모듈형으로 정리하되, 필요한 로직은 재사용할 수 있습니다.
