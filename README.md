# the_calibrator

ROS 2 Humble용 카메라-라이다 캘리브레이션/렌즈 셋업 통합 툴입니다.

`the_calibrator`는 주행 중 perception node가 아니라, 센서 장착 후 오프라인에서 다음 작업을 한 번에 처리하기 위한 동아리 전용 도구입니다.

- ChArUco 기반 카메라 intrinsic calibration
- 수동 가변초점/가변화각 렌즈의 focus score와 approximate FOV 모니터링
- 좌/우 카메라 + LiDAR 동기 snapshot 저장
- 이미지 2D 점과 LiDAR 3D 점 수동 대응점 기반 camera-LiDAR extrinsic calibration
- LiDAR point projection overlay 검증 이미지 저장 및 ROS 2 topic 발행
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
```

launch는 기본적으로 세 개 config를 읽습니다.

```text
config/sensors.yaml
config/calibration.yaml
config/vehicle_view.yaml
```

GUI 안에서 config를 수정하지 않습니다. 동아리원은 config 파일을 직접 수정한 뒤 launch하는 방식으로 사용합니다.

---

## Main GUI tabs

### 1. Live Focus / FOV

목적: 렌즈 줌링/포커스링을 손으로 돌리면서 초점과 대략적인 화각을 확인합니다.

표시값:

- left/right live image
- ChArUco detection overlay
- focus score, 높을수록 좋음
- focus score time plot
- `fx`, `fy`, `f_avg` in pixel
- HFOV, VFOV, diagonal FOV
- ChArUco visible/last valid 상태
- ChArUco가 안 보이면 FOV/focal은 last valid hold, focus score는 image 전체 기준으로 계속 업데이트

### 2. Intrinsic

목적: 각 카메라별 ChArUco intrinsic calibration을 수행합니다.

기본 모델:

- primary: pinhole + `plumb_bob`
- secondary: fisheye 병렬 계산 후 RMS 비교 표시

표시값:

- RMS reprojection error
- valid image count
- corner coverage heatmap
- 결과 accept/warning label

### 3. Snapshot

목적: extrinsic calibration에 쓸 좌/우 이미지와 LiDAR cloud를 동기화하여 저장합니다.

저장 포맷:

- image: `.png` 기본, `.jpg` 선택 가능
- point cloud: `.pcd`
- metadata/index: `.yaml`

### 4. Extrinsic Picker

목적: 이미지 2D 점과 LiDAR 3D 점을 클릭하여 correspondence pair를 만들고 `T_camera_optical_from_lidar`를 계산합니다.

이미지 picker:

- wheel zoom
- pan
- crosshair/loupe
- undo/redo
- delete selected point
- point number 표시

LiDAR picker:

- Open3D 기반
- 좌클릭 select
- 우클릭 deselect
- `+` / `-` 로 point size 1씩 조절
- 선택한 단일 point 사용
- pair table 표시

### 5. Projection Verify

목적: 계산된 extrinsic으로 LiDAR point를 카메라 이미지에 투영하여 육안 검증합니다.

출력:

- overlay image 저장
- overlay image ROS 2 topic 발행
- selected pair reprojection error table
- mean/median/max reprojection error 저장

### 6. FOV Simulator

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
- ApproximateTimeSynchronizer 연결
- GUI 기본 shell와 tab 구성

### Phase 2. Focus/FOV tuner

- ChArUco detection
- focus objective function
- live plot
- approximate `fx/fy/FOV` estimator
- FOV simulator tab

### Phase 3. Intrinsic calibration

- live frame capture
- pinhole/plumb_bob calibration
- fisheye candidate calibration
- RMS/count/coverage heatmap 표시
- camera_info 호환 YAML 저장

### Phase 4. Snapshot storage

- 좌/우 image + cloud synchronized capture
- flat timestamp file 저장
- PCD/YAML index 저장

### Phase 5. Extrinsic picker

- image picker
- Open3D point picker
- correspondence pair table
- solvePnP 기반 extrinsic 계산
- YAML 저장

### Phase 6. Projection verify

- LiDAR point projection overlay
- overlay image 저장
- debug image topic 발행
- selected point error table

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
