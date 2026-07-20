# 컨벤션 — 좌표 · 토픽 · 보드 · 수식 · 산출물

구 `COORDINATE_CONVENTIONS.md`, `TOPIC_CONVENTIONS.md`, `FORMULAS.md`의 활성 내용을 통합한 문서입니다. 보관본은 `docs/archive/`에만 둡니다.

## 1. 좌표와 변환 방향

camera–LiDAR extrinsic의 주 산출물:

```text
T_camera_optical_from_lidar
p_camera = R * p_lidar + t
```

source는 point cloud 좌표계, target은 선택 카메라 optical frame입니다. optical frame은 OpenCV/ROS optical 규약인 `x` 오른쪽, `y` 아래, `z` 전방을 사용합니다.

기본 frame:

```text
left target:   left_cam_optical_frame
right target:  right_cam_optical_frame
cloud source:  os_lidar
preferred LiDAR base: os_sensor
```

- `sensors.yaml`의 `lidar.expected_cloud_frame`과 live `PointCloud2.header.frame_id`가 같아야 sample을 받습니다.
- live image `header.frame_id`도 선택 카메라 `optical_frame`과 같아야 합니다.
- 빈 frame은 저장/투영하지 않습니다.
- `projection_debugger`는 live image/cloud frame을 extrinsic target/source와 다시 비교합니다.
- `os_sensor` 기준 결과가 필요해도 실제 TF가 없는 상태에서 임의 transform을 만들지 않습니다. 현재 도구는 TF 합성을 구현하지 않았습니다.

Stereo 방향:

```text
T_right_from_left
p_right = R_right_from_left * p_left + t_right_from_left
```

source는 `left_cam_optical_frame`, target은 `right_cam_optical_frame`입니다. `baseline_m`은 translation vector의 Euclidean norm입니다.

## 2. 토픽과 이미지 포맷

현행 config 기본 입력:

```text
/perception/camera/left/source/image_raw
/perception/camera/left/source/image_raw/compressed
/perception/camera/left/source/camera_info

/perception/camera/right/source/image_raw
/perception/camera/right/source/image_raw/compressed
/perception/camera/right/source/camera_info

/ouster/points
```

한 카메라의 raw/compressed/camera_info는 `/perception/camera/<side>/source/` 아래에 둡니다. `images.image_transport`가 `raw`면 `sensor_msgs/msg/Image`, `compressed`면 `sensor_msgs/msg/CompressedImage`를 구독합니다.

내부 이미지 표현은 OpenCV BGR `uint8`입니다. raw decoder는 `bgr8`, `rgb8`, `mono8`, `bgra8`, `rgba8`를 이 표현으로 정규화합니다.

Projection 출력:

```text
/the_calibrator/projection/left/image
/the_calibrator/projection/right/image
```

동기화 기본값은 approximate, queue 20, slop 0.05 s이며 도구/launch override가 없는 한 `sensors.yaml` 값을 사용합니다.

## 3. ChArUco 보드

`config/calibration.yaml`이 유일한 보드 규격입니다.

```yaml
charuco:
  squares_x: 11
  squares_y: 7
  square_length_m: 0.06
  marker_length_m: 0.045
  dictionary: DICT_5X5_50
  board_frame: charuco_board_cv
```

2026-06-01 실캘리 결과(RMS 0.556 px)에 사용한 규격입니다. `squares_x/y`, 길이, dictionary 중 하나라도 빠지면 config load 이후 board 생성 단계에서 실패합니다. 보드 출력물을 바꾸지 않고 이 값을 바꾸면 corner ID와 3D 좌표 대응이 깨집니다.

## 4. 이미지 해상도

- intrinsic session의 첫 accepted capture가 세션 해상도를 고정합니다.
- 이후 intrinsic capture 해상도가 바뀌면 해당 capture를 거부합니다.
- extrinsic은 accepted intrinsic 해상도와 picked image 해상도가 정확히 같아야 합니다.
- stereo는 left/right accepted intrinsic 해상도가 서로 같고, 양쪽 live image도 그 해상도여야 합니다.
- projection은 live image와 intrinsic 해상도가 다르면 기본 중단합니다.
- projection의 명시적 scaling override는 crop, letterbox, ROI가 전혀 없는 순수 resize에만 사용할 수 있습니다.

## 5. 투영과 오차

카메라 모델은 pinhole + `plumb_bob`입니다.

```text
K = [[fx, 0, cx],
     [0, fy, cy],
     [0,  0,  1]]
D = [k1, k2, p1, p2, k3, ...]
```

모든 calibration residual과 debug projection은 `cv2.projectPoints`를 거쳐 distortion을 포함합니다.

```text
p_camera = T_camera_optical_from_lidar * p_lidar
(u, v) = projectPoints(p_camera, K, D)
error_px = norm((u_observed, v_observed) - (u, v))
```

Cloud overlay는 `z > projection.min_depth_m`인 점 중 왜곡 적용 후 이미지 경계 안에 들어오는 점만 표시합니다.

Extrinsic quality 기본 gate:

```text
mean error <= 5 px
p95 error <= 8 px
inlier ratio >= 0.7
positive-depth ratio >= 1.0
```

threshold는 `config/calibration.yaml`이 진실 소스입니다. gate 통과는 자동 latest 승격의 충분조건이 아니며 review 창의 운영자 승인도 필요합니다.

## 6. Focus와 FOV

Focus score 방향은 항상 높을수록 좋습니다. spatial metric은 Laplacian variance, Tenengrad, Brenner이고 FFT high-frequency metric은 별도 rate로 갱신됩니다. ChArUco가 보이면 corner count/quality가 점수에 추가되고, 보이지 않으면 해당 가중치를 제외한 뒤 나머지를 정규화합니다.

FOV 수식:

```text
HFOV = 2 * atan(image_width  / (2 * fx))
VFOV = 2 * atan(image_height / (2 * fy))
DFOV = 2 * atan(diagonal_px  / (2 * f_avg))
```

FOV simulator의 물체 크기 근사:

```text
fx = image_width / (2 * tan(HFOV / 2))
object_size_px ~= fx * object_size_m / distance_m
```

이 근사는 렌즈/배치 판단 보조이며 캘리브레이션 산출물을 대체하지 않습니다.

## 7. run, 상태, provenance

Intrinsic/extrinsic run ID는 `<YYYYmmdd_HHMMSSffffff>_<camera>` 형식입니다. 파일명 정렬로 latest를 추론하지 않고 `latest/<camera>_<kind>.yaml` pointer를 사용합니다.

허용 상태:

```text
intrinsic: rejected | accepted
extrinsic: candidate | rejected | accepted
dashboard: OK | STALE | MISSING
```

- `accepted`: 품질 기준과 필요한 운영자 승인을 통과해 latest가 가리킬 수 있음
- `candidate`: 수치 품질은 통과했으나 운영자가 승격하지 않음
- `rejected`: 수치 품질 미달
- `STALE`: artifact는 있으나 quality, checksum, intrinsic freshness 등 때문에 기본 소비 불가

Extrinsic manifest는 사용한 intrinsic 복사본의 checksum을 갖습니다. accepted latest intrinsic이 바뀌면 기존 extrinsic은 STALE입니다. `projection_debugger`는 별도 override가 없으면 그 조합을 거부합니다.

Legacy flat YAML은 새 immutable run과 동일한 신뢰 수준으로 취급하지 않습니다. 명시적 legacy override는 과거 결과를 육안 검토할 때만 사용합니다.

## 8. 산출물과 archive 이름

- 활성 데이터 archive 디렉터리 이름은 `archive_260601`입니다. 과거 오타 `archieve_260601`을 사용하지 않습니다.
- 문서 보관 위치는 `docs/archive/`입니다.
- 보관 문서는 역사 기록이며 현재 config/CLI/storage 계약의 근거가 아닙니다.
- 새 intrinsic/extrinsic 산출물은 패키지 소스의 `calib_data/`가 아니라 XDG 또는 명시적 calibration root에 씁니다.
