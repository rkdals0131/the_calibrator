# the_calibrator

ROS 2 Humble용 오프라인 카메라·LiDAR 캘리브레이션 도구 모음입니다. 주행 중 perception node를 대체하지 않으며, 센서 장착과 렌즈 조정 뒤 작업별 도구를 실행해 결과를 만들고 검토합니다.

- ROS 좌·우 카메라 live focus 분석 (`live_focus_fov`)
- ChArUco 기반 단안 intrinsic calibration (+ Kalibr식 품질 통계/디버그 이미지)
- 동기 ChArUco 관측 기반 stereo calibration (`T_right_from_left`)
- 수동 2D–3D 대응점 기반 camera–LiDAR extrinsic calibration
- accepted extrinsic과 그 intrinsic provenance를 사용한 projection 검증
- 모든 도구를 실행하는 rich 기반 대화형 허브 `calib_home` (상태/품질 리포트/디버그 이미지)

현재 동작의 상세 구조는 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), 좌표·토픽·보드 규약은 [docs/CONVENTIONS.md](docs/CONVENTIONS.md), 남은 개선과 실기 검증은 [docs/IMPROVEMENT_PLAN.md](docs/IMPROVEMENT_PLAN.md)를 참조합니다. `docs/archive/`는 역사적 문서이며 현재 동작의 기준이 아닙니다.

## 환경과 빌드

- Ubuntu 22.04
- ROS 2 Humble
- `ament_python`, native 실행
- OpenCV, NumPy, PyYAML, ROS 2 Python 패키지
- TUI: rich (`python3-rich`)
- LiDAR point picker: Open3D

```bash
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select the_calibrator
source install/setup.bash
```

Python 패키지를 별도 venv로 관리하면 ROS apt 패키지가 보이도록 만드는 방식을 권장합니다.

```bash
uv venv --system-site-packages .venv
source .venv/bin/activate
```

`setup.py`는 `extrinsic-picker`, `dev`, `test` extras를 제공하고 `package.xml`에는 ROS/rich/Open3D 실행 의존성이 명시돼 있습니다. 배포용 lockfile은 아직 없습니다.

## 빠른 시작

허브를 실행하면 상태 대시보드와 메뉴가 뜨고, 메뉴에서 각 도구를 바로 실행할 수 있습니다.

```bash
ros2 run the_calibrator calib_home
# 읽기 전용 1회 렌더 / JSON 출력
ros2 run the_calibrator calib_home --once --no-topics
ros2 run the_calibrator calib_home --json
```

허브를 거치지 않는 대표 실행 순서:

```bash
# 먼저 camera ROS driver가 config/sensors.yaml의 source image topic을 발행해야 합니다.
ros2 run the_calibrator live_focus_fov
ros2 launch the_calibrator intrinsic.launch.py camera:=left
ros2 launch the_calibrator intrinsic.launch.py camera:=right
ros2 launch the_calibrator stereo.launch.py
ros2 launch the_calibrator extrinsic.launch.py camera:=left
ros2 launch the_calibrator extrinsic.launch.py camera:=right
ros2 launch the_calibrator debug.launch.py camera:=both
```

launch는 `config/sensors.yaml`, `config/calibration.yaml`을 읽습니다. 도구에서 config를 수정하지 않습니다.

## 캘리브레이션 데이터 위치

기본 저장 위치는 소스/설치 디렉터리와 분리된 다음 경로입니다.

```text
$XDG_DATA_HOME/the_calibrator
# XDG_DATA_HOME이 없으면 ~/.local/share/the_calibrator
```

다음 우선순위로 override할 수 있습니다.

1. 각 도구의 `--calib-dir /absolute/path`
2. `THE_CALIBRATOR_DATA_DIR=/absolute/path`
3. `config/sensors.yaml`의 절대 `storage.root_dir`
4. XDG 기본 경로

상대 `storage.root_dir`는 실행 위치에 따라 결과가 흩어지는 것을 막기 위해 거부합니다. 저장 도구와 `calib_home`, `projection_debugger`는 같은 `--calib-dir`을 사용해야 합니다.

Intrinsic/extrinsic의 새 저장 구조:

```text
<calib-dir>/
├── runs/
│   ├── <timestamp>_left/
│   │   ├── intrinsic.yaml
│   │   ├── manifest.yaml
│   │   └── debug/                  # coverage/residual/undistort PNG
│   └── <timestamp>_right/
│       ├── intrinsic.yaml          # extrinsic에 사용한 복사본
│       ├── correspondences.yaml
│       ├── extrinsic.yaml
│       ├── manifest.yaml
│       └── debug/                  # residual_chart.png
└── latest/
    ├── left_intrinsic.yaml
    ├── right_intrinsic.yaml
    ├── left_extrinsic.yaml
    └── right_extrinsic.yaml
```

- run 디렉터리는 한번 게시하면 수정하지 않는 immutable artifact입니다.
- YAML은 임시 파일, `fsync`, `os.replace()` 순서로 원자적으로 씁니다.
- manifest는 run-local 상대 경로와 SHA-256, frame, image size, quality, sample 동기 정보를 기록합니다.
- 품질을 통과한 뒤 운영자가 `a`로 승인한 extrinsic만 `latest/`로 승격됩니다.
- intrinsic은 RMS/캡처 수/coverage 조건을 만족한 결과만 accepted latest가 됩니다.
- 기존 소스 트리 `calib_data/*.yaml`은 legacy 읽기 fallback 또는 명시적 검토용이며 새 결과의 기본 저장소가 아닙니다.
- stereo 결과는 현재 `<calib-dir>/stereo_extrinsic_<timestamp>.yaml` flat 파일로 저장됩니다. 아직 immutable run/latest 승격 모델에는 포함되지 않습니다.

## 도구

### `live_focus_fov`

설정된 좌·우 ROS image topic을 구독하고, 카메라별 최신 프레임만 별도 analysis worker로 넘깁니다. 분석 이미지는 기본 1/2 축소되고 FFT는 기본 3 Hz, ChArUco detection은 기본 8 Hz로 제한됩니다. 화면에는 topic/frame, 수신 해상도와 FPS, focus score, display FPS, analysis FPS, analysis size, ChArUco 상태가 표시됩니다.

장치, 해상도, FPS, 픽셀 포맷, 노출 값은 camera ROS driver 설정이 진실 소스입니다. `the_calibrator/config/sensors.yaml`은 소비할 topic과 QoS만 정의합니다. `live_focus_fov`는 `--analysis-scale`, `--fft-hz`, `--roi-mode full_image|center|charuco`, `--roi-fraction`으로 분석 부하를 조절할 수 있습니다.

### `intrinsic_calibrator`

선택한 카메라의 ROS image topic을 입력으로 사용합니다.

```bash
ros2 launch the_calibrator intrinsic.launch.py camera:=left
ros2 launch the_calibrator intrinsic.launch.py camera:=right
ros2 launch the_calibrator intrinsic.launch.py camera:=left calib_dir:=/data/calibration
```

캡처 시 공통 gate가 최소 corner 수, ID 범위/중복, 비공선성, 이미지 경계, corner patch blur, pose novelty, 세션 해상도 고정을 검사합니다. HUD는 8×6 coverage, tilt span, distance span과 다음 행동을 표시합니다.

단축키:

- `space`/`c`: gate를 통과한 프레임 캡처
- `u`: 마지막 캡처 취소
- `h`: coverage HUD 토글
- `s`: solve, 품질 판정, immutable run 저장
- `q`/`esc`: 종료

solve는 가능한 OpenCV extended API에서 per-view error와 intrinsic 표준편차를 수집하고, 설정 기준을 넘는 최악의 뷰를 최대 한 번 제거해 재계산합니다. 결과에는 RMS, quality label, per-view error, mean/median/p95 통계(`reprojection_error_stats`), fx/fy/cx/cy 불확실도(`intrinsic_std_summary`), 제거한 캡처 번호, coverage가 기록되며 solve 직후 original/undistorted preview를 띄웁니다. 매 solve마다 `runs/<run_id>/debug/`에 coverage heatmap, residual scatter, per-view error chart, undistort preview PNG가 생성됩니다. `intrinsic.save_capture_frames`를 켜면 캡처 PNG도 run 안에 저장합니다.

### `stereo_calibrator`

accepted latest left/right intrinsic을 고정한 뒤 ROS left/right image를 approximate-time 동기화하고 `cv2.stereoCalibrate(..., CALIB_FIX_INTRINSIC)`로 `T_right_from_left`를 계산합니다.

```bash
ros2 launch the_calibrator stereo.launch.py min_captures:=10
```

좌·우 intrinsic 해상도, live frame name, live 해상도, sync delta, 공통 ChArUco corner 수를 검사합니다. 결과에는 RMS, baseline, 상대 회전, 동기 최대 편차와 양쪽 intrinsic run/checksum provenance가 포함됩니다. stereo는 아직 quality acceptance/latest 승격과 `calib_home` 단계 판정 대상이 아닙니다.

### `extrinsic_calibrator`

선택한 카메라 한 대와 LiDAR를 ROS header timestamp로 approximate-time 동기화합니다.

```bash
ros2 launch the_calibrator extrinsic.launch.py camera:=left
ros2 launch the_calibrator extrinsic.launch.py camera:=right
```

캡처 흐름:

1. `space`/`c`로 image/cloud sample을 가져옵니다.
2. 이미지에서 pixel point를 순서대로 고릅니다.
3. Open3D에서 같은 순서로 LiDAR point를 고릅니다.
4. image/LiDAR 선택 개수가 같고 frame/해상도/sync gate를 통과할 때만 sample 전체를 추가합니다.
5. `s`로 RANSAC solve → inlier LM refine → 잔차/품질 검토를 실행합니다.
6. review 창에서 `a`로 accepted latest 승격, `x`로 최악 잔차점 삭제 후 재solve, `q`로 candidate/rejected run 보관을 선택합니다.

라이브 창의 `u`는 마지막 sample group 전체를 취소합니다. Open3D picker는 reflectivity 또는 intensity 컬러링, 번호별 색상 marker, ROI, 다중 cloud 누적을 지원하고 `--resume-correspondences`로 기존 대응점을 불러올 수 있습니다.

결과 quality는 inlier 수/비율, positive-depth 비율, mean/median/p95/max residual을 포함합니다. YAML에는 `T_camera_optical_from_lidar`, translation, quaternion, RPY와 바로 사용할 수 있는 `static_transform_publisher` 명령이 기록됩니다.

### `projection_debugger`

기본 동작은 accepted latest extrinsic run과 그 run에 복사·checksum 결합된 intrinsic을 사용합니다. 현재 accepted latest intrinsic과 checksum이 다르면 STALE로 중단하며, legacy artifact도 기본 거부합니다.

```bash
ros2 launch the_calibrator debug.launch.py camera:=both
```

live image/cloud frame이 extrinsic target/source frame과 다르거나 live 해상도가 intrinsic과 다르면 투영하지 않습니다. 검토 목적 override는 각각 `allow_stale_intrinsic:=true`, `allow_legacy_artifacts:=true`, `allow_image_scaling:=true`이며 화면에 경고가 표시됩니다. 단순 intrinsic scaling은 crop/ROI가 없는 경우에만 사용해야 합니다.

기본 launch 설정은 camera `both`, 3 Hz, 30k points, radius 2입니다. 출력은 `/the_calibrator/projection/<left|right>/image`입니다.

투영점은 먼 점부터 그려서 가까운 점이 위에 남습니다. depth 색상은 `projection.min_depth_m`~`projection.color_max_depth_m`(기본 30 m) 고정 범위를 쓰므로 한 색이 항상 같은 거리를 의미하고 프레임 간 비교가 됩니다. `color_max_depth_m:=` 또는 `--color-max-depth-m`으로 조정합니다.

### `calib_home`

파일시스템과 best-effort `ros2 topic list`를 이용하는 rich 기반 대화형 허브입니다. 환경, left/right intrinsic, left/right extrinsic, 검증 단계를 `OK`/`STALE`/`MISSING` 아이콘으로 보여 주고 첫 미충족 단계의 명령을 추천합니다.

```bash
ros2 run the_calibrator calib_home
ros2 run the_calibrator calib_home --once --no-topics
ros2 run the_calibrator calib_home --json
ros2 run the_calibrator calib_home --calib-dir /data/calibration
```

메뉴:

- `Enter`: 추천 next action 실행
- `1`–`5`: intrinsic / extrinsic / stereo / projection 검증 / live focus 실행 (camera·source 프롬프트)
- `V`: 최신 accepted run의 품질 리포트 (RMS·mean/median/p95, fx/fy/cx/cy ± std, extrinsic 게이트 pass/fail, intrinsic 최신성)
- `D`: 최신 run의 `debug/*.png` 목록을 보여주고 `xdg-open`으로 열기
- `H`/`R`/`Q`: 도움말 / 재스캔 / 종료

`--calib-dir`를 지정하면 메뉴에서 실행하는 launch에도 `calib_dir:=...`가 그대로 전달됩니다. 현재 verification row는 실제 육안 확인 완료를 영속화하지 않아 항상 안내 상태입니다.

## 좌표·토픽·보드

주 extrinsic 방향:

```text
T_camera_optical_from_lidar
p_camera = R * p_lidar + t
```

기본 frame과 topic:

```text
left target:   left_cam_optical_frame
right target:  right_cam_optical_frame
cloud source:  os_lidar (config expected_cloud_frame와 live header.frame_id 일치 필요)

/perception/camera/left/source/image_raw[/compressed]
/perception/camera/right/source/image_raw[/compressed]
/ouster/points
```

`os_lidar`는 `os_sensor` 대비 z축 180° 회전된 frame이라 `os_sensor` +x를 차량 전방으로 장착하면 `os_lidar` +x는 차량 후방을 봅니다. 드라이버가 `point_cloud_frame=os_lidar`로 발행해야 하며, 이 값을 바꾸면 기존 extrinsic 전체가 180° 틀어집니다. 자세한 근거와 `static_transform_publisher` 인자 순서는 [docs/CONVENTIONS.md](docs/CONVENTIONS.md) 1절을 참조합니다.

ChArUco 단일 진실 소스는 `config/calibration.yaml`입니다.

```yaml
charuco:
  squares_x: 11
  squares_y: 7
  square_length_m: 0.06
  marker_length_m: 0.045
  dictionary: DICT_5X5_50
```

이 값은 2026-06-01 실캘리 결과(RMS 0.556 px)와 연결된 보드 규격입니다. 보드를 다시 출력하지 않는 한 바꾸지 않습니다.

## 아직 필요한 검증

- 실제 좌·우 source image topic에서 focus display/analysis FPS 목표 측정
- 실차 ROS topic/frame/QoS로 intrinsic → stereo → extrinsic → projection 전체 happy path 실행
- 새 quality gate를 통과한 camera–LiDAR 결과의 오버레이 육안 승인 및 정식 TF 승격
- stereo의 immutable run/quality/latest 통합
- 새로 분리한 pure-Python/ROS Humble GitHub CI의 원격 green 확인

## Non-goals

- 주행 중 online calibration
- perception pipeline 대체
- GUI 안 config 편집
- rqt plugin 또는 Docker 지원
- 수동 대응점 이후 transform slider 미세조정
