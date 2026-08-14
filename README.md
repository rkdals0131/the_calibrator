# the_calibrator

ROS 2 Humble에서 카메라 인트린직과 카메라–LiDAR 익스트린직을 측정하고,
결과 품질과 디버그 그림까지 확인하는 오프라인 캘리브레이션 패키지입니다.
실제 작업은 `calib_home` 한 곳에서 시작합니다.

## 빌드와 실행

```bash
cd ~/ROS2_Workspace/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select usb_cam the_calibrator
source install/setup.bash
```

```bash
ros2 run the_calibrator calib_home
```

허브가 좌/우 결과와 카메라 장치·이미지 토픽·LiDAR 토픽 상태를 한글로
설명합니다. 상태는 화면 진입과 메뉴 복귀 때 다시 읽으며 `R`로 즉시 새로고침할
수 있습니다. 입력 프롬프트는 자동 화면 갱신에 덮이지 않도록 마지막 줄에
고정됩니다.

| 키 | 작업 |
|---|---|
| `Enter` | 지금 필요한 추천 작업 실행 |
| `1` | 카메라 인트린직 측정 |
| `2` | 카메라–LiDAR 익스트린직 측정 |
| `3` | 고정 snapshot 카메라 투영 진단 |
| `V` | 승인 결과의 수치 품질 보기 |
| `D` | 커버리지·잔차·왜곡 보정 그림 보기 |
| `H` | 조작법과 저장 위치 보기 |
| `R` | 결과 상태 다시 읽기 |
| `Q` | 종료 |

## 인트린직 측정

기본 보드는 **9×10 사각형, 한 변 70 mm checkerboard**입니다. 검출 대상은
8×9 내부 코너 72개입니다. 기존 ChArUco도 메뉴에서 선택할 수 있습니다.

허브에서 `1`을 누르고 저장할 좌/우 카메라, USB 카메라 포트와 보드를 고릅니다.
캡처는 좌/우 실차 토픽이 아니라 벤치용 `/the_calibrator/camera/*` 토픽을
사용하고, 선택한 좌/우 이름은 결과 저장에만 사용합니다. 카메라는 기본
MJPEG 800×600 @ 30 Hz로 열립니다. 화면 표시는 최신 영상을 30 Hz로 갱신하고,
가벼운 보드 검출 결과를 같은 영상 위에 표시합니다. 캡처 키를 누를 때만 원본
프레임에서 고정밀 검출과 품질 판정을 실행하므로 그 순간에는 잠깐 멈출 수 있습니다.

| 키 | 동작 |
|---|---|
| `Space` / `C` | 현재 프레임 고정밀 검출 후 통과하면 저장 |
| `U` | 마지막 캡처 취소 |
| `←` / `→` | 저장된 캡처 이전/다음 리뷰 |
| `Del` | 리뷰 중인 캡처 삭제 |
| `H` | 화면 커버리지 표시 켜기/끄기 |
| `S` | 계산하고 결과 저장 |
| `Q` / `Esc` | 종료 |

보드를 화면 중앙에만 두지 말고 네 모서리와 가장자리까지 옮기면서 거리와 기울기를
바꿔 촬영합니다. 화면은 실제 내부 코너를 8개 방향으로 나눠 외곽 도달 반경과
반복 촬영 수를 표시하고, `k3=0`/`k3` 자유 후보의 held-out 오차와 전체 화각
fold 판정을 백그라운드에서 갱신합니다. 안내가 지목한 약한 방향을 더 촬영한 뒤
계산합니다. 낮은 RMS여도 distortion mapping이 전체 화각에서 접히면 승인되지
않습니다.

계산 결과에는 다음 값이 저장됩니다.

- 카메라 행렬과 왜곡 계수
- 전체 RMS 재투영 오차
- 촬영별 오차와 mean / median / p95 / max
- `fx`, `fy`, `cx`, `cy` 추정값과 표준편차
- 화면 영역 커버리지와 제외된 이상 촬영 번호
- 원본/왜곡 보정 비교, 커버리지, 잔차 그림
- 두 distortion 후보와 held-out 오차, 전체 화각 Jacobian/fold 판정
- 관측 코너, pose, blur가 정렬된 `observations.npz`와 캡처 원본

## 고정 snapshot 투영 진단

허브에서 `3`을 누르고 left/right, `/dev/videoN`, LiDAR point cloud 토픽을
선택합니다. 허브는 선택 카메라 드라이버를 실행해 timestamp가 가장 가까운
image/cloud 한 쌍만 저장하고, 드라이버를 정리한 뒤 그 snapshot으로 오프라인
진단기를 엽니다. LiDAR 드라이버는 시작하거나 종료하지 않습니다.

진단 화면은 이상 pinhole/current distortion/rectified 투영, LiDAR ring 연결선,
distortion grid, `det(J)` heatmap, radial curve, calibration corner와 LiDAR 사용
반경을 같은 snapshot에서 비교합니다. 왼쪽 위 투영 점을 클릭하면 해당 점의
camera XYZ, 반경, radial scale, `det(J)`, 왜곡 전후 pixel을 고정 표시합니다.
`3` 키는 camera-frame cloud, frustum,
`Z=1` ideal-to-distorted 변위와 대표 ray를 Open3D로 엽니다. `fx`, `fy`, `cx`,
`cy`, `k1`, `k2`, `p1`, `p2`, `k3` slider는 진단용 임시 값이며 `R`로 초기화합니다.
임시 값은 calibration YAML, manifest, `latest/`, ROS topic에 저장되지 않습니다.

## 카메라–LiDAR 익스트린직 측정

허브에서 `2`를 누르고 left/right와 사용할 `/dev/videoN`을 직접 선택합니다.
고정 장치 매핑은 사용하지 않습니다. 해당 카메라의 승인된 인트린직과 LiDAR
point cloud 토픽이 준비되어 있고 선택한 카메라 토픽에 기존 publisher가 없으면,
허브가 선택 장치를 800×600 카메라 드라이버로 실행하고 토픽 준비 후
`extrinsic_calibrator`를 직접 실행합니다. 익스트린직이 끝나거나 실패·중단되면
허브가 시작한 카메라 드라이버만 함께 종료합니다. 기존 publisher가 있으면 선택한
장치의 동일성을 보장할 수 없으므로 기존 드라이버 종료를 안내하고 실행을 차단합니다.

1. `Space` 또는 `C`로 같은 시각의 영상과 point cloud를 잡습니다.
2. 영상에서 특징점을 고릅니다.
3. Open3D 창에서 같은 물체의 LiDAR 점을 같은 순서로 고릅니다.
4. 서로 다른 위치의 대응점을 최소 6쌍 이상 모읍니다.
5. 최소 개수 이후에는 샘플 추가·되돌리기마다 현재 mean/p95와 합격 여부가
   라이브 화면에 갱신됩니다.
6. `S`로 계산하고 잔차를 검토합니다. `←`/`→`로 샷별 이미지와
   대응점 커버리지·잔차 히트맵을 넘겨 봅니다.
7. 검토 창에서 `A`는 승인, `Del`은 세션 전체의 최악 오차점 제거 후
   재계산입니다.

`--resume-correspondences`로 불러온 점은 계산에는 포함되지만 원본 샷 이미지가
없으므로 별도 안내 페이지에 표시되며, 현재 이미지 위에는 그리지 않습니다.

결과에는 `T_camera_optical_from_lidar`, translation, quaternion, RPY와
mean / median / p95 / max 픽셀 잔차, 인라이어 수·비율, 카메라 앞쪽 점 비율이
기록됩니다. 품질 기준을 통과하고 사용자가 승인한 결과만 최신 승인 결과가 됩니다.
실행 폴더의 `debug/`에는 전체 residual 차트와 셀별 대응점 수·평균 residual
히트맵이 함께 저장됩니다.

## 좌·우 투영 디버그

LiDAR 드라이버와 `/ouster/points`를 외부에서 실행한 상태에서 유일한 launch를
사용합니다. launch가 기본 left `/dev/video2`, right `/dev/video4` 카메라 드라이버와
두 projection debugger를 함께 실행합니다.

```bash
ros2 launch the_calibrator debug.launch.py
```

장치가 다르면 실행할 때 지정합니다.

```bash
ros2 launch the_calibrator debug.launch.py \
  left_device:=/dev/video2 right_device:=/dev/video4
```

`publish_hz` 기본값은 `0`으로, 동기화된 모든 카메라·LiDAR 프레임을
처리합니다. 필요할 때만 `publish_hz:=10` 같이 출력을 제한합니다.
디버그 영상 QoS는 `BEST_EFFORT`, depth 1이어서 RViz가 느려져도 오래된
영상을 큐에 쌓지 않습니다.
LiDAR 점 색은 Ouster `intensity` 고정 범위 `1–400`을 TURBO 팔레트에
매핑합니다. 1 이하와 400 이상은 각 끝 색으로 clamp됩니다.

RViz AxisColor와 비교할 때는 cloud frame의 Y 좌표로 바꿉니다. min은
빨강, max는 보라이며 기본 범위는 `-10–10 m`입니다.

```bash
ros2 launch the_calibrator debug.launch.py \
  color_transformer:=Y y_min_value:=-5.0 y_max_value:=5.0
```

각 카메라의 승인된 extrinsic과 그 실행에 결합된 intrinsic을 불러와 LiDAR 점을
영상에 사영하고 projection 결과를 다음 두 토픽으로 발행합니다.

```text
/the_calibrator/projection/left/image
/the_calibrator/projection/right/image
```

## 결과 위치와 식별 방식

기본 위치는 이 소스 패키지 안의 `calib_data`입니다.

```text
the_calibrator/calib_data/
├── runs/
│   └── <사용자가 바꿔도 되는 폴더>/
│       ├── manifest.yaml
│       ├── intrinsic.yaml 또는 extrinsic.yaml
│       └── debug/*.png
└── latest/
    └── <camera>_<kind>.yaml
```

`runs/` 아래 폴더 이름과 깊이는 자유롭게 바꿔도 됩니다. 프로그램은 폴더명으로
실행을 판단하지 않고 `runs/` 아래의 `manifest.yaml`을 재귀적으로 읽은 뒤,
변경하지 않는 `run_id`로 승인 결과를 찾습니다. 같은 `run_id`를 가진 매니페스트가
둘 이상이면 어느 결과인지 결정할 수 없으므로 오류로 표시합니다.

`latest/`는 승인된 `run_id`를 가리킵니다. 후보·거절 결과도 `runs/`에 남지만
최신 승인 결과를 바꾸지는 않습니다. `V`는 매니페스트와 산출물을 읽어 품질 수치를,
`D`는 해당 실행 폴더의 디버그 그림을 보여줍니다.

설정의 기준 파일은 [config/calibration.yaml](config/calibration.yaml)과
[config/sensors.yaml](config/sensors.yaml)입니다. 좌표계와 토픽 규약은
[docs/CONVENTIONS.md](docs/CONVENTIONS.md), 내부 구조는
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)에 정리되어 있습니다.
