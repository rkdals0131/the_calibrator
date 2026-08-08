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

허브가 현재 결과 상태와 다음 작업을 한글로 설명합니다.

| 키 | 작업 |
|---|---|
| `Enter` | 지금 필요한 추천 작업 실행 |
| `1` | 카메라 인트린직 측정 |
| `2` | 카메라–LiDAR 익스트린직 측정 |
| `V` | 승인 결과의 수치 품질 보기 |
| `D` | 커버리지·잔차·왜곡 보정 그림 보기 |
| `H` | 조작법과 저장 위치 보기 |
| `R` | 결과 상태 다시 읽기 |
| `Q` | 종료 |

## 인트린직 측정

기본 보드는 **9×10 사각형, 한 변 70 mm checkerboard**입니다. 검출 대상은
8×9 내부 코너 72개입니다. 기존 ChArUco도 메뉴에서 선택할 수 있습니다.

허브에서 `1`을 누르고 USB 카메라 포트와 보드를 고릅니다. 카메라는 기본
MJPEG 800×600 @ 30 Hz로 열립니다. 화면 표시는 최신 영상을 30 Hz로 갱신하고,
가벼운 보드 검출 결과를 같은 영상 위에 표시합니다. 캡처 키를 누를 때만 원본
프레임에서 고정밀 검출과 품질 판정을 실행하므로 그 순간에는 잠깐 멈출 수 있습니다.

| 키 | 동작 |
|---|---|
| `Space` / `C` | 현재 프레임 고정밀 검출 후 통과하면 저장 |
| `U` | 마지막 캡처 취소 |
| `H` | 화면 커버리지 표시 켜기/끄기 |
| `S` | 계산하고 결과 저장 |
| `Q` / `Esc` | 종료 |

보드를 화면 중앙에만 두지 말고 네 모서리와 가장자리까지 옮기면서 거리와 기울기를
바꿔 촬영합니다. 화면의 커버리지, 기울기 범위, 거리 범위 안내를 채운 뒤 계산합니다.

계산 결과에는 다음 값이 저장됩니다.

- 카메라 행렬과 왜곡 계수
- 전체 RMS 재투영 오차
- 촬영별 오차와 mean / median / p95 / max
- `fx`, `fy`, `cx`, `cy` 추정값과 표준편차
- 화면 영역 커버리지와 제외된 이상 촬영 번호
- 원본/왜곡 보정 비교, 커버리지, 잔차 그림

## 카메라–LiDAR 익스트린직 측정

허브에서 `2`를 누르고 카메라를 선택합니다. 해당 카메라의 승인된 인트린직과
설정된 카메라 영상·LiDAR point cloud 토픽이 먼저 준비되어 있어야 합니다.

1. `Space` 또는 `C`로 같은 시각의 영상과 point cloud를 잡습니다.
2. 영상에서 특징점을 고릅니다.
3. Open3D 창에서 같은 물체의 LiDAR 점을 같은 순서로 고릅니다.
4. 서로 다른 위치의 대응점을 최소 6쌍 이상 모읍니다.
5. `S`로 계산하고 잔차를 검토합니다.
6. 검토 창에서 `A`는 승인, `X`는 최악 오차점 제거 후 재계산입니다.

결과에는 `T_camera_optical_from_lidar`, translation, quaternion, RPY와
mean / median / p95 / max 픽셀 잔차, 인라이어 수·비율, 카메라 앞쪽 점 비율이
기록됩니다. 품질 기준을 통과하고 사용자가 승인한 결과만 최신 승인 결과가 됩니다.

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
