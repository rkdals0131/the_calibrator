# 인트린직 실시간 품질·투영 진단기 구현 계획

상태: **구현 완료, 실제 센서 GUI 현장 확인 대기**
작성일: 2026-08-14

이 문서는 낮은 reprojection RMS와 기존 8×6 coverage 판정을 통과하고도
영상 외곽에서 distortion mapping이 접힌 현재 문제를 해결하기 위한 구현
기준입니다. `docs/IMPROVEMENT_PLAN.md`의 기존 intrinsic coverage/quality 및
projection verification 설명과 충돌하는 부분은 이 문서가 우선합니다.

## 0. 결론과 확정 결정

이번 작업은 두 제품 기능을 함께 만듭니다.

1. **인트린직 실시간 품질 안내**
   - 캡처 중 실제 내부 코너의 방향별·반경별 coverage를 표시합니다.
   - 캡처를 추가하거나 삭제할 때 최신 데이터만 백그라운드에서 임시 solve합니다.
   - `k3=0` 모델과 `k3` 자유 모델을 같은 데이터로 비교합니다.
   - fold-over, 불충분한 외곽 coverage, held-out 오차, 불안정한 뷰를 즉시 보여
     주고 다음에 어느 화각·거리·기울기를 찍을지 안내합니다.
   - 물리적으로 접히는 모델은 RMS가 낮아도 accepted가 될 수 없습니다.

2. **calib_home one-shot 투영 진단기**
   - 운영자가 left/right, `/dev/videoN`, LiDAR topic을 선택합니다.
   - 가장 가까운 timestamp의 image/PointCloud2 한 쌍을 잡아 고정합니다.
   - 이후 모든 slider·toggle·3D 계산은 같은 snapshot만 사용합니다.
   - 이상 투영, 현재 D 적용 투영, undistorted image 투영, distortion grid,
     Jacobian heatmap, radial curve, LiDAR ring topology, 3D camera-frame view를
     제공합니다.
   - K/D slider는 진단용 임시 값입니다. calibration YAML, manifest,
     `latest/`, ROS CameraInfo에는 저장하거나 발행하지 않습니다.

다음 경계는 변경하지 않습니다.

- 좌우와 실제 `/dev/videoN`은 사람이 선택하며 고정 매핑하지 않습니다.
- 카메라 드라이버는 calib_home이 직접 소유하고 정확한 process group만 정리합니다.
- LiDAR 드라이버는 시작하거나 종료하지 않습니다.
- 새 launch 파일을 만들지 않습니다. 새 기능은 console script를 직접 실행합니다.
- 기존 streaming `projection_debugger`와 `debug.launch.py`는 실시간 overlay 용도로
  유지합니다. 새 one-shot 진단기는 별도 기능입니다.
- 첫 구현에서 rational `k4~k6`, thin-prism, tilted-sensor, fisheye 모델을 자동
  선택하지 않습니다.
- 진단 그림은 extrinsic 정확도의 ground truth가 아닙니다. correspondence가 없는
  영역은 정렬 정확도를 증명하지 않습니다.

## 1. 현재 실패의 직접 근거

현재 accepted 800×600 left/right intrinsic은 모두 5계수 `plumb_bob`입니다.
radial 부분

```text
r_d = r (1 + k1 r² + k2 r⁴ + k3 r⁶)
dr_d/dr = 1 + 3 k1 r² + 5 k2 r⁴ + 7 k3 r⁶
```

을 현재 저장값으로 계산하면 다음과 같습니다.

| 카메라 | `dr_d/dr = 0`인 첫 `r` | 그때의 `r_d` | 영상 코너 최대 `r_d` |
|---|---:|---:|---:|
| left | 1.069 | 0.6909, 약 494 px | 0.7316, 약 523 px |
| right | 1.048 | 0.6896, 약 495 px | 0.7211, 약 518 px |

800×600의 변 중앙은 임계 반경 안에 있지만 대각선 꼭짓점은 밖에 있습니다.
따라서 중앙과 변은 정상처럼 보이고 45도 코너 부근에서 LiDAR ring이 되감기는
현재 현상과 일치합니다.

현재 코드가 이 결과를 accepted로 만든 원인은 다음과 같습니다.

- `calibrateCameraExtended()`를 별도 flag 없이 호출해 `k3`까지 자유롭게 풉니다.
- 8×6 heatmap은 한 셀에 코너가 한 번만 들어와도 채워진 셀로 계산합니다.
- training RMS와 coarse coverage는 보지만 전체 화각의 bijectivity는 검사하지
  않습니다.
- capture 원본 저장 기본값이 꺼져 있고 관측 코너 좌표도 별도 artifact로 남지
  않아, 과거 run의 정확한 radial support를 다시 계산할 수 없습니다.
- right run에는 여러 큰 per-view error가 남았지만 기존 outlier 경로는 최대 한
  뷰만 자동 제거합니다.

현재 projection 경로는 raw image에 `cv2.projectPoints(K,D)`를 한 번 적용합니다.
따라서 새 진단은 double-distortion을 전제로 하지 않고, 현재 K/D의 물리적 실패와
LiDAR projection domain을 분리해 보여 줍니다.

## 2. 판정 개념

세 종류의 판정을 섞지 않습니다.

### 2.1 물리적 유효성

distortion mapping이 전체 목표 화각에서 유일하고 방향을 뒤집지 않는지 봅니다.

- radial branch가 영상 전체를 유일하게 덮어야 합니다.
- `dr_d/dr > 0`이어야 합니다.
- 2D mapping의 `det(J) > 0`이어야 합니다.
- pole, nonfinite 값, inverse branch 중복이 없어야 합니다.

하나라도 실패하면 **hard reject**입니다. 이 판정은 실제 사영 함수의
bijectivity를 보호하는 수학적 불변조건이며 임의 fingerprint 검사가 아닙니다.

### 2.2 데이터 support

모델이 유효하더라도 calibration corner가 닿지 않은 영역은 정확도가 검증되지
않은 extrapolation 영역입니다. 화면에는 다음을 별도로 표시합니다.

- 실제 corner가 관측된 영역
- 방향별 최대 관측 반경
- full-frame 목표 영역
- LiDAR가 현재 사용하는 ideal/distorted 반경 분포
- calibration support 밖에 있는 LiDAR projection 비율

coverage 부족은 “모델이 접혔다”와 다른 실패입니다. UI와 저장 report에서 두
상태를 분리합니다.

### 2.3 관측 정확도와 일반화

training RMS만으로 모델을 고르지 않습니다.

- view-wise held-out reprojection mean/median/p95/max
- 외곽 radial band의 held-out p95
- 방향별 held-out error
- CV 분할별 K/D 변동
- per-view error와 반복되는 outlier cluster

를 사용합니다. 낮은 RMS이지만 물리적으로 접히거나 held-out 외곽 오차가 나쁜
모델은 선택하지 않습니다.

## 3. 인트린직 실시간 촬영 UX

### 3.1 캡처 전·후 화면

기존 full-resolution detector와 blur/pose novelty gate는 유지합니다. 기존 8×6
grid는 보조 정보로 남기되, 주 판정은 실제 내부 코너 좌표로 계산합니다.

메인 화면에 다음을 항상 표시합니다.

- 현재 검출된 내부 코너와 corner ID
- 누적 corner density
- 영상 중심에서 경계까지를 1로 정규화한 반경 `rho`
- 8개 방향 sector별 최대 `rho`와 서로 다른 capture 수
- center/scale/tilt/distance 분포
- 약한 sector와 다음 촬영 지시
- provisional model 상태와 마지막 solve 시간
- `COLLECTING`, `SOLVING`, `COVERAGE 부족`, `MODEL FOLDS`,
  `MODEL 불안정`, `READY TO SAVE` 중 하나의 명시적 상태

`rho`는 단순 원 반경이 아니라 현재 중심에서 해당 방향의 영상 사각형 경계까지
거리를 1로 둡니다. 따라서 좌우·상하·대각선 모두 같은 0~1 의미를 갖습니다.

### 3.2 방향별 coverage

기본 목표는 전체 800×600 화각입니다.

- 좌·우·상·하와 네 꼭짓점 방향을 8개 sector로 봅니다.
- 한 프레임에서 여덟 방향을 동시에 채울 필요는 없습니다. 여러 capture가 합쳐서
  각 방향의 외곽을 반복 관측하면 됩니다.
- 각 sector는 하나의 프레임에 많은 corner가 몰린 것으로 통과하지 않습니다.
  서로 다른 capture에서 외곽 support가 반복되어야 합니다.
- 기본 목표는 각 sector에서 `rho >= 0.90` support를 확보하는 것입니다.
- 정확한 threshold와 최소 distinct-view 수는 `calibration.yaml`에서 조정할 수
  있지만, 실행 중 자동으로 낮추지 않습니다.
- 현재 큰 checkerboard로 목표에 도달하지 못하면 `coverage 부족`을 유지하고
  ChArUco 또는 더 적합한 실제 board를 사용하도록 안내합니다.

heatmap은 “채운 셀 비율” 하나 대신 다음을 함께 보여 줍니다.

1. 실제 corner density
2. capture별 support envelope
3. sector별 최대 `rho`
4. 아직 검증되지 않은 outer band
5. 선택 모델의 fold contour와 min `det(J)` 위치

### 3.3 다음 촬영 안내

UI는 가장 약한 실제 조건을 한 줄로 지시합니다.

```text
다음 촬영: 좌상단 외곽으로 이동, 현재 rho 0.71 / 목표 0.90
다음 촬영: tilt span 부족, 다른 축으로 보드를 15~30도 기울이세요
다음 촬영: 거리 분포 부족, 전체 패턴이 보이는 범위에서 더 가까이 촬영하세요
다음 촬영: capture 12의 오차가 큼, 리뷰 후 삭제하거나 다시 촬영하세요
```

추천은 실제 corner support, pose diversity, per-view error에서만 만듭니다. 파일 수,
순서, timestamp 같은 부수적 속성은 품질 근거로 사용하지 않습니다.

### 3.4 provisional solve

최소 solve 가능 view 수를 확보한 뒤 capture 추가·undo·삭제마다 최신 observation
set으로 두 후보를 백그라운드에서 계산합니다.

- UI thread는 solve를 기다리지 않습니다.
- solve worker는 최신 요청 하나만 유지하고 오래된 결과는 화면에 적용하지 않습니다.
- 계산 중 새 capture가 생기면 완료된 결과의 observation revision이 현재 revision과
  다를 경우 버립니다.
- provisional 결과는 저장 권한이 없으며 촬영 안내에만 사용합니다.

화면에는 두 후보를 나란히 표시합니다.

| 항목 | 후보 A | 후보 B |
|---|---|---|
| 모델 | `k1,k2,p1,p2`, `k3=0` | `k1,k2,p1,p2,k3` |
| training RMS | 표시 | 표시 |
| held-out 전체/외곽 p95 | 표시 | 표시 |
| 최대 지원 반경 | 표시 | 표시 |
| radial monotonic | PASS/FAIL | PASS/FAIL |
| min `det(J)` | 표시 | 표시 |
| fold 위치 | 없음/좌표 | 없음/좌표 |
| CV 분할별 K/D 안정성 | 표시 | 표시 |

### 3.5 capture 리뷰와 outlier

명확한 per-view residual outlier는 최종 solve 전에 자동 제외하고 같은 데이터로
다시 계산합니다. 자동 제외한 source capture 번호는 화면과 결과 YAML에 남기며,
accepted run의 `observations.npz`와 `captures/`에는 해당 샷을 넣지 않습니다.
통계적으로 명확하지 않은 샷은 자동 삭제하지 않고 운영자 리뷰 대상으로 남깁니다.

- per-view error가 큰 capture를 목록과 썸네일에서 표시합니다.
- 좌우 화살표로 이전/다음 capture를 보고 `Del`로 선택 capture를 제거합니다.
- 해당 frame의 corner overlay, blur, pose, per-view error, radial support를 같이
  보여 줍니다.
- 삭제할 때 provisional solve와 coverage를 즉시 다시 요청합니다.
- 자동 제외 뒤에도 threshold를 넘는 capture는 accepted를 막고 운영자가 직접
  검토합니다.

### 3.6 저장과 accepted 판정

`S`는 현재 세션을 run으로 보존할 수 있지만, 아래 조건을 모두 만족한 run만
accepted 및 latest pointer 갱신 대상입니다.

1. 방향별 corner support 목표 통과
2. tilt/pose diversity 통과
3. 선택 후보가 full-frame physical validity 통과
4. held-out 전체와 외곽 quality threshold 통과
5. CV 분할별 K/D 안정성 통과
6. unresolved high-error capture가 없음

실패 run도 rejected로 저장하고 원인·후보 결과·debug 그림을 보존합니다. 물리적
gate를 무시해 accepted로 바꾸는 override는 제공하지 않습니다.

## 4. 정확한 distortion 모델 선택

### 4.1 후보 모델

첫 구현은 같은 `plumb_bob` 계열 두 개만 비교합니다.

- A: `k1,k2,p1,p2`, `CALIB_FIX_K3`
- B: `k1,k2,p1,p2,k3`

`k3=0`은 기본 정답이 아니라 낮은 복잡도의 기준 후보입니다. B가 실제 외곽
데이터에서 더 정확하고 물리적으로 유효하면 B를 선택합니다.

### 4.2 view-wise held-out 평가

capture view 단위의 deterministic K-fold를 사용합니다.

1. training views로 K/D를 풉니다.
2. held-out view는 후보 K/D를 고정하고 board pose만 구합니다.
3. held-out corner reprojection residual을 전체·반경·방향별로 계산합니다.
4. 모든 view가 한 번씩 held-out 평가에 들어가도록 fold를 순환합니다.
5. 최종 선택 뒤 전체 유효 view로 한 번 다시 풉니다.

두 후보가 통계적으로 구분되지 않으면 one-standard-error 원칙으로 A를 선택합니다.
B는 다음을 모두 만족할 때만 선택합니다.

- full-frame physical gate 통과
- held-out 전체 오차 개선
- held-out outer-band p95가 악화되지 않음
- CV 분할별 K/D가 불안정하지 않음

### 4.3 Jacobian과 fold 판정

5계수 `plumb_bob`에서

```text
r² = x² + y²
L = 1 + k1 r² + k2 r⁴ + k3 r⁶
xd = xL + 2p1xy + p2(r² + 2x²)
yd = yL + p1(r² + 2y²) + 2p2xy
```

의 analytic Jacobian을 사용합니다. radial derivative만으로 `p1,p2`의 2D 뒤집힘을
놓치지 않도록 `det(J)`도 같이 계산합니다.

hard gate는 coarse heatmap 한 번으로 결정하지 않습니다.

- 중심에서 시작한 유일한 forward branch가 raw image 전체를 덮는지 확인합니다.
- radial derivative의 실근과 극값을 직접 계산합니다.
- 2D grid에서 `det(J)` sign change를 찾고 경계 부근을 adaptive refinement합니다.
- 수치 tolerance 이내의 near-zero 영역도 collapse 위험으로 실패 처리합니다.
- grid 해상도는 시각화 품질이고, 실근·sign-change refinement가 합격 판정의
  근거입니다.

## 5. one-shot camera projection diagnostic

### 5.1 calib_home 진입

calib_home에 세 번째 작업을 추가합니다.

```text
3  카메라 투영 진단  한 쌍의 image/cloud로 왜곡과 투영을 고정 분석합니다.
```

진입 순서는 다음과 같습니다.

1. left/right 선택
2. `/dev/videoN` 선택
3. LiDAR topic 입력, 기본값은 `sensors.yaml lidar.points_topic`
4. calibration bundle 확인
5. 선택 camera driver 시작 및 configured side image topic readiness 확인
6. ApproximateTime으로 가장 가까운 image/cloud 한 쌍 capture
7. stamp, delta, frame, image size gate
8. snapshot 저장
9. hub-owned camera driver 정리
10. 저장된 snapshot으로 offline viewer 실행

캡처와 viewer를 두 단계로 나눠 offline viewer가 열려 있는 동안 불필요하게 camera
driver를 점유하지 않습니다. LiDAR driver는 외부 소유이므로 상태만 확인합니다.

### 5.2 calibration bundle

기본값은 최신 accepted extrinsic run에 결합된 exact K/D/T입니다.

- default: accepted extrinsic + manifest-bound intrinsic
- optional: 다른 intrinsic run 선택
- 다른 intrinsic을 선택하면 T는 그대로 두고 K/D만 바꿉니다.
- 이 경우 모든 화면에 `진단용 intrinsic/extrinsic 불일치`를 표시합니다.
- mismatch 조합은 저장·승인·publish할 수 없습니다.

### 5.3 고정 snapshot

snapshot은 다음을 가집니다.

```text
image_bgr
image stamp / frame_id / encoding / topic
cloud xyz
cloud ring / intensity / reflectivity / range, 존재하는 필드만
cloud stamp / frame_id / topic
delta_t
baseline K / D / T
source run IDs와 기존 manifest artifact identity
```

PointCloud2 decode에서 NaN을 제거할 때 xyz와 모든 optional field의 row alignment를
같이 유지합니다.

회전형 LiDAR의 한 cloud가 시간 구간을 포함한다는 사실을 report에 표시합니다.
deskew는 이번 기능의 범위가 아닙니다.

### 5.4 2D 네 개 뷰

메인 OpenCV 창은 다음 네 패널을 제공합니다.

```text
┌──────────────────────────┬──────────────────────────┐
│ Camera projection        │ A / B / C comparison     │
│ points + ring polylines  │ ideal/current/undistort  │
├──────────────────────────┼──────────────────────────┤
│ Distortion field         │ Diagnostics              │
│ warped grid + detJ       │ radial curve/hist/stats  │
└──────────────────────────┴──────────────────────────┘
```

#### Camera projection

- LiDAR point overlay
- 같은 ring의 인접 azimuth point를 잇는 polyline
- fold region point 색상 강조
- ideal pixel과 distorted pixel을 잇는 displacement vector
- 선택 point의 lidar/camera XYZ, `r`, radial scale, `det(J)`, depth 표시

ring line은 azimuth wrap, 큰 angular gap, invalid depth, image 경계에서 끊습니다.
cloud에 `ring`이 없으면 point overlay와 나머지 진단은 계속하고, ring topology
패널만 `사용 불가: ring field 없음`으로 표시합니다.

#### A/B/C 비교

- A: raw image + original K + `D=0`
- B: raw image + original K + current D
- C: undistorted image + `Knew`, `D=0`

A는 ideal pinhole 경로, B는 현재 raw projection, C는 rectified-domain 경로를
분리합니다. B에서만 ribbon이 생기는지 같은 snapshot에서 비교합니다.

#### Distortion field

- ideal normalized grid
- distorted grid
- displacement vectors
- `det(J)` heatmap
- `det(J)=0` contour
- fold-over cell 강조
- image boundary와 calibration support boundary

#### Diagnostics

- radial `r -> r_d` curve와 `dr_d/dr`
- calibration corner `rho` histogram
- ideal/current-D LiDAR projection `rho` histogram
- calibration support 밖 LiDAR point 비율
- min/max radial scale, min `det(J)`, first fold 위치
- K/D/T baseline 및 임시 slider 값
- image/cloud stamp와 `delta_t`
- `Zc <= 0`, `0 < Zc < epsilon`, nonfinite, outside image, visible,
  fold-region point count

### 5.5 3D view

Open3D 보조 창은 키로 켜고 끕니다.

- camera origin과 optical axes
- image frustum
- camera-frame LiDAR cloud
- `Z=1` ideal image plane
- `(x,y,1)` ideal point와 `(xd,yd,1)` distorted point
- 두 점을 잇는 displacement segment
- 선택 LiDAR point ray

3D distortion ray는 물리적 역투영 결과가 아니라 진단용 `Z=1` 표현임을 화면에
표시합니다.

### 5.6 임시 K/D tuning

slider는 baseline 주변에서 다음 값만 조절합니다.

```text
fx fy cx cy k1 k2 p1 p2 k3
```

- 변경 즉시 같은 snapshot의 모든 2D/3D 진단을 다시 계산합니다.
- `Reset`은 baseline K/D로 돌아갑니다.
- temporary 값은 파일, ROS topic, calibration run에 기록하지 않습니다.
- baseline과 다른 동안 화면 전체에 `UNSAVED DIAGNOSTIC OVERRIDE`를 표시합니다.
- rational 계수 slider는 첫 구현에 넣지 않습니다.

## 6. 저장 artifact

### 6.1 intrinsic run

새 intrinsic run은 기존 artifact에 다음을 추가합니다.

```text
runs/<run_id>/
├── intrinsic.yaml
├── manifest.yaml
├── observations.npz
├── captures/
│   ├── 001.png
│   └── ...
├── models/
│   ├── k3_fixed.yaml
│   └── k3_free.yaml
└── debug/
    ├── coverage_density.png
    ├── radial_sector_support.png
    ├── model_comparison.png
    ├── radial_curve.png
    ├── jacobian_heatmap.png
    ├── fold_contour.png
    ├── held_out_errors.png
    ├── per_view_errors.png
    └── undistort_preview.png
```

`observations.npz`에는 view별 corners, ids, offsets, pose summary와 image size를
저장합니다. accepted capture frame PNG 저장은 기본으로 켭니다. 이 데이터는 이후
one-shot 진단기의 calibration support overlay가 실제 관측 좌표를 사용하게 합니다.

### 6.2 projection diagnostic session

calibration authority와 분리한 timestamp 폴더를 사용합니다.

```text
calib_data/diagnostics/<YYYYMMDD_HHMMSS>_<camera>/
├── snapshot.yaml
├── image.png
├── cloud.npz
├── report.yaml
└── baseline/
    ├── projection_overlay.png
    ├── ideal_vs_distorted.png
    ├── undistorted_projection.png
    ├── distortion_grid.png
    ├── jacobian_heatmap.png
    ├── radial_curve.png
    ├── ring_topology.png
    └── calibration_vs_lidar_support.png
```

이 폴더는 manifest `kind: intrinsic|extrinsic` run이 아니며 `latest/` pointer를
만들지 않습니다. 기존 source run ID와 K/D/T 사본은 기록하지만 별도 self-hash나
중복 integrity gate는 추가하지 않습니다. slider로 바꾼 값은 저장하지 않습니다.

calib_home의 `D` 결과 그림 메뉴는 calibration run 그림과 최신 diagnostic session
그림을 구분해서 보여 줍니다.

## 7. 코드 변경 범위

### 7.1 수학 코어

- `the_calibrator/calibration/distortion_diagnostics.py` 신규
  - plumb_bob forward mapping
  - analytic radial derivative/Jacobian
  - full-frame branch reachability와 fold contour
  - calibration/LiDAR radial support 통계
- `the_calibrator/calibration/intrinsic.py`
  - k3-fixed/free 후보 solve
  - view-wise held-out 평가
  - 물리 gate 뒤 최종 후보 선택
- `the_calibrator/calibration/diagnostics.py`
  - coverage density, sector/radial support, candidate comparison,
    Jacobian/radial/fold render 함수

수학 결과는 intrinsic과 one-shot diagnostic이 공유합니다. 같은 식을 UI마다 다시
구현하지 않습니다.

### 7.2 intrinsic UI

- `the_calibrator/tools/intrinsic_calibrator.py`
  - revision 기반 latest-only provisional solve worker
  - radial/sector coverage HUD
  - next-shot 안내
  - capture review, 좌우 화살표, `Del`
  - candidate 상태와 accepted gate 표시
  - observations/capture/model/debug artifact publication
- `config/calibration.yaml`
  - coverage radial/sector 목표
  - candidate model과 held-out 설정
  - physical validity tolerance
  - capture frame 저장 기본값

### 7.3 one-shot diagnostic

- `the_calibrator/tools/projection_diagnostic.py` 신규 console script
  - `capture`: synchronized snapshot 저장 후 종료
  - `view`: 저장 snapshot offline UI
- `the_calibrator/extrinsic/capture_ros.py`
  - 기존 one-shot sync를 재사용하고 필요한 stamp/topic metadata만 보존
- `the_calibrator/pointcloud/pointcloud2_decode.py`
  - 기존 xyz/optional-field row alignment 계약 유지
- `setup.py`
  - `projection_diagnostic` console entrypoint 추가

### 7.4 calib_home

- `the_calibrator/tools/calib_home_ui.py`
  - key `3` action과 artifact 선택/경고 화면
  - latest diagnostic 그림 목록
- `the_calibrator/tools/calib_home.py`
  - side/device/LiDAR topic prompt
  - camera driver start → snapshot capture → exact cleanup → offline view
  - config path와 calib-dir forwarding

launch 폴더에는 계속 `debug.launch.py` 하나만 둡니다.

## 8. 설정 초안

구현 시 현재 `calibration.yaml` 구조에 다음 의미를 추가합니다. 정확한 key 이름은
기존 loader 관례에 맞춰 정하되 의미를 바꾸지 않습니다.

```yaml
intrinsic:
  coverage:
    angular_sectors: 8
    required_radius_ratio: 0.90
    min_distinct_views_per_sector: 2
  model_selection:
    candidates: [k3_fixed, k3_free]
    held_out_folds: 5
    prefer_simpler_within_one_standard_error: true
  physical_validity:
    require_full_frame_bijective: true
    min_jacobian_determinant: 1.0e-6
  save_capture_frames: true

projection_diagnostic:
  snapshot_subdir: diagnostics
  sync_timeout_sec: 10.0
```

threshold는 config 입력 경계에서 한 번 검사합니다. 같은 값에 대한 dtype/range 검사를
수학 함수와 UI에서 반복하지 않습니다.

## 9. 구현 순서

### Phase 1 — distortion 수학과 현재 artifact 재현

1. analytic forward/Jacobian/radial derivative 구현
2. full-frame reachability/fold 판정 구현
3. 현재 left/right intrinsic을 입력해 약 494~495 px fold를 재현
4. radial curve, Jacobian heatmap, fold contour 생성

완료 기준: 현재 실패가 training RMS와 무관하게 물리 gate에서 rejected로 나옵니다.

### Phase 2 — intrinsic observation·후보 선택

1. observation artifact 저장
2. k3-fixed/free solve
3. view-wise held-out 평가와 one-standard-error 선택
4. accepted gate 변경
5. 기존 coarse coverage를 radial/sector support와 결합

완료 기준: 접히는 free-k3 후보가 낮은 RMS만으로 선택되지 않고, 유효하면서 실제
held-out 외곽 오차가 좋은 free-k3 후보는 단순 모델보다 선택될 수 있습니다.

### Phase 3 — intrinsic 실시간 UI

1. latest-only provisional solve worker
2. coverage/fold/model HUD
3. next-shot 안내
4. capture review와 삭제
5. 새 debug artifact 저장

완료 기준: 운영자가 저장 전에 어느 방향·반경·pose가 부족한지와 현재 후보가 어디서
접히는지를 같은 화면에서 확인할 수 있습니다.

### Phase 4 — one-shot diagnostic

1. synchronized snapshot capture와 저장
2. A/B/C, distortion grid, Jacobian, radial/support 뷰
3. ring polyline과 통계
4. Open3D view
5. 임시 K/D slider와 reset

완료 기준: 동일 snapshot에서 D를 켜고 끌 때 ribbon의 생성·소멸과 fold 영역을
수치·2D·3D로 함께 확인할 수 있습니다.

### Phase 5 — calib_home 통합

1. key `3` action
2. side/device/LiDAR topic/bundle 선택
3. capture 단계 후 camera driver exact cleanup
4. offline viewer 실행
5. `D` 메뉴에 diagnostic 그림 노출

완료 기준: 추가 launch나 별도 수동 camera terminal 없이 calib_home에서 전체 흐름을
실행하고, 외부 LiDAR는 그대로 유지합니다.

## 10. 검증 기준

제품 경로를 우선 검증합니다.

1. **현재 artifact 오프라인 검증**
   - left/right fold 위치가 기존 직접 계산과 일치
   - `det(J)`와 radial curve에 corner fold가 표시됨
2. **인트린직 실기 촬영**
   - corner/edge 촬영을 추가할 때 sector `rho`와 다음 지시가 바뀜
   - capture 삭제 시 coverage와 provisional solve가 같은 revision으로 갱신됨
   - 접히는 후보가 accepted pointer를 갱신하지 않음
3. **one-shot 실기 진단**
   - image/cloud stamp와 delta 확인
   - A/B/C 및 ring topology를 동일 snapshot에서 비교
   - slider reset이 baseline과 정확히 같음
   - 종료 후 slider 값이 어떤 calibration artifact에도 남지 않음
4. **resource lifecycle**
   - snapshot 확보 뒤 hub-owned camera process group이 종료됨
   - 외부 LiDAR와 사용자 소유 프로세스는 유지됨
5. **기존 검증 수단**
   - 수학의 실제 invariant와 관측된 fold 회귀만 기존 pytest에 추가
   - package build/lint/test
   - 실제 화면과 저장 PNG/report 직접 확인

넓은 테스트 통과만으로 완료를 주장하지 않습니다. 현재 불량 K/D의 fold 재현, 실제
camera/cloud snapshot, intrinsic corner 촬영 UX를 각각 직접 확인해야 합니다.

## 11. 위험과 대응

| 조건 | 가능성 | 영향 | 대응 |
|---|---|---|---|
| 큰 checkerboard 내부 코너가 `rho 0.90`에 못 도달 | 높음 | full-frame coverage 통과 불가 | UI가 부족 방향을 유지하고 ChArUco/더 적합한 board 사용 안내 |
| provisional K-fold가 UI를 느리게 함 | 중간 | 촬영 흐름 방해 | background latest-only worker, stale result 폐기 |
| cloud에 `ring` 없음 | 낮음 | ring polyline만 사용 불가 | point/Jacobian/3D 진단은 계속, unavailable 표시 |
| 새 intrinsic과 기존 T 조합 | 높음 | overlay 오해 가능 | diagnostic mismatch 고정 경고, 저장·승인 금지 |
| 회전형 LiDAR motion distortion | 환경 의존 | ring이 흔들릴 수 있음 | stamp/delta와 no-deskew 경고, 정지 상태 촬영 권장 |
| free-k3가 training RMS만 개선 | 높음 | 외곽 재발 | physical gate + held-out outer error + 안정성으로 선택 |

## 12. 완료 정의

다음이 모두 충족되어야 구현 완료입니다.

- 인트린직 촬영 화면에서 부족한 sector/radius/pose와 다음 촬영 행동을 알 수 있음
- provisional 두 모델의 fold·coverage·held-out 품질을 저장 전에 볼 수 있음
- non-bijective 결과는 accepted/latest가 될 수 없음
- 정확한 free-k3 모델은 단순 모델보다 선택될 수 있음
- capture frame과 관측 corner가 run에 보존됨
- calib_home에서 one-shot 진단을 직접 시작할 수 있음
- 고정 snapshot으로 A/B/C, grid, Jacobian, radial, ring, 3D 뷰를 볼 수 있음
- slider 조정은 어떠한 calibration authority에도 반영되지 않음
- diagnostic session은 timestamp 폴더에 재현 가능하게 저장됨
- hub-owned camera는 정확히 정리되고 외부 LiDAR는 유지됨
