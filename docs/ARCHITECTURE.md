# the_calibrator 아키텍처

2026-07-21 코드 기준 as-built 문서입니다. 미구현·부분 구현 항목은 [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md), 좌표·토픽·보드·수식 규약은 [CONVENTIONS.md](CONVENTIONS.md)에 둡니다.

## 1. 경계와 실행 도구

이 패키지는 센서 장착 뒤 사람이 실행하는 오프라인 도구 모음입니다. 계산 코어는 OpenCV/NumPy 모듈에 두고, ROS/V4L2 capture와 OpenCV/PySide6/Open3D UI가 이를 호출합니다.

| console script | launch | 입력 | 주 출력 |
|---|---|---|---|
| `calibrator_gui` | `focus.launch.py` | V4L2 left/right | focus/FOV GUI |
| `live_focus_fov` | - | V4L2 left/right | focus OpenCV HUD |
| `intrinsic_calibrator` | `intrinsic.launch.py` | V4L2 기본, ROS 선택 | immutable intrinsic run |
| `stereo_calibrator` | `stereo.launch.py` | ROS left+right sync | timestamped stereo YAML |
| `extrinsic_calibrator` | `extrinsic.launch.py` | selected image+cloud | immutable extrinsic run |
| `projection_debugger` | `debug.launch.py` | ROS image+cloud sync | debug image topic |
| `calib_home` | - | config/filesystem/subprocess | 상태와 다음 명령 |
| `fov_simulator` | - | config | top-view simulator |

## 2. 모듈 구조

```text
the_calibrator/
├── app/              PySide6 app state/theme/shell
├── calibration/
│   ├── intrinsic.py  extended ChArUco calibration, outlier re-solve, coverage
│   ├── stereo.py     fixed-intrinsic stereoCalibrate와 결과 직렬화
│   ├── extrinsic.py  RANSAC PnP, LM refine, residual/quality
│   └── projection.py distortion-aware 단일 투영 수학과 frame gate
├── charuco/          필수 board config, detector, capture gate/pose quality
├── extrinsic/
│   ├── session.py        sample 원자성, frame/size/time gate, undo/remove
│   ├── solver_service.py 품질 threshold와 in-memory prepare
│   ├── capture_ros.py    selected camera+cloud approximate sync
│   ├── capture_v4l2.py   latest/accumulated cloud adapter
│   ├── image_picker.py   이미지 picker 모듈
│   └── cli.py            현재 전체 interactive orchestration
├── focus/            metrics/normalizer/scorer + threaded latest-frame pipeline
├── pointcloud/       organized PointCloud2 decoder와 filter
├── ros/              decode/QoS/subscriber/publisher adapters
├── storage/
│   ├── calibration_paths.py  XDG root와 latest/legacy path 해석
│   ├── yaml_io.py            atomic YAML I/O
│   ├── artifacts.py          run publication, checksum, latest pointer
│   └── status.py             calib_home 상태/추천 판정
├── tools/            console-script entrypoints
├── gui/              focus/FOV widgets와 tabs
└── video/            OpenCV V4L2 capture와 negotiated 설정
```

`tools/extrinsic_calibrator.py`는 호환 facade이고 실제 진입은 `extrinsic/cli.py`입니다. capture/session/solver는 분리됐지만 Open3D picker와 orchestration 상당 부분은 아직 `cli.py`에 남아 있습니다.

## 3. 저장 경계

### 3.1 root 결정

`config.loader.load_config_set()`가 외부 데이터 root를 한 번 결정해 `sensors.storage.root_dir`를 절대경로로 정규화합니다.

```text
--calib-dir
 → THE_CALIBRATOR_DATA_DIR
 → sensors.yaml storage.root_dir (절대경로만 허용)
 → $XDG_DATA_HOME/the_calibrator
 → ~/.local/share/the_calibrator
```

소스 패키지의 `calib_data/`는 `legacy_root_dir`로만 기록됩니다. 새 산출물은 설치 코드 경로에 쓰지 않습니다.

### 3.2 immutable intrinsic/extrinsic run

```text
root/
├── runs/<run_id>/
│   ├── intrinsic.yaml
│   ├── correspondences.yaml  # extrinsic run만
│   ├── extrinsic.yaml        # extrinsic run만
│   ├── captures/*.png        # intrinsic 옵션
│   └── manifest.yaml
└── latest/<camera>_<kind>.yaml
```

publication 순서:

```text
boundary validation
 → memory solve/quality decision
 → root/runs/.<run_id>.<tmp>/ 전체 기록
 → 각 파일 flush+fsync, manifest에 SHA-256 기록
 → directory fsync
 → os.replace(temp_run, final_run)
 → accepted일 때만 atomic latest pointer 갱신
```

latest pointer는 run ID, manifest 상대경로, manifest checksum을 갖습니다. consumer는 pointer → manifest → artifact checksum 순으로 검증합니다. rejected/candidate run도 보존하지만 latest를 바꾸지 않습니다.

Intrinsic은 `GOOD`/`USABLE` RMS와 coverage readiness를 모두 만족해야 accepted입니다. Extrinsic은 수치 gate를 통과한 뒤 review 창에서 운영자가 `a`를 눌러야 accepted입니다.

Stereo는 현재 이 저장 모델 밖에 있으며 `stereo_extrinsic_<timestamp>.yaml`로 원자적 flat 저장만 합니다.

## 4. 데이터 흐름

### 4.1 Focus

```text
V4L2 device per camera
 → CameraCaptureWorker (계속 읽고 newest frame 1개만 보관)
 → display consumer
 → LatestFrameAnalyzer (pending frame 교체, 오래된 분석 폐기)
 → crop/resize (기본 0.5)
 → spatial metrics 매 분석 + FFT 기본 3Hz + ChArUco 기본 8Hz
 → rolling normalization/weighted score
 → source 좌표로 detection remap
 → display FPS와 analysis FPS 별도 표시
```

GUI thread는 capture와 focus 계산을 직접 수행하지 않습니다. `roi_mode`는 `full_image`, `center`, 직전 detection을 따라가는 `charuco`를 지원합니다.

### 4.2 Intrinsic

```text
V4L2/ROS BGR frame
 → CharucoDetector
 → capture boundary gate
    (corner count/ID/collinearity/bounds/blur/novelty/fixed size)
 → accepted corners/ids/frame/pose를 session memory에 추가
 → live 8x6 coverage + tilt/distance HUD
 → calibrateCameraCharucoExtended 또는 calibrateCameraExtended
 → per-view error 기반 최악 뷰 최대 1개 제거 후 re-solve
 → RMS label + coverage로 accepted/rejected
 → immutable run publish + undistort preview
```

표준편차와 per-view error를 지원하지 않는 OpenCV 경로에서는 가능한 API로 fallback합니다. 원본 캡처 저장은 config 옵션입니다.

### 4.3 Stereo

```text
accepted left intrinsic + accepted right intrinsic
 → left/right ROS ApproximateTimeSynchronizer
 → live size/frame/sync gate
 → 두 detection의 공통 ChArUco ID를 정렬
 → N개 observation capture
 → stereoCalibrate(CALIB_FIX_INTRINSIC)
 → T_right_from_left, RMS, baseline, provenance YAML
```

입력 양쪽 intrinsic 해상도는 같아야 하며 live frame은 config optical frame과 일치해야 합니다.

### 4.4 Extrinsic

```text
accepted latest intrinsic
 → ExtrinsicSession(camera, image_size, source/target frame, max sync delta)
 → selected camera + cloud capture
 → image picker → cloud picker
 → sample boundary gate
    (non-empty/equal count/exact image size/exact frames/time delta)
 → correspondences와 sample metadata를 한 번에 append
 → solvePnPRansac(distortion 포함)
 → inlier solvePnPRefineLM
 → rotation/positive-depth/residual quality
 → immediate indexed residual overlay/table
 → accept | worst point delete+retry | candidate/rejected 보관
 → immutable run publish
```

ROS capture는 선택 카메라와 cloud만 동기화합니다. V4L2 mode는 latest cloud에 카메라 시간을 결합하지 못하므로 stationary-only 정책이며 sample metadata의 두 timestamp가 cloud stamp로 기록됩니다.

Cloud picker는 reflectivity 우선, 없으면 intensity로 컬러링합니다. ROI와 N-frame accumulation은 picker 진입 전에 적용됩니다.

### 4.5 Projection verification

```text
accepted latest extrinsic pointer
 → manifest/checksum 검증
 → run-local bound intrinsic + extrinsic 로드
 → bound intrinsic과 current latest intrinsic checksum 비교
 → ROS image/cloud approximate sync
 → exact source/target frame gate
 → exact image size gate
 → deterministic point downsample
 → shared cv2.projectPoints(K,D) + depth/image bounds
 → depth color overlay publish
```

stale intrinsic, legacy artifact, image scaling은 모두 명시적 override가 없으면 거부됩니다. override 사용 시 overlay에 경고를 표시합니다.

### 4.6 `calib_home`

`storage.status`는 accepted pointer와 manifest를 읽어 환경, intrinsic, extrinsic, verification row를 만들고 첫 미충족 단계 하나를 추천합니다.

- environment: Python module과 V4L2 device 존재/권한
- intrinsic: accepted run, RMS, view count
- extrinsic: accepted run, mean/p95, bound intrinsic freshness
- verification: best-effort `ros2 topic list` 결과를 보여 주지만 완료 기록은 저장하지 않음

대시보드가 읽는 quality/freshness 함수는 저장 consumer와 같은 `storage` 레이어를 사용합니다. 다만 stereo/focus 단계와 실제 육안 승인 기록은 아직 상태 모델에 없습니다.

## 5. Config 책임

| 파일 | 책임 |
|---|---|
| `sensors.yaml` | V4L2, topic, optical/expected cloud frame, QoS, sync, storage root |
| `calibration.yaml` | board, focus, intrinsic gate/quality/coverage, extrinsic RANSAC/quality, projection |
| `vehicle_view.yaml` | 차량/카메라 배치와 FOV simulator 값 |

ChArUco 필수 키는 누락 시 실패합니다. 기본값으로 다른 보드를 조용히 만드는 경로는 없습니다. runtime override가 필요한 값은 launch에서 빈 문자열일 때 전달하지 않고 config 값을 유지합니다.

## 6. 검증 경계와 남은 위험

구현된 거부 조건:

- 외부 YAML의 latest manifest/artifact checksum 불일치
- intrinsic/extrinsic provenance stale
- image/cloud/transform frame 불일치
- intrinsic/live 또는 session image size 불일치
- sample의 2D/3D 선택 수 불일치
- ROS sample sync delta 초과
- ChArUco capture의 품질·다양성 부족
- extrinsic mean/p95/inlier/positive-depth threshold 미달

남은 위험:

- 새 경로의 실차 전체 실행과 정식 TF 승격은 아직 검증되지 않았습니다.
- V4L2 extrinsic은 실제 camera/cloud timestamp 비교가 아닙니다.
- stereo는 immutable publication, quality/latest gate, 대시보드 신선도 체인이 없습니다.
- focus 목표 FPS는 실제 장치에서 측정하지 않았습니다.
- `extrinsic/cli.py`가 여전히 picker/UI orchestration을 크게 소유합니다.
- pure-Python core와 ROS Humble package CI job은 분리돼 있으나 새 workflow의 원격 green 이력은 아직 확인하지 않았습니다.
