# the_calibrator 아키텍처

2026-08-08 코드 기준 as-built 문서입니다. 미구현·부분 구현 항목은 [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md), 좌표·토픽·보드·수식 규약은 [CONVENTIONS.md](CONVENTIONS.md)에 둡니다.

## 1. 경계와 실행 도구

이 패키지는 센서 장착 뒤 사람이 실행하는 오프라인 도구 모음입니다. 계산 코어는 OpenCV/NumPy 모듈에 두고, ROS image/cloud capture와 OpenCV/rich/Open3D UI가 이를 호출합니다. 카메라 장치와 V4L2 제어는 camera ROS driver의 책임입니다.

| 진입점 | 입력 | 주 출력 |
|---|---|---|
| `calib_home` | config/filesystem/operator selection | 카메라와 intrinsic/extrinsic 콘솔 스크립트를 직접 소유 실행하는 허브 |
| `intrinsic_calibrator` | neutral ROS image | immutable intrinsic run + debug PNG |
| `extrinsic_calibrator` | selected image+cloud | immutable extrinsic run + debug PNG |
| `stereo_calibrator` | ROS left+right sync | timestamped stereo YAML |
| `debug.launch.py` → left/right `usb_cam_node_exe` + `projection_debugger` | camera image + external LiDAR sync + accepted artifacts | 좌·우 debug image topics |

## 2. 모듈 구조

```text
the_calibrator/
├── calibration/
│   ├── intrinsic.py    planar-target calibration, outlier re-solve, coverage
│   ├── diagnostics.py  Kalibr식 통계(mean/median/p95, std 요약)와 debug PNG 렌더러
│   ├── stereo.py       fixed-intrinsic stereoCalibrate와 결과 직렬화
│   ├── extrinsic.py    RANSAC PnP, LM refine, residual/quality
│   ├── projection.py   distortion-aware 단일 투영 수학과 frame gate
│   └── image_quality.py gray 변환과 blur 지표
├── charuco/          필수 board config, detector, capture gate/pose quality
├── checkerboard/     square-count config, metric board, SB detector
├── extrinsic/
│   ├── session.py        sample 원자성, frame/size/time gate, undo/remove
│   ├── solver_service.py 품질 threshold와 in-memory prepare
│   ├── capture_ros.py    selected camera+cloud approximate sync
│   ├── image_picker.py   이미지 picker 모듈
│   └── cli.py            현재 전체 interactive orchestration
├── pointcloud/       organized PointCloud2 decoder와 filter
├── ros/              decode/QoS/subscriber/publisher + latest-frame worker
├── storage/
│   ├── calibration_paths.py  package calib_data와 latest/legacy path 해석
│   ├── yaml_io.py            atomic YAML I/O
│   ├── artifacts.py          run publication, checksum, latest pointer
│   └── status.py             calib_home 상태/추천 판정
└── tools/            console-script entrypoints (calib_home_ui.py는 rich 렌더/입력 레이어)
```

`tools/extrinsic_calibrator.py`는 호환 facade이고 실제 진입은 `extrinsic/cli.py`입니다. capture/session/solver는 분리됐지만 Open3D picker와 orchestration 상당 부분은 아직 `cli.py`에 남아 있습니다.

## 3. 저장 경계

### 3.1 root 결정

`config.loader.load_config_set()`가 데이터 root를 한 번 결정해
`sensors.storage.root_dir`를 절대경로로 정규화합니다.

```text
--calib-dir
 → THE_CALIBRATOR_DATA_DIR
 → sensors.yaml storage.root_dir (상대경로는 source package 기준)
 → <source-package>/calib_data
```

기본 새 산출물은 소스 패키지의 `calib_data/runs/`와 `calib_data/latest/`에
기록됩니다. 기존 flat `calib_data/*.yaml`은 같은 위치에서 legacy fallback으로
계속 읽습니다. CLI/환경변수 override는 절대경로만 허용합니다.

### 3.2 immutable intrinsic/extrinsic run

```text
root/
├── runs/<사용자가 정한 폴더>/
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

latest pointer는 run ID, 게시 당시 manifest 상대경로, manifest checksum을 갖습니다.
consumer는 상대경로를 식별자로 사용하지 않고 `runs/**/manifest.yaml`을 재귀 검색해
manifest의 `run_id`가 pointer와 같은 실행을 찾은 뒤 checksum과 artifact를
검증합니다. 따라서 폴더 이름이나 깊이가 바뀌어도 연결이 유지됩니다. 같은
`run_id`가 둘 이상이면 모호한 결과로 거부합니다. rejected/candidate run도
보존하지만 latest를 바꾸지 않습니다.

Intrinsic은 `GOOD`/`USABLE` RMS와 coverage readiness를 모두 만족해야 accepted입니다. Extrinsic은 수치 gate를 통과한 뒤 review 창에서 운영자가 `a`를 눌러야 accepted입니다.

Stereo는 현재 이 저장 모델 밖에 있으며 `stereo_extrinsic_<timestamp>.yaml`로 원자적 flat 저장만 합니다.

## 4. 데이터 흐름

### 4.1 Intrinsic

```text
selected ROS image topic (depth 1)
 → receiver thread가 newest decoded frame 1개만 교체
 → display thread가 최신 프레임을 30 Hz로 표시
 ├─ preview worker: pending frame 교체 → 0.5 resize → 최대 30 Hz FAST detection
 │                  → 같은 source sequence의 본 화면에 내부 코너 overlay
 └─ space/c: 화면에 보이던 원본 프레임 복사
    → worker와 분리된 CheckerboardDetector | CharucoDetector로 고정밀 detection
      (checkerboard는 EXHAUSTIVE|ACCURACY)
    → capture boundary gate
    (corner count/ID/collinearity/bounds/blur/novelty/fixed size)
 → accepted corners/ids/frame/pose를 session memory에 추가
 → 선택 프레임을 0.6초 표시한 뒤 newest live frame으로 복귀
 → live 8x6 coverage + tilt/distance HUD
 → calibrateCameraExtended (checkerboard) |
   calibrateCameraCharucoExtended/Extended (ChArUco)
 → per-view error 기반 최악 뷰 최대 1개 제거 후 re-solve
 → RMS label + coverage로 accepted/rejected
 → immutable run publish + undistort preview
```

Preview result는 분석한 원본 frame과 같은 sequence에 묶입니다. 한 프레임보다
지연되면 overlay 대신 newest raw frame을 표시하므로 오래된 좌표를 최신 영상 위에
그리지 않습니다. Preview detection은 캡처 판정에 사용하지 않고, 원본 고정밀
detection은 운영자 입력 때만 실행합니다.

표준편차와 per-view error를 지원하지 않는 OpenCV 경로에서는 가능한 API로 fallback합니다. 원본 캡처 저장은 config 옵션입니다.

### 4.2 Stereo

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

### 4.3 Extrinsic

```text
accepted latest intrinsic
 → ExtrinsicSession(camera, image_size, source/target frame, max sync delta)
 → selected camera + cloud capture
 → image picker → cloud picker
 → sample boundary gate
    (non-empty/equal count/exact image size/exact frames/time delta)
 → correspondences, sample metadata, 해당 샷 이미지를 session memory에 append
 → 샘플 추가/undo 때 solvePnPRansac(distortion 포함) 자동 재계산
 → live mean/p95/quality verdict
 → inlier solvePnPRefineLM
 → rotation/positive-depth/residual quality
 → 샷별 indexed residual overlay/table + coverage/residual heatmap
 → accept | worst point delete+retry | candidate/rejected 보관
 → immutable run publish + residual/coverage debug PNG
```

ROS capture는 선택 카메라와 cloud만 동기화하며, 실제 양쪽 header stamp와 delta를 sample metadata에 기록합니다.
샷 이미지는 리뷰 동안만 메모리에 유지하고 run에는 저장하지 않습니다. resume한
대응점은 solve에는 포함하지만 원본 이미지가 없음을 별도 리뷰 페이지로 표시합니다.

Cloud picker는 reflectivity 우선, 없으면 intensity로 컬러링합니다. ROI와 N-frame accumulation은 picker 진입 전에 적용됩니다.

### 4.4 Projection verification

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
 → aligned intensity(1-400) or cloud-frame Y color overlay publish
```

stale intrinsic, legacy artifact, image scaling은 모두 명시적 override가 없으면 거부됩니다. override 사용 시 overlay에 경고를 표시합니다.

### 4.5 `calib_home`

`storage.status`는 accepted pointer와 manifest를 읽어 좌/우 인트린직과
익스트린직 상태를 판정합니다. HMI는 `/dev/videoN` index-0 capture node,
checkerboard/ChArUco, 저장할 left/right 역할을 운영자에게 묻습니다. 인트린직
영상은 항상 벤치 중립 `images.camera` 토픽에서 받고 결과만 선택한 left/right
이름으로 저장합니다.

- 실행 환경: Python runtime module
- left/right 카메라 인트린직: accepted run, RMS, 유효 촬영 수
- left/right 카메라–LiDAR 익스트린직: quality와 현재 인트린직 연결 상태
- 카메라 장치: capture 가능한 `/dev/videoN` index-0 node
- 카메라 토픽: 설정된 left/right image topic의 ROS graph 관측 상태
- LiDAR 토픽: 설정된 points topic의 ROS graph 존재 여부

대시보드가 읽는 quality 함수는 저장 consumer와 같은 `storage`
레이어를 사용합니다. 파일 단계와 장치·토픽 행은 화면 진입, 메뉴 복귀, `R`에서
다시 읽습니다. 입력 대기 중에는 대시보드를 다시 그리지 않아 프롬프트와 입력
문자가 지워지지 않습니다. 익스트린직은 운영자가 left/right와 `/dev/videoN`을
매번 선택합니다. accepted intrinsic과 LiDAR points topic을 확인하고, 선택 side의
실제 publisher가 0개일 때만 허브 소유 카메라 process group을 시작합니다. 설정된
image topic에 publisher가 생긴 뒤 `extrinsic_calibrator` console script를 직접
실행하며, 도구 종료·실패·중단 시 해당 process group만 정리합니다. 인트린직도
같은 소유 경계로 neutral camera와 `intrinsic_calibrator`를 직접 실행합니다.
stereo는 콘솔 스크립트로 직접 실행합니다. `debug.launch.py`는
좌·우 카메라 드라이버와 projection debugger를 함께 실행하며 LiDAR
드라이버는 포함하지 않습니다.

## 5. Config 책임

| 파일 | 책임 |
|---|---|
| `sensors.yaml` | topic, optical/expected cloud frame, QoS, sync, storage root |
| `calibration.yaml` | board, intrinsic gate/quality/coverage, extrinsic RANSAC/quality, projection |

Checkerboard와 ChArUco 필수 키는 누락 시 실패합니다. checkerboard의
`squares_x/y`는 사각형 수이고 detector pattern은 각각 1을 뺀 내부 코너
수입니다. 기본 9×10 squares, 0.07 m 설정은 8×9 internal corners가 됩니다.
runtime override가 없으면 콘솔 스크립트는 config 값을 유지합니다. 유일한
`debug.launch.py`도 비어 있지 않은 config 경로만 좌·우 debugger에 전달합니다.
카메라 드라이버는 같은 sensors config의 좌·우 topic, optical frame,
image transport를 따르고 기본 장치는 `/dev/video2`, `/dev/video4`입니다.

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
- 허브의 직접 인트린직 장치 창/캡처/accepted 저장은 아직 전체 실행 검증하지 않았습니다.
- stereo는 immutable publication, quality/latest gate, 대시보드 신선도 체인이 없습니다.
- `extrinsic/cli.py`가 여전히 picker/UI orchestration을 크게 소유합니다.
- pure-Python core와 ROS Humble package CI job은 분리돼 있으나 새 workflow의 원격 green 이력은 아직 확인하지 않았습니다.
