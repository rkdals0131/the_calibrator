# the_calibrator 개선 계획과 구현 현황

2026-07-21 코드 리뷰에서 정리한 개선안을 현재 구현과 다시 대조한 문서입니다. `[x]`는 코드와 직접 검증용 테스트가 존재하는 항목, `[ ]`는 미완료, `부분`은 핵심 일부만 구현된 항목입니다. 실제 센서·차량에서 확인하지 않은 결과를 완료로 간주하지 않습니다.

## 0. 리뷰 기준과 역사적 근거

초기 저장 결과에서 확인한 문제:

- left extrinsic의 저장 오차는 왜곡 미적용 mean 58.47 px / max 149.06 px였습니다. 같은 대응점을 왜곡 포함으로 재계산하면 mean 18.93 px / max 43.46 px였고, 지표 수정 뒤에도 대응점 품질 개선이 필요했습니다.
- right extrinsic은 14개 대응점으로 풀었다고 기록됐지만 flat `right_correspondences.yaml`에는 5개만 남아 원래 solve를 재현할 수 없었습니다.
- 초기 focus 경로는 1600×1200 전체 영상의 FFT 포함 지표를 GUI thread에서 좌·우 순차 계산했습니다. 외부 검토 환경에서 1장 약 263 ms였으며 실제 카메라에서 다시 측정할 필요가 있었습니다.

이 사고 때문에 새 설계는 다음을 우선합니다.

1. distortion/frame/size가 같은 수학 계약을 사용한다.
2. 입력과 solve를 한 run에 묶고 이전 결과를 덮어쓰지 않는다.
3. 품질 통과와 운영자 승인을 분리하고 accepted만 기본 소비한다.
4. 대시보드와 consumer가 manifest/checksum 기반 신선도 판정을 공유한다.

## 1. P0 산출물 안전성

### 1.1–1.2 distortion-aware 투영 단일화 — 완료

- [x] `calibration.projection.project_camera_points()`가 `cv2.projectPoints(K,D)`를 사용합니다.
- [x] extrinsic residual과 debugger projection이 이 함수를 공유합니다.
- [x] nonzero distortion 회귀 테스트가 있습니다.

남은 실기 검증: 새 오버레이가 실제 고왜곡 렌즈에서 선택점과 cloud edge에 일치하는지 확인해야 합니다.

### 1.3 solve 전 correspondence 유실 방지 — 완료

- [x] session은 메모리에서 검증하고 solve/review를 마친 뒤 run을 게시합니다.
- [x] 빈/실패 solve가 기존 accepted run이나 latest pointer를 덮어쓰지 않습니다.
- [x] correspondence는 extrinsic run 내부에 저장돼 solve와 함께 불변입니다.

호환용 `_write_correspondences()` helper는 legacy 테스트/API를 위해 남아 있지만 현재 interactive publication 경로는 이를 latest 저장에 사용하지 않습니다.

### 1.4 2D/3D 개수 불일치 전체 거부 — 완료

- [x] `ExtrinsicSession.append_sample()`은 양쪽이 비었거나 개수가 다르면 sample 전체를 버립니다.
- [x] correspondence와 sample metadata는 gate 통과 뒤 한 번에 추가됩니다.
- [x] `u`는 마지막 sample group 전체를 되돌립니다.

### 1.5 board/config/dead code 정리 — 완료

- [x] ChArUco 5개 필수 키가 없으면 즉시 실패합니다.
- [x] quality label, capture/display gate, extrinsic minimum/quality 설정을 실제 코드가 읽습니다.
- [x] 미사용 fisheye candidate 모듈과 config를 제거했습니다.
- [x] 미구현 projection PNG/solver config 등 죽은 키를 활성 config에서 제거했습니다.
- [x] corner spread 프록시를 실제 reprojection으로 오인하게 하던 명칭/경로를 정리했습니다.

### 1.6 frame 전달·검증 — 완료, TF 합성은 미구현

- [x] extrinsic session source는 `lidar.expected_cloud_frame`, target은 카메라 `optical_frame`입니다.
- [x] capture sample의 image/cloud frame이 비거나 예상 frame과 다르면 거부합니다.
- [x] YAML/manifest에 source/target frame을 보존합니다.
- [x] debugger가 live image/cloud frame을 transform target/source와 비교합니다.
- [ ] `os_sensor -> os_lidar` TF가 실제로 있을 때 transform을 합성하는 기능은 없습니다.

### 1.7 해상도 정합성 — 완료

- [x] intrinsic session 해상도 변경 capture를 거부합니다.
- [x] extrinsic은 intrinsic과 capture 해상도가 다르면 거부합니다.
- [x] stereo는 left/right intrinsic과 양 live image 해상도를 검사합니다.
- [x] projection은 기본 strict이며 명시적 `--allow-image-scaling`만 허용합니다.

단순 scaling override는 crop/letterbox/ROI가 없는 resize 전용이라는 운영 규칙을 문서화했습니다.

### 1.8 immutable run + manifest + atomic write — intrinsic/extrinsic 완료

- [x] XDG 또는 명시적 calibration root 아래 `runs/<run_id>/`를 사용합니다.
- [x] intrinsic/extrinsic과 입력 artifact를 run-local 상대경로로 묶습니다.
- [x] SHA-256 provenance와 manifest checksum을 기록합니다.
- [x] temp file/run, flush, `fsync`, `os.replace()`로 publication합니다.
- [x] accepted run만 `latest/` pointer를 갱신합니다.
- [x] intrinsic capture PNG 옵션도 final run rename 전에 함께 기록되어 부분 노출되지 않습니다.
- [x] 예외/중복 run/atomic YAML에 대한 테스트가 있습니다.
- [ ] stereo는 flat timestamp YAML이며 아직 immutable run/latest 모델에 들어오지 않았습니다.

### 1.9 intrinsic/extrinsic 조합 정합성 — 완료

- [x] extrinsic run에 사용한 intrinsic 복사본과 checksum이 들어갑니다.
- [x] debugger 기본 입력은 accepted extrinsic에 결합된 intrinsic입니다.
- [x] current latest intrinsic과 checksum이 다르면 STALE로 거부합니다.
- [x] explicit intrinsic이 manifest checksum과 다르면 거부합니다.
- [x] legacy/stale override는 명시적 옵션이고 overlay에 경고합니다.

## 2. P1 intrinsic과 stereo 품질

### 2.1 capture gate 공통화 — 완료

- [x] 최소 corner 수, corner/ID 개수, ID 범위/중복, 비공선성, image bounds를 capture 시 검사합니다.
- [x] corner patch Laplacian blur threshold를 검사합니다.
- [x] center/scale/tilt pose novelty를 검사합니다.
- [x] ROS image 입력이 공통 `evaluate_capture()`를 사용합니다.

### 2.2 live coverage HUD — 완료

- [x] 8×6 image coverage grid를 실시간 표시합니다.
- [x] capture별 tilt/distance history와 span을 표시합니다.
- [x] 최소 capture, filled ratio, tilt span을 조합해 CTA를 표시합니다.
- [x] `h` toggle과 config 기본 표시 설정이 연결돼 있습니다.

### 2.3 per-view 품질, outlier, preview — 완료

- [x] 지원되는 extended OpenCV API에서 per-view error와 intrinsic 표준편차를 수집합니다.
- [x] robust threshold를 넘는 최악 뷰를 최대 한 번 제거하고 재solve합니다.
- [x] 제거한 1-based capture 번호와 전체 per-view error를 YAML에 기록합니다.
- [x] solve 직후 original/undistorted preview를 표시합니다.
- [x] capture 원본 PNG 저장 옵션이 있으며 run과 원자적으로 게시됩니다.

남은 실기 검증: coverage 80%, tilt span 20°, blur/outlier 기본 threshold가 실제 보드 거리와 렌즈에 적절한지 데이터로 튜닝해야 합니다.

### 2.4 stereo calibration — 핵심 구현 완료, 운영 publication 부분

- [x] accepted left/right intrinsic을 checksum provenance와 함께 로드합니다.
- [x] ROS left/right approximate sync, frame/size/slop guard가 있습니다.
- [x] 공통 ChArUco ID를 정렬해 `stereoCalibrate(CALIB_FIX_INTRINSIC)`를 실행합니다.
- [x] `T_right_from_left`, RMS, baseline, rotation, sync delta를 저장합니다.
- [x] core와 live sample contract 테스트가 있습니다.
- [ ] stereo quality threshold와 accepted/rejected review가 없습니다.
- [ ] immutable stereo run/latest pointer와 `calib_home` freshness 단계가 없습니다.
- [ ] rectification map/epipolar overlay 검증이 없습니다.

## 3. P1 extrinsic 품질과 오용 차단

### 3.1 RANSAC 품질 루프와 latest gate — 완료

- [x] `solvePnPRansac` 후 inlier에 `solvePnPRefineLM`을 적용합니다.
- [x] distortion-aware mean/median/p95/max residual을 계산합니다.
- [x] inlier ratio, positive-depth ratio, rotation orthonormality/determinant를 확인합니다.
- [x] quality threshold 미달은 rejected, 통과 후 미승인은 candidate입니다.
- [x] review 창의 `a` 승인만 accepted latest를 갱신합니다.
- [x] `x`로 최악 residual correspondence를 제거하고 재solve할 수 있습니다.

남은 실기 검증: 다양한 깊이의 실측 대응점으로 새 threshold를 통과한 run을 만들고 오버레이를 승인해야 합니다. 초기 legacy 결과를 자동 승격하지 않습니다.

### 3.2 즉시 시각 검증 — 부분

- [x] solve 직후 observed/projected correspondence, ID, 선, residual label을 이미지와 표로 표시합니다.
- [x] quality verdict와 inlier 통계를 같은 review에 표시합니다.
- [ ] 방금 sample의 전체 cloud projection까지 review 창에 합성하지는 않습니다. 전체 cloud는 별도 `projection_debugger`에서 확인합니다.

### 3.3 LiDAR picker/세션 사용성 — 대부분 완료

- [x] reflectivity/intensity 색상 표시
- [x] 이미지/Cloud 번호별 rainbow 색과 marker
- [x] ID/u,v/x,y,z/residual 표
- [x] x/y/z ROI CLI/launch 옵션
- [x] legacy YAML/CSV를 포함한 correspondence resume
- [ ] picker에서 임의 기존 점을 직접 선택해 수정하는 편집 UI는 없습니다. 현재는 review의 최악점 삭제와 재캡처를 사용합니다.

### 3.4 시간 동기 정책 — 완료

- [x] ROS selected-camera/cloud만 ApproximateTimeSynchronizer로 묶습니다.
- [x] sample별 image/cloud stamp와 delta를 manifest에 기록합니다.
- [x] delta가 config slop을 넘으면 sample을 거부합니다.

### 3.5 단안 solve의 양안 결합 제거 — 완료

- [x] left extrinsic은 left+cloud, right extrinsic은 right+cloud만 요구합니다.
- [x] left+right 동기화는 stereo 도구가 별도로 소유합니다.

### 3.6 산출물 사용성/보관 이름 — 완료

- [x] quaternion xyzw와 RPY rad를 YAML에 기록합니다.
- [x] `static_transform_publisher` 명령을 YAML에 기록합니다.
- [x] `calib_data/archive_260601` 이름으로 과거 오타를 정리했습니다.
- [x] 활성/보관 문서 경계를 `docs/archive/`로 정리했습니다.

2026-07-25 리뷰에서 발견한 결함: 기록된 `static_transform_publisher` 명령이 frame을 `source target` 순으로 넘겨 **역변환을 발행**하고 있었습니다. tf2는 `<parent> <child>`를 T_parent_from_child로 해석하므로 parent가 `target_frame`(카메라 optical)이어야 합니다. `os_lidar`가 `os_sensor` 대비 180° 회전된 frame이라 뒤집힌 명령과 정상 명령 둘 다 ~180° 성분을 포함해 육안 구분이 되지 않았습니다.

- [x] `static_transform_command()`로 분리하고 parent/child 순서를 수정했습니다.
- [x] `test_static_transform_command_publishes_target_from_source`가 순서를 고정합니다.
- [x] YAML에 `static_transform_parent_frame`/`static_transform_child_frame`를 함께 기록합니다.
- [x] `docs/CONVENTIONS.md` 1절에 tf2 인자 의미와 `os_lidar` 규약을 기록했습니다.
- 기존 산출물 영향 없음: legacy `calib_data/*.yaml`에는 이 필드가 없고, 잘못된 명령을 담은 run은 존재하지 않았습니다.

## 4. P1 운영성

### 4.1 focus pipeline — 구조 개선 완료, 실기 성능 검증 미완료

- [x] ROS callback executor와 카메라별 analysis worker를 display thread에서 분리했습니다.
- [x] focus 구독은 depth 1로 제한해 middleware backlog 대신 newest frame을 받습니다.
- [x] pending 분석은 newest frame 하나로 교체합니다.
- [x] 분석 이미지는 0.25–0.5 scale, full/center/ChArUco ROI를 지원합니다.
- [x] spatial metric, FFT, ChArUco detection rate를 분리했습니다.
- [x] display FPS와 analysis FPS를 별도로 표시합니다.
- [x] ROI 좌표 remap/worker/rate-limit 테스트가 있습니다.
- [ ] 실제 좌·우 source image topic에서 지속 FPS/CPU와 장시간 안정성을 측정하지 않았습니다.

### 4.2 의존성 명세 — 완료, lockfile 없음

- [x] `package.xml`에 ROS, OpenCV, NumPy, PyYAML, rich, Open3D 실행 의존성이 있습니다.
- [x] `setup.py`에 `extrinsic-picker`, `dev`, `test` extras가 있습니다.
- [ ] uv/pip reproducible lockfile은 없습니다.

### 4.3 storage 위치 — 완료

- [x] 기본값은 `$XDG_DATA_HOME/the_calibrator` 또는 `~/.local/share/the_calibrator`입니다.
- [x] `--calib-dir`와 `THE_CALIBRATOR_DATA_DIR`를 지원합니다.
- [x] 상대 `storage.root_dir`를 거부합니다.
- [x] 소스 `calib_data/`는 legacy fallback으로만 둡니다.

### 4.4 `calib_home` — 1차 구현 완료, HMI 확장 미완료

- [x] ROS import 없이 config/filesystem/subprocess로 읽기 전용 스캔합니다.
- [x] 환경, intrinsic L/R, extrinsic L/R, verification을 표시합니다.
- [x] accepted quality와 intrinsic freshness를 `OK`/`STALE`/`MISSING`으로 판정합니다.
- [x] 첫 미충족 단계를 left → right 순서로 하나만 추천합니다.
- [x] Enter 실행 전 명령 전문을 보여 주고 `r`/`q`를 지원합니다.
- [x] topic list는 timeout/failure를 non-blocking unknown으로 처리합니다.
- [ ] config 3종/board 일관성의 상세 원인, 단계별 action catalog, stereo 상태는 없습니다.
- [ ] focus/최종 육안 검증 수행 이력을 저장하지 않아 verification은 완료 상태가 되지 않습니다.
- [ ] Rich TUI가 아니라 plain-text dashboard입니다.

## 5. P2 구조와 범용성

### 5.1 extrinsic 모듈 분해 — 대부분 완료

- [x] `tools/extrinsic_calibrator.py`를 호환 facade로 줄였습니다.
- [x] session, solver service, ROS capture, image picker 모듈을 만들었습니다.
- [x] Open3D cloud picker와 immutable artifact writer를 독립 모듈로 분리했습니다.
- [x] core session/solver는 UI 없이 테스트할 수 있습니다.
- [ ] `extrinsic/cli.py`에는 review UI와 전체 흐름 orchestration이 남아 있어 추가 분해 여지가 있습니다.

### 5.2 PointCloud2 디코더 — 완료

- [x] organized cloud의 `row_step` padding을 반영합니다.
- [x] buffer 길이와 invalid row_step을 입력 경계에서 검사합니다.
- [x] `field_names`가 x/y/z를 생략해도 `points_xyz`는 항상 생성합니다.
- [x] x/y/z 필드 자체가 없으면 명확히 거부합니다.
- [x] little/big endian과 extra field 테스트가 있습니다.

## 6. 테스트와 CI 현황

구현된 직접 회귀 테스트:

- [x] nonzero distortion projection/reprojection
- [x] frame mismatch와 empty frame 거부
- [x] intrinsic/capture/live image size mismatch 거부
- [x] 2D/3D count mismatch와 sample atomicity/undo
- [x] atomic YAML, immutable run, accepted latest, checksum corruption
- [x] bound intrinsic stale 판정과 debugger override
- [x] intrinsic capture gate, HUD 계산, per-view outlier re-solve
- [x] stereo solve와 live sample frame/size/slop contract
- [x] organized PointCloud2 padding/field selection
- [x] focus downscale/ROI/remap/rate/worker 동작
- [x] `calib_home` 결정 로직

CI:

- [x] `.github/workflows/ci.yml`의 `pure-python` job이 ROS 비의존 core 테스트를 실행합니다.
- [x] 별도 `ros-humble` job이 Ubuntu Jammy/ROS 2 Humble에서 package CI를 실행합니다.
- [ ] 이 문서 작성 시점에는 새 workflow의 GitHub 원격 성공 이력을 확인하지 않았습니다.

## 7. 남은 실행 순서

### 다음 P0: 실제 시스템 신뢰성 증명

1. 실차 topic/frame/QoS에서 left/right intrinsic을 새 XDG run으로 생성합니다.
2. coverage/blur/outlier 기본 threshold가 실제 보드 운용에 맞는지 기록합니다.
3. stereo를 실행해 baseline/epipolar 정합을 독립 측정과 비교합니다.
4. camera별 extrinsic을 다양한 깊이 대응점으로 solve하고 residual review에서 승인합니다.
5. accepted run으로 `projection_debugger`를 실행해 정적 장면 edge 정합을 확인합니다.
6. 검증된 결과만 차량 정식 TF에 승격합니다.

### 다음 구현 우선순위

1. stereo immutable run, quality/latest, epipolar/rectification 검증
2. `calib_home`에 stereo와 실제 final-verification 기록 추가
3. extrinsic full-cloud 즉시 overlay와 임의 correspondence 편집
4. `extrinsic/cli.py` 남은 picker/capture orchestration 분리
5. focus 실기 FPS/CPU 기준 확정과 장시간 실행 측정
6. 새 GitHub CI workflow의 원격 green 확인과 필요 시 dependency 보정

## 8. 릴리스/승격 기준

다음 조건 전에는 새 extrinsic을 차량의 정식 TF로 승격하지 않습니다.

- accepted intrinsic과 accepted extrinsic의 checksum freshness가 일치함
- extrinsic quality gate와 운영자 residual review를 통과함
- live frame/size gate를 통과한 projection overlay를 실제 센서에서 확인함
- transform 방향과 static TF 명령을 별도 점으로 sanity-check함
- 사용한 calibration root와 run ID를 차량 설정 변경 기록에 남김
