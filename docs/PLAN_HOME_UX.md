# calib_home UX 개편 구현 지시서

2026-08-13 운영자 인터뷰에서 확정한 결정을 구현 단위로 정리한 문서입니다.
구현 전 전제(0장)는 바꾸지 않습니다. 구현 방식이 자유인 곳은 각 항목에
명시했습니다.

## 0. 확정 결정 (변경 불가 전제)

1. **카메라 이름 공간은 left / right 두 개.** 중립 이름 `camera`는 저장
   이름으로 더 이상 쓰지 않는다. `tele` run은 보관 전용이며 코드와 UI가
   참조하지 않는다.
2. **인트린직 측정 시작 때 운영자가 좌/우를 선택**하고, 그 이름이 manifest의
   `camera` 필드와 latest pointer 이름이 된다. 두 카메라는 실물 테이프로
   구분하므로 선택은 사람이 한다.
3. **장치-좌우 자동 매핑은 하지 않는다.** `/dev/videoN` 선택은 지금처럼 매번
   수동이다. 첫 화면에는 장치 존재 여부만 보여 준다.
4. **첫 화면 입력 프롬프트는 고정한다.** 상태는 화면 진입과 메뉴 복귀 때
   다시 읽고 `R`로 즉시 갱신한다. 입력 대기 중 화면을 다시 그려 프롬프트나
   입력 문자를 지우지 않는다.
5. **익스트린직은 사전 조건 미충족 시 실행을 차단**하고 조건별 다음 행동을
   안내한다.
6. **캘리브레이션 도구는 콘솔 스크립트를 직접 실행**한다. 허브가 선택한
   장치의 `usb_cam_node_exe`와 intrinsic/extrinsic 콘솔 스크립트를 직접
   소유·실행한다. launch 파일은 좌·우 카메라 드라이버와
   projection debugger를 같이 띄우는 debug용 하나만 둔다. LiDAR 드라이버는
   debug launch에 포함하지 않는다.
7. **필연성 원칙**: 모든 글자·기호는 정보를 담아야 한다. 장식 이모지(표·패널
   제목의 그림 문자)는 전부 제거하고, 상태를 구분하는 아이콘(✅ ⚠️ ❌ 🟡 ❓,
   합격/불합격 표시)만 남긴다.

## 1. 이미 완료된 작업 (다시 하지 말 것)

`calib_data` 마이그레이션은 2026-08-13에 끝났다.

- run manifest 3개의 `camera` 필드를 `left` / `right` / `tele`로 수정했다.
- `latest/left_intrinsic.yaml`, `latest/right_intrinsic.yaml` pointer를 새
  manifest sha256으로 재생성했고, `latest/camera_intrinsic.yaml`은 삭제했다.
- `load_latest_run('calib_data', 'left'|'right', 'intrinsic')`과
  `bound_artifact()` 통과를 확인했다.

마이그레이션 스크립트·문서는 만들지 않는다.

## 2. 인트린직: 저장 이름과 캡처 토픽의 분리

핵심 요구: **캡처 토픽은 벤치 중립 토픽 그대로, 저장 이름만 left/right.**

- 인트린직 캡처는 허브가 직접 실행한 `usb_cam_node_exe`의
  `/the_calibrator/camera/*` (sensors.yaml `images.camera`) 토픽을 구독한다.
  `images.left/right`의 `/perception/...` 토픽은 익스트린직 전용이다.
- 허브에서 고른 left/right와 target은 `intrinsic_calibrator` 콘솔 스크립트에
  CLI 인자로 직접 전달한다. 선택 장치는 허브 소유 카메라 프로세스에만 전달한다.
- `intrinsic_calibrator`는 전달받은 이름을 **저장 이름**(run manifest,
  pointer)에만 쓰고, 토픽 조회 키는 `camera`로 고정한다. 인자 이름과 내부
  분리 방식은 자유이나, "토픽 키 ≠ 저장 이름"이 코드에서 명시적으로 드러나야
  한다.
- 허브의 인트린직 액션(`action_catalog` key 1)은 장치·타깃 질문에 더해
  좌/우 질문(`prompt_camera` 재사용, both 불허)을 하고 `camera:=<선택>`을
  붙인다.

## 3. 첫 화면: 상태 스캔과 안정적인 입력

### 3.1 스캔 내용 (`storage/status.py`)

`scan_pipeline`의 stages를 다음으로 확장한다.

| 단계 | 판정 근거 |
|---|---|
| 실행 환경 | 기존 `_environment_status` |
| left 인트린직 | `_intrinsic_status(root, 'left', …)` |
| right 인트린직 | `_intrinsic_status(root, 'right', …)` |
| left 익스트린직 | `_extrinsic_status(root, 'left', …) ` (현재 미호출 함수를 실제로 사용) |
| right 익스트린직 | `_extrinsic_status(root, 'right', …)` |
| 카메라 장치 | `/dev/video*` 중 index0 노드 수 (`calib_home_ui.capture_devices` 재사용) |
| 카메라 토픽 | left/right `image` 토픽이 ROS 그래프에 보이는가 |
| LiDAR 토픽 | `lidar.points_topic`(`/ouster/points`)이 그래프에 보이는가 |

- 죽은 코드였던 `topic_summary` / `required_topics`를 이 용도로 개편해서
  실제로 호출하거나 대체한다. `--no-topics`는 토픽·장치 검사를 끄는 의미를
  복원하든지 옵션을 제거하든지 한 가지로 정리한다(방치 금지).
- 토픽 조회는 3초 주기 폴링에 견딜 만큼 가벼워야 한다. `subprocess ros2
  topic list` 유지 여부는 자유이되 타임아웃을 짧게 유지한다.
- 추천 사다리(next_message/next_command): 실행 환경 → left 인트린직 → right
  인트린직 → left 익스트린직 → right 익스트린직 → 전부 OK면 유지보수 안내
  (V/D/재측정). 추천 명령에는 해당 카메라 인자가 포함돼야 한다.
- LiDAR 토픽이 없을 때의 안내문은 "LiDAR 드라이버를 별도 터미널에서
  실행하세요"여야 한다. 허브가 드라이버를 대신 켜지 않는다.

### 3.2 화면 갱신 (`tools/calib_home.py`, `calib_home_ui.py`)

- 대시보드를 완전히 출력한 뒤 stdin 프롬프트를 마지막 줄에 표시한다.
- 입력 대기 중에는 대시보드를 다시 그리지 않는다.
- 파일 단계와 장치·토픽 상태는 화면 진입, 메뉴 복귀, `R`에서 다시 읽는다.
- 도구 실행 중에는 허브 화면을 갱신하지 않는다.

## 4. 익스트린직: 사전 점검과 직접 실행

- 좌/우 선택 후 실행 확인 패널에 조건별 충족 여부를 표시한다:
  1. 선택 카메라의 accepted 인트린직 존재 (`latest_calibration_path` 성공 여부)
  2. 선택 카메라 이미지 토픽이 그래프에 보임
  3. LiDAR points 토픽이 그래프에 보임
- 하나라도 미충족이면 y를 눌러도 실행하지 않고, 미충족 조건마다 다음 행동을
  한 줄씩 안내한다(인트린직 먼저 측정 / 카메라 드라이버 확인 / LiDAR 드라이버
  별도 터미널 실행).
- 실행은 `extrinsic_calibrator --camera <left|right> …` 콘솔 스크립트를 직접
  호출한다. `resolve_command`의 console-script 분기가 이미 있으므로 그 경로를
  쓴다. 종료 코드를 그대로 판정해 0이 아니면 실패 스타일(빨강/노랑)로
  보여 준다.
- frame_id 검증(os_lidar)은 사전 점검에 넣지 않는다. 캡처 게이트가 이미
  수행하므로 중복이다.

## 5. 품질·문구 정리

- `quality_summary`와 품질 화면의 카메라 목록에서 `camera`(중립)를 제거하고
  left/right만 남긴다.
- 표·패널 제목의 장식 이모지(폴더·조절기·카메라·안테나·사진기·과녁)를 모두
  제거한다. 상태 구분 아이콘(0장 7항)은 유지한다.
- 안내 문구는 저장소 문서와 같은 한국어 문체를 따르고, 정보가 없는 수식어를
  넣지 않는다.

## 6. 검증

- 갱신 대상 테스트: `test_calib_home.py`, `test_cli_tools.py`,
  `test_artifacts.py` 등 이름 공간 변경의 영향 범위 전부. 인트린직 저장
  이름/토픽 키 분리와 익스트린직 사전 점검 차단은 신규 테스트로 고정한다.
- 절차: `.venv` 활성화 후 `colcon build && colcon test`
  (`/home/user1/ROS2_Workspace/ros2_ws`). zsh에서는 `setup.bash` 대신
  `setup.zsh`를 source한다. 파일 삭제가 있으면 stale build 디렉토리를
  정리한 뒤 빌드한다.
- 실기 확인 항목(수동): LiDAR 드라이버를 켜기 전/후 첫 화면의 LiDAR 토픽
  줄이 스스로 바뀌는지, 익스트린직 차단 안내가 조건별로 맞는지.

## 7. 후속 확정: 익스트린직 카메라 드라이버 자동 실행

2026-08-13 후속 운영자 결정으로 0장 5~6항과 4장의 카메라 토픽 사전 조건을
다음처럼 구체화한다.

- 익스트린직도 left/right와 `/dev/videoN`을 운영자가 매번 직접 선택한다. 고정
  장치-좌우 매핑은 만들지 않는다.
- 선택 side 토픽의 실제 publisher가 0개여야 한다. 기존 publisher가 있으면
  선택 장치의 동일성을 보장할 수 없으므로 기존 드라이버 종료를 안내하고 차단한다.
- accepted 인트린직과 LiDAR points 토픽이 준비되면 허브가 선택 장치로 카메라
  드라이버를 실행하고, 설정된 image topic publisher가 나타난 뒤
  `extrinsic_calibrator`를 직접 실행한다.
- 허브가 시작한 카메라 드라이버는 익스트린직 성공·실패·취소·중단 때 정확한
  process group만 종료한다. 외부 카메라 또는 LiDAR 드라이버는 종료하지 않는다.

## 8. 익스트린직 solve/리뷰 개선 (2026-08-13 후속 확정)

수학(대응점별 residual, x의 전체 순서 argmax, 재solve)은 검증 결과 정상이다.
고치는 것은 표시 방식 세 가지다.

- **리뷰 오버레이를 샷 단위로 표시한다.** 지금 `_review_solution`은 마지막
  캡처 이미지 한 장에 모든 샷의 관측점·재투영점을 그려서, 센서 뭉치를 옮겨
  가며 찍은 세션에서는 이전 샷 점들이 엉뚱한 배경 위에 놓인다. 세션은 이미
  `SampleMetadata.correspondence_ids`로 샷별 대응점을 알고 있으므로, 캡처 때
  샷별 이미지를 세션 동안 메모리에 보관하고 리뷰 창에서 샷 단위로 넘겨 보게
  한다(키로 이전/다음 샷 전환). 각 샷 화면에는 그 샷의 대응점만 그리고,
  품질 요약(mean/p95/max, 인라이어)과 조작 안내는 모든 샷 화면에 공통으로
  표시한다. x의 워스트 선택은 지금처럼 세션 전체 기준을 유지한다.
  `--resume-correspondences`로 불러온 대응점은 solve에는 포함하되 원본 이미지가
  없음을 별도 페이지로 표시하고, 현재 또는 마지막 이미지 위에는 그리지 않는다.
- **샘플마다 실시간 품질을 표시한다.** 대응점이 `min_correspondences` 이상
  모인 뒤부터는 샘플을 추가·되돌릴 때마다 자동으로 재solve해서(수 ms) 라이브
  프리뷰 오버레이에 mean/p95와 합격 여부를 상시 표시한다. solve 실패(퇴화
  배치 등)는 수치 대신 실패 사유 한 줄로 표시하고 캡처는 계속하게 한다.
  기존 s(수동 solve/review) 흐름은 유지한다.
- **대응점 커버리지·잔차 히트맵을 추가한다.** 화면 전체의 투영오차는 정답
  픽셀이 없어 계산할 수 없으므로, 인트린직의 coverage heatmap과 같은 방식으로
  화면을 격자로 나눠 칸별 대응점 수와 잔차 요약을 히트맵으로 만든다. 리뷰
  화면에서 확인할 수 있게 하고, run의 debug PNG로도 저장해 허브 D 메뉴에서
  보이게 한다. 대응점이 없는 칸은 "검증 안 됨"으로 구분해 그쪽에서 샷을 더
  찍도록 유도한다. 전체 클라우드 투영 확인은 기존 `projection_debugger`
  몫으로 남기고 이 패키지 흐름에는 넣지 않는다.
