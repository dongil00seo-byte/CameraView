# CameraView 작업 이력 및 프롬프트 정리 (Work History & Prompt Log)

본 문서는 **CameraView** (`dongil00seo-byte/CameraView`) 프로젝트의 초기 아이디어 제안부터 PRD v3.0, Phase 1 실시간 광학 시뮬레이터, 3D XYZ 기구 CAD, Samsung/3M 특허 기반 편광 Folded Pancake, 1–100 대형 Chessboard, CAD STEP(`.step`/`.stp`) 오버레이, 그리고 독립형 Parasolid→STEP 오프라인 HTML 변환기까지의 **전체 사용자 프롬프트 원문과 구현·검증 이력**을 시간순으로 정리한 문서입니다.

- **저장소**: https://github.com/dongil00seo-byte/CameraView
- **최종 정리일**: 2026-12-30 (KST)

---

## 1. Git 커밋 타임라인 요약

| 순서 | 커밋 해시 | 날짜 | 커밋 메시지 | 핵심 마일스톤 |
| :---: | :---: | :---: | :--- | :--- |
| 1 | `2a7f801` | 2026-07-12 | `Add Camera View Modeling Simulation PRD v2.0` | 초기 비대칭 사선 Pancake IR 카메라 시뮬레이션 PRD v2.0 |
| 2 | `7a612b5` | 2026-12-22 | `Add Camera View Modeling Simulation PRD v3.0` | Code V `.seq`/`.len` 직접 입력·3D 안구/Glint·실시간 2단계 아키텍처 PRD v3.0 |
| 3 | `5af2d99` | 2026-12-22 | `Implement Phase 1 real-time oblique Pancake IR ET simulator prototype` | Phase 1 코어 엔진, SVD PSF, 3D Eye+Glint, CLI, FR-4 검증, 테스트 |
| 4 | `7e5d64a` | 2026-12-22 | `Add 3D XYZ mechanical & optical CAD view for Moohan Pancake + IR ET system` | 4면 3D XYZ 기구·광학 CAD 뷰 및 인터랙티브 3D HTML 시뮬레이터 |
| 5 | `c794357` | 2026-12-23 | `Add custom 3D Iso viewpoint controls and 10x10 chessboard distortion mode` | 3D Iso 자유 시점(Az/El/Zoom/Target XYZ) + 10×10 Chessboard 모드 |
| 6 | `f9a4aa8` | 2026-12-23 | `Upgrade to Samsung/3M polarization-folded 3-lens Pancake and oversized 1-100 numbered chessboard` | Samsung/3M 특허 기반 편광 Folded 3-Lens Pancake + IR FOV 초과 1–100 Chessboard |
| 7 | `d95573d` | 2026-12-27 | `Add CAD STEP (.step/.stp) import, 6-DOF alignment, and ray clearance check` | ISO 10303-21 STEP 로더, 6-DOF 정렬, 광선 간섭 검사, 샘플 하우징 `.step` |
| 8 | `20e5ad1` | 2026-12-27 | `Add standalone offline Parasolid-to-STEP HTML converter and workflow guide` | 오프라인 독립형 Parasolid(`.x_t`/`.x_b`) → STEP 변환 도구 & 가이드 HTML |

---

## 2. 단계별 프롬프트 원문 및 작업 이력

### Step 1. 사선 비대칭 Pancake IR ET 광학계 시뮬레이션 방법론 제안
- **사용자 프롬프트**
  > 저는 카메라렌즈가 있으면 렌즈 설계에 따라서 통과된이미지를 볼수 있는 시스탬을 만들고 싶습니다.
  > Moohan 과제와 같은 pancake lens가 있고 pancake lens 뒤쪽에서 사람눈을 바라보는 IR CAMERA 가 있는 경우 사선으로 바라보는 비대칭.광학계입니다.
  > 이런 상황을 어떻게 시뮬레이션 할 수 있을까요?
  > 방법을 제안해주세요.
- **수행 내용 및 산출물**
  - 회전 대칭 근사가 깨지는 사선(oblique)·비대칭(asymmetric) Pancake + IR ET 광학계에 대해 **2D 비대칭 왜곡 LUT + 공간 가변 비대칭 PSF(SVD/PCA 기저 압축) + 2D Relative Illumination/IR 투과율** 기반 하이브리드 시뮬레이션 아키텍처 제안.
  - 초기 기획서 `PRD_Camera_View_Modeling_Simulation_v2.0.md` 작성 (`2a7f801`).

---

### Step 2. Code V `.seq`/`.len` 직접 입력 · 3D 안구/Glint · 실시간 속도 목표 PRD v3.0 업데이트
- **사용자 프롬프트**
  > 1.code v에서 seq나 lens 형태로 파일을 입력하길 희망합니다. 이것이 더 정확한 방법이라고 생각합니다.
  > 2.입력 장면에 3D눈의 형태와 ir 조명의 위치까지 포함되어야 안구의 glint 변화를 알 수 있습니다.
  > 그리고 pancake lens에서 ir 광선이 지나는 영역은 visible ray가 지나는 부분의 성능을 중시해야하므로 ir camera 성능을 떨어뜨리는 요소가 됩니다.
  > 이 영역을 지나면서 ir camera에서 취득되는 이미지의 영상 왜곡을 적은 시간을 드려서 최대한 빨리 simulatiom 하고 싶습니다.
  >
  > 우선 목표는 실시간 속도 계산으로 하고 향후에 더.기능을.발전 시키고 싶습니다.
  >
  > 반영해서 계획 PRD를 새버전으로 UPDATE 해주세요.
- **수행 내용 및 산출물** (`7a612b5`)
  - [`PRD_Camera_View_Modeling_Simulation_v3.0.md`](../PRD_Camera_View_Modeling_Simulation_v3.0.md) 작성:
    - **Stage 1 (오프라인 특성화)**: Code V `.seq`/`.len` 직접 파싱(6-DOF `DEC`/`DAR`, 비구면, `.mul` IR 코팅), Tier 1(초고속 왜곡 `<1s`) / Tier 2(2D 비대칭 PSF + SVD ≥99.5% 에너지 압축) 및 SHA-256 캐시 설계.
    - **Stage 2A (3D 입력 장면)**: 3D 안구(각막·동공·홍채·눈꺼풀·시선/Eyebox) + 3D IR LED 링 기반 Purkinje P1 Glint 해석적 계산.
    - **Stage 2B (실시간 광학 렌더링)**: 비대칭 역왜곡 워핑 + SVD FFT PSF 컨볼루션 + RI/IR 투과율 감쇠 + FR-4 정량 검증 기준(SVD ≥99.5%, PSNR ≥40 dB, Glint RMS ≤0.5 px) 정의.

---

### Step 3. Phase 1 프로토타입 구현 및 GitHub 커밋
- **사용자 프롬프트**
  > 네 githib에 커밋해주시고, phase 1 프로토타입 구현해주세요.
- **수행 내용 및 산출물** (`5af2d99`)
  - Python 패키지 `cameraview` 전체 Phase 1 구현:
    - `src/cameraview/seq_parser.py`: Code V `.seq` 파서 (6-DOF 편심/틸트, 비구면, 근적외선 850/940 nm 분산, `.mul` IR 투과율).
    - `src/cameraview/raytrace_engine.py`: 벡터화 3D 스큐 광선 추적기 & Stop Ray Aiming.
    - `src/cameraview/codev_extractor.py`: Standalone 백엔드 + Windows Code V 26 COM/매크로 생성기(`FMA`/`PSF`/`TRA`/`IMS`).
    - `src/cameraview/svd_psf.py`, `src/cameraview/optical_pipeline.py`: SVD/PCA 기저 비대칭 PSF 실시간 FFT 합성 파이프라인.
    - `src/cameraview/eye_model.py`: 3D 안구 + 8개 850 nm IR LED P1 각막 Glint 솔버.
    - `src/cameraview/verifier.py`, `src/cameraview/cli.py`: FR-4 정량 검증 및 CLI(`characterize`, `simulate`, `verify`, `export-macro`).
    - 샘플 처방 `samples/moohan_pancake_ir_et.seq` & `samples/ir_et_baseline_no_pancake.seq` 및 단위 테스트 스위트 구축.

---

### Step 4. 3D XYZ 기구적 CAD View 추가
- **사용자 프롬프트**
  > moohan pancake lens 와 ir camera lens 기구적 구성을 xyz 좌표로 보여줄수 있는 CAD view도 추가해주세요. 기구적 전체 시스템을 시각적으로 확인하고 싶습니다. 추가해주세요
- **수행 내용 및 산출물** (`7e5d64a`)
  - `src/cameraview/cad_layout.py`: `.seq`의 모든 광학면·렌즈 외형·조리개·틸트된 IR CMOS 센서·안구·IR LED·3D 스큐 광선/Glint 반사 경로를 **안구 원점(0,0,0) 글로벌 XYZ(mm)** 좌표로 추출.
  - 4면 공학 CAD 도면(3D Isometric, Side Y-Z, Top X-Z, Front X-Y) CLI `cameraview cad` 추가.
  - `scripts/interactive_template.html` & `scripts/export_interactive_viewer.py`: 브라우저에서 마우스 드래그/줌으로 3D XYZ 기구 CAD와 실시간 IR 카메라 영상을 동시에 확인하는 60fps 인터랙티브 HTML 시뮬레이터 구축.

---

### Step 5. 3D Iso 임의 시점 조정 & 10×10 Chessboard 왜곡 검증 옵션
- **사용자 프롬프트**
  > 1.3D Iso를 view point를 내가 임의로 조정할 수 있는 기능을 추가 해주세요.
  > 2. 눈의 위치에 10 by 10 chess pattern 을 넣어서 pancake lens에 의한 이미지 왜곡이나 변형을 볼수 있는 옵션이 있었으면 좋겠습니다.
  >
  > 두가지를 반영해서 수정해주세요.
- **수행 내용 및 산출물** (`c794357`)
  - **3D Iso 자유 시점 제어**:
    - CLI: `--elev`, `--azim`, `--target-xyz X Y Z`, `--span-mm` 옵션 추가.
    - 인터랙티브 HTML: `Azimuth`, `Elevation`, `Zoom`, `Target X/Y/Z` 슬라이더와 마우스 Orbit/Pan(Shift+Drag)/Wheel Zoom 양방향 동기화 + `IR Cam Zoom` 프리셋.
  - **10×10 Chessboard 타겟 모드**:
    - 안구 위치(`Z=0`)에 물리적 3D 10×10 체스보드 평면을 배치하고 81개 내부 코너의 이상적/왜곡 좌표 및 변위 벡터(`px`)를 실시간 시각화 (`--scene chess` 및 HTML `Scene: 10×10 Chess` 전환).

---

### Step 6. IR FOV 초과 1–100 넘버링 Chessboard & Samsung/3M 특허 기반 편광 Folded Pancake
- **사용자 프롬프트**
  > 1.chess pattern의 크기가 IR 카메라 fov보다 커야합니다. CHESS PATTERN 안에 1부터 100까지 숫자도 써주세요.
  > 2.pancake lens는 편광을 이용한 folded system으로 변경해주세요. pol. qwp, 3m RP 등으로 구성되며 3M에서 관련 특허를 출원 했습니다.
  > 삼성전자도 특허 출원이 되어 있습니다. 삼성전자 특허를 검색해서 실시예를 반영해주세요.
  > IR cam.을 반영한 특허도 있습니다.
  >
  > 추가로 수정해주세요.
- **수행 내용 및 산출물** (`f9a4aa8`)
  - **IR FOV 초과 1–100 넘버링 Chessboard**:
    - 안구 평면 IR 카메라 FOV(`31.40 × 26.18 mm`)를 사방으로 완전히 덮는 **`42.0 × 42.0 mm` (FOV Fill 100%)** 기본 크기로 확대.
    - 각 칸에 1~100 고대비 굵은 숫자를 3D 물리 텍스처로 렌더링(IR 렌즈 도립 `fx<0, fy<0` 자동 보정으로 정립 출력) + Convex Hull 기반 FOV 외곽 코너 클램핑 방지.
  - **Samsung Electronics & 3M 특허 기반 편광 Folded 3-Lens Pancake**:
    - 반영 특허:
      - **Samsung Electronics `US 2026/0267157 A1` / `WO 2025/095631 A1` (`PCT/KR2024/016933`)**: 3매 렌즈(`L1 COP`, `L2 POLYCARB`, `L3 PMMA`) + 눈 쪽 `Hard Protective Layer + Cleanup POL + 3M RP + QWP2` 및 이격 `Half-Mirror` 구조.
      - **3M Innovative Properties `US 11,927,783 B2`, `US 10,747,003 B2`, `US 10,564,427`**: 다층 고분자 반사편광판(`3M RP/APF`, 850 nm ~86% 투과) + 곡면 `50/50 Half-Mirror` (~88% NIR 통과).
      - **Samsung Electronics `US 2026/0390589 A1` (`US 12,831,392 B2`, `US 2026/0340769 A1`)**: OLEDoS 패널(`Z=31.5 mm, ±11 mm`) 및 눈썹 가림을 회피하는 하단 가장자리 사선 IR ET 카메라(`X=+4.2, Y=-13.5, Z=35.0 mm`, `ADE=21.45°, BDE=6.50°`, 총 사선각 `24.7°`).
    - 3D CAD에 편광 필름 적층(`POL+HC`, `3M RP`, `QWP2`, `HM 50/50`, `POL+QWP1`), OLEDoS 패널, 그리고 실제 3D 스넬 굴절·반사 기반 **Visible 3-Pass Folded 광선 추적** 추가.
    - FR-4 재검증 결과: **SVD `K=8 (99.76%)`, 패턴 `PSNR 58.34 dB`, `SSIM 0.9999`, Glint 오차 `0.1488 px RMS`** (전 항목 PASS).

---

### Step 7. GitHub 접속 링크 확인
- **사용자 프롬프트**
  > github 접속 링크 알려주세요
- **수행 내용**
  - 저장소 메인, 최신 커밋, `.seq` 처방 파일 직접 URL 안내.

---

### Step 8. CAD STEP (`.step` / `.stp`) 파일 로드 옵션 추가
- **사용자 프롬프트**
  > cad step 파일을 넣을수 있는 옵션도 추가될수 있도록 주가 update가 필요합니다.
- **수행 내용 및 산출물** (`d95573d`)
  - `src/cameraview/step_loader.py`: 외부 의존성 없는 내장 **ISO 10303-21 (AP203/AP214/AP242) STEP B-Rep 파서** + 선택적 OpenCASCADE(`OCP`) 백엔드(`pip install -e ".[step]"`), 6-DOF 좌표 정렬(`transform_step_model`), **광선-하우징 간섭 자동 검사(`check_step_ray_clearance`, Möller–Trumbore)** 구현.
  - `samples/moohan_housing_holder.step`: Pancake 3매 경통 + IR 시야 노치가 반영된 OLEDoS 후면 프레임 + 하단 사선 IR 카메라 경통/브래킷 표준 AP214 샘플 파일 생성 (**34/34 광선 CLEAR** 검증).
  - CLI `cameraview cad --step ... --step-offset ... --step-rot ... --step-scale ...` 및 4면 CAD 도면 오버레이 연동.
  - 인터랙티브 3D HTML 뷰어에 **`Import .STEP / .STP`**, **3D 캔버스 드래그 앤 드롭**, 원클릭 **`Sample Housing (.step)`**, **실시간 6-DOF 정렬 슬라이더** 및 순수 JS ISO 10303-21 파서 추가.
  - 신규 단위/통합 테스트 `tests/test_step_loader.py` 추가 (**pytest 13/13 PASS**).

---

### Step 9. Parasolid 라이선스 확인 및 무료 GitHub STEP 변환기 조사
- **사용자 프롬프트**
  > 파라솔리드 파일로된 cad파일은 라이센스 문제로 반영이 어려운지 확인해주세요.
  > 파라솔리드파일 cad를 step cad로 변경하는 무료 github code가 있나요? 검색해주세요.
- **수행 내용**
  - **라이선스 및 기술 검토**: Siemens Parasolid 공식 커널/SDK는 유료 상용 독점 소프트웨어이며 OpenCASCADE/FreeCAD 무료 기본판은 미지원(OCCT Parasolid 모듈은 상용 애드온). 최신 스키마 파일(`SCH_*`, `pschema`) 역시 Siemens 저작물로 공개 배포 불가.
  - **무료 오픈소스 GitHub 조사 결과**:
    1. `monozukuri-ai/parasolid-kit` (**MIT & Apache-2.0**, Rust + Python, `pip install "parasolid-kit[occt]"`로 제한된 서브셋 내 STEP AP242 변환 지원 — 기업·로컬 환경 최우선 권장).
    2. `cehaho/OpenSW` (**AGPL-3.0**, SolidWorks/FreeCAD 애드온 `.x_t`/`.x_b` → STEP 변환 — 배포 시 소스 공개 의무 주의).
    3. `cadmpeg/cadmpeg` (**Apache-2.0**, Rust CLI — 현재 Parasolid는 L0 파싱 단계).

---

### Step 10. Parasolid → STEP 변환 독립 실행형 HTML 파일 작성 및 커밋
- **사용자 프롬프트**
  > 파라솔리드 파일 cad를 step으로.변경하는 방법을 독립된 html파일로 작성해서 commit 해주세요
- **수행 내용 및 산출물** (`20e5ad1`)
  - [`tools/parasolid_to_step.html`](../tools/parasolid_to_step.html) 작성 (외부 CDN 의존성 0%, 100% 로컬 오프라인 실행, 사내 기밀 도면 보안 유지):
    - **탭 1**: `.x_t`/`.x_b` 헤더·포맷·`SCH_*` 스키마 자동 진단, `parasolid-kit` 호환성 판정, 순수 JS 해석 형상 `.x_t` → ISO 10303-21 AP214 `.step` 변환 + 3D Orbit 미리보기 + 샘플 `.x_t` 내장(생성된 `.step`의 `CameraView` 왕복 로드 검증 완료).
    - **탭 2**: `parasolid-kit[occt]` 및 `OpenSW` 오프라인 로컬 변환 CLI/Python 동적 명령 생성기.
    - **탭 3**: Siemens NX, SolidWorks, Solid Edge, PTC Creo 무손실 STEP Export 체크리스트 및 보안 수칙.
    - **탭 4**: 솔루션별 라이선스·정밀도 비교표 및 `CameraView` 연동 명령.

---

### Step 11. 작업 이력 및 프롬프트 정리 문서 GitHub 커밋/푸시
- **사용자 프롬프트**
  > 작업했던 이력과 prompt를 정리해서, github에 push and commit해주세요.
- **수행 내용**
  - 본 문서(`docs/WORK_HISTORY_AND_PROMPTS.md`) 작성 및 `README.md` 링크 연결 후 GitHub `main` 브랜치 커밋·푸시.

---

## 3. 최종 검증 요약

| 검증 항목 | 결과 | 비고 |
| :--- | :---: | :--- |
| 단위·통합 테스트 (`pytest`) | **13 / 13 PASS** | `.seq` 파서, SVD PSF, 3D 안구/Glint, 1–100 Chessboard, 3D CAD, STEP 로더/간섭, FR-4 |
| FR-4 SVD 에너지 보존 (`K=8`) | **99.76%** | 목표 ≥ 99.5% PASS |
| FR-4 2D 패턴 복원 정확도 | **PSNR 58.34 dB / SSIM 0.9999** | 목표 ≥ 40 dB PASS |
| FR-4 Corneal P1 Glint 정밀도 | **0.1488 px RMS** (max 0.2022 px) | 목표 ≤ 0.5 px PASS |
| 샘플 STEP 하우징 광선 클리어런스 | **34 / 34 CLEAR** (0 clipped) | `samples/moohan_housing_holder.step` |
| 독립 HTML XT→STEP→CameraView 왕복 | **PASS** | 8 faces, 31 edges, 576 tris 정상 로드 |
