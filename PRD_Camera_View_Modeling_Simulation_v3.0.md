# PRD v3.0: Camera View Modeling Simulation
## 사선 배치 IR Eye-Tracking 카메라의 Pancake 렌즈 투과 뷰 실시간 시뮬레이터

> **버전**: 3.0
> **작성일**: 2026-12-22
> **기반 문서**: `PRD_Camera_View_Modeling_Simulation_v2.0.md`, Code V 26 매뉴얼 전체 세트(`10.Code V_26_manual`)
> **v2.0 대비 주요 변경**: ① Moohan류 사선·비대칭 광학계(Visible 우선 설계 Pancake 영역을 IR이 사선 투과하며 발생하는 왜곡·열화) 문제 정의 구체화 ② Code V `.seq`/`.len` 직접 입력 기반 단일 진실 원천(Single Source of Truth) 및 초고속 왜곡 미리보기 티어 신설 ③ 3D 안구 형상 + 3D IR LED 조명 위치 기반 Glint(각막 반사점) 변화 시뮬레이션 필수 요구사항화 ④ 비대칭 PSF 실시간 연산(SVD/PCA 기저 분해) 및 실시간 3D 안구 렌더러 분리 ⑤ 실시간 속도 최우선 Phase 1 → 3D 깊이/직접 광선추적/고스트 확장 로드맵(Phase 1~3) 재설계 (§8 변경 이력 참조)

---

## 1. 개요

### 1.1 배경 및 문제 정의

Moohan과 같은 XR HMD 아키텍처에서 Pancake 렌즈의 유효 광학 영역은 **가시광(Visible) 디스플레이 성능(해상력·왜곡·시야각)을 최우선으로 최적화**되어 있다. 반면 Eye-Tracking(ET)용 IR 카메라는 Pancake 렌즈 뒤쪽에서 사람 눈을 **사선(Oblique)으로 바라보는 비대칭 광학계(Tilt + Decenter)** 구조를 취한다.

이로 인해 IR 광선은 가시광용으로 설계된 Pancake 영역을 사선으로 공유·투과하게 되며, IR 카메라 관점에서는 다음의 성능 열화가 필연적으로 발생한다.

- **비대칭 기하 왜곡**: 방사 대칭(Barrel/Pincushion)이 아닌 키스톤(Keystone) + 비등방성 고차 왜곡 발생 → 동공 윤곽 및 각막 Glint(Purkinje Image P1) 위치 왜곡
- **공간가변 비대칭 수차**: 틸트·디센터로 인해 필드 위치별 코마·비점수차·상면 만곡(기울어진 초점면, Scheimpflug 효과)이 비대칭적으로 급변
- **비대칭 비네팅 및 투과율 저하**: 사선 입사각(AOI) 변화 및 유효구경 클리핑에 따른 광량 불균일 및 Glint 소실

따라서 설계 단계에서 **Code V 렌즈 파일(`.seq`/`.len`)을 직접 입력**하여, 가시광 우선 Pancake 영역을 통과했을 때 IR 카메라가 취득할 **3D 눈 및 IR Glint 영상의 왜곡·열화를 최소한의 시간으로 최대한 빠르게(실시간) 시뮬레이션하고 정량 평가**할 수 있는 시스템이 필요하다.

### 1.2 핵심 설계 원칙

1. **실시간 속도 최우선 (Real-Time First)**: 1차 목표는 설계안·안구 자세·IR LED 위치 변경 시 **실시간(≥30fps)** 으로 왜곡 및 화질 열화를 즉각 확인하는 것이다. 전 픽셀 광선추적은 실시간 경로에서 배제한다.
2. **Code V `.seq`/`.len` 직접 입력 (Single Source of Truth)**: 수동 파라미터 재입력 없이 실제 광학 설계 파일(`.seq`/`.len`)을 그대로 입력받아 물리적 정확도를 보장한다.
3. **2단계 파이프라인 + 2-티어 추출**: 오프라인 특성화(Code V 자동화) → 실시간 GPU 렌더링/후처리 구조를 유지하되, **초고속 왜곡 미리보기 티어(수 초)** 와 **풀 광학 특성화 티어(PSF 포함)** 를 분리해 설계 반복 시간을 최소화한다.
4. **3D 안구 + IR 조명 기반 Glint 재현**: 2D 평면 이미지가 아닌 **3D 안구 기하와 3D IR LED 위치**를 입력 장면에 포함하여 시선 이동·안구 위치 변화·LED 배치 변경에 따른 **Glint 변화**를 실시간 확인한다.
5. **단계적 고도화 (Phased Evolution)**: Phase 1에서 실시간 왜곡·PSF·Glint 파이프라인을 완성하고, Phase 2~3에서 다중 깊이(Scheimpflug), `.seq` 직접 GPU 광선추적, IR 고스트/미광으로 점진 확장한다.

### 1.3 물리적 전제 — IR 경로 단순화 (v1.0/v2.0 계승)

Pancake의 편광 폴딩 스택(Half-mirror → QWP → Reflective Polarizer)은 **가시광 디스플레이 경로에만 작용**한다. ET 카메라의 IR(850nm/940nm)은 편광 폴딩 없이 스택을 직진 투과하므로, 1차 모델은 **비대칭 순차(Sequential) 굴절 투과 문제**로 정식화한다.

- 기본 티어에서는 Mueller/Jones 편광 데이터 및 비순차 도구(LightTools/Speos)를 배제하고 **스칼라 IR 투과율(`.mul` 코팅) + IR 굴절률**만 사용
- 단, 사선 배치 + 고휘도 IR LED 특성을 고려해 **2면 고스트(GHO) → 편광(POL) → 비순차** 3단계 에스컬레이션 경로를 유지(§7)

---

## 2. 시스템 아키텍처

```
[입력 1: 렌즈 설계]                                   [입력 2: 3D 눈 & IR 조명]
Code V 파일 (.seq / .len)                             3D 안구 파라미터 (시선/Eyebox/동공/눈꺼풀)
 (Pancake[Tilt/Decenter] + IR 카메라 결합계)            + 3D IR LED 어레이 (위치/배광/광도)
        │                                                       │
        ▼                                                       ▼
┌─────────────────────────────────────────┐       ┌──────────────────────────────────────┐
│ Stage 1: 오프라인 특성화 (Code V 26)      │       │ Stage 2A: 실시간 3D 안구/Glint 렌더러  │
│  자동화: Python COM API (배치/캐시)        │       │  (GPU 래스터 + 해석적 각막 Glint 계산)  │
│  ├─ [Tier 1 초고속] 2D 왜곡 LUT + 비네팅  │       │  ├─ IR 카메라 입사동공/Chief Ray 정합  │
│  └─ [Tier 2 풀모드]                      │       │  ├─ 3D 각막 정반사 P1 Glint 생성       │
│      ├─ FMA: 2D 비대칭 PSF Centroid 왜곡 │       │  └─ 출력: IR 휘도 + Depth + Glint GT   │
│      ├─ PSF: 2D 희소 그리드 PSF 배열      │       └──────────────────┬───────────────────┘
│      │   └─ SVD/PCA 기저 분해 (K=8~16)   │                          │
│      ├─ FMA: 2D Zernike 파면 계수 맵      │                          ▼
│      └─ TRA: 사선 RI·IR 투과율 맵         │       ┌──────────────────────────────────────┐
│                                         │ .npz  │ Stage 2B: 실시간 GPU 광학 후처리       │
│  ※ 캐시 키: 파일 해시 + 파장 + 구성       ├──────▶│  1. 2D 비대칭 왜곡 역매핑 (LUT)        │
└───────────────────┬─────────────────────┘       │  2. SVD 기반 공간가변 PSF 컨볼루션     │
                    │                             │     (Fast 모드 시 생략/토글 가능)       │
                    │ 검증 (Ground Truth)          │  3. 사선 RI·비네팅·IR 투과율 보정       │
                    ▼                             │  4. 검출기 픽셀 블러 + IR 센서 노이즈   │
          Code V IMS (2D Image Sim)               │  5. 실시간 분석 HUD (왜곡/Glint 오차)  │
          + Mitsuba 3 (오프라인 3D 기준) ─────────▶│  출력: 실시간 ET 카메라 뷰 (≥30fps)     │
                                                  └──────────────────────────────────────┘
```

### 2.1 실행 티어 및 구현 경로

| 구분 | 구성 | 처리 시간 | 주 용도 |
|---|---|---|---|
| **Tier 1. 초고속 왜곡 미리보기 (Fast Distortion Mode)** | `.seq`/`.len` → 2D 왜곡 LUT + 비네팅/RI만 추출 → 실시간 3D 안구/Glint + GPU 왜곡 리매핑 | 특성화 수 초 / 렌더링 **≥60fps** | Pancake/IR 배치 변경 시 **가장 빠른 왜곡·Glint 이동 확인** |
| **Tier 2. 풀 실시간 광학 모드 (Full Real-Time Mode)** | Tier 1 + 2D 비대칭 PSF(SVD 기저 압축) + 공간가변 컨볼루션 + 검출기 블러 | 특성화 수십 초~수 분(1회 캐시) / 렌더링 **≥30fps** | 주 산출물 — 왜곡 + 비대칭 블러 + Glint 열화 통합 실시간 시뮬레이션 |
| **Tier 3. 정밀 검증 기준선 (Reference / Ground Truth)** | 2D 기준: Code V **IMS** / 3D 기준: **Mitsuba 3**(오프라인 비편광) 및 Phase 3 직접 `.seq` 광선추적 | 프레임당 수 초~수십 초 | Tier 1/2 정확도 정량 검증 (PSNR, 왜곡·Glint 좌표 오차) |

> **v3.0 핵심 변경 (렌더러 역할 분리)**: v2.0에서는 Mitsuba 3를 실시간 입력 장면 생성기로 가정했으나, 3D 안구 회전 및 IR LED 드래그에 **≥30fps 실시간 반응**하려면 몬테카를로 패스트레이서 대신 **경량 GPU 3D 안구/Glint 렌더러**(OpenGL/Vulkan/PyTorch3D 또는 커스텀 CUDA/GLSL 셰이더)를 실시간 프런트엔드로 두고, Mitsuba 3는 **오프라인 고충실도 3D 기준 검증기**로 분리한다.

---

## 3. 기능 요구사항

### FR-1. Code V `.seq`/`.len` 입력 및 오프라인 특성화 (Stage 1)

| ID | 요구사항 | Code V 기능 / 구현 방식 | 우선순위 |
|---|---|---|---|
| FR-1.1 | **`.seq` / `.len` 파일 직접 입력**: 사용자가 Pancake + 사선 IR 카메라 결합 설계 파일(또는 분리된 두 파일 + 6-DOF 상대 자세 파라미터)을 직접 지정해 파이프라인에 로드 | Code V COM API (`in`/`res`), 자동 파일 해시 캐싱 | MUST |
| FR-1.2 | **비대칭 2D 전체 필드 샘플링**: 회전대칭 가정을 완전 배제하고 전체 2D 시야(FOV)에 대해 균일 또는 적응형 2D 그리드로 특성화 수행 | Code V **FMA** / PSF 2D 필드 루프 | MUST |
| FR-1.3 | **PSF Centroid 기반 비대칭 왜곡 맵 추출**: 사선 코마 수차로 Chief Ray와 에너지 중심이 어긋나는 문제를 보정하기 위해 **PSF centroid 기반 왜곡**을 기본 정의로 사용 (단, Tier 1 초고속 모드에서는 Chief Ray 왜곡 LUT로 선제 미리보기 제공) | FMA (PSF centroid-based distortion) / Real Ray Trace | MUST |
| FR-1.4 | **2D 희소 필드 PSF 배열 + SVD/PCA 기저 압축**: 비대칭 PSF를 2D 그리드에서 추출한 뒤, 오프라인 단계에서 SVD/PCA로 $K$개(기본 8~16개) 기저 커널과 2D 공간 가중치 맵으로 사전 분해·저장 | Code V PSF 옵션 + Python(NumPy/SciPy SVD) | MUST |
| FR-1.5 | **2D Zernike 파면 계수 맵 추출**: 수차 분석 및 향후 고밀도 보간·초점면 분석용으로 필드별 Fringe Zernike 계수 추출 | **FMA** (Diagnostic Analysis Ch.9) | MUST |
| FR-1.6 | **사선 Relative Illumination(비네팅) + IR 스칼라 투과율 맵**: Pancake 면별 `.mul` 다층막 코팅 및 사선 AOI에 따른 투과율과 경통/유효구경 클리핑 반영 | **TRA** (Systems Analysis Ch.2) + `.mul` | MUST |
| FR-1.7 | **IR 파장 및 입사동공 메타데이터 추출**: 850nm/940nm 선택 지원. Stage 2A 3D 렌더러 정합을 위해 IR 카메라의 **유효 입사동공(Entrance Pupil) 3D 위치·자세·시야각 및 기준 물체면 기울기**를 함께 덤프 | LDM WL + COM API 광선 데이터 추출 | MUST |
| FR-1.8 | **2-티어 추출 및 캐시 아카이브**: Tier 1(초고속 왜곡·RI)과 Tier 2(풀 PSF·SVD·Zernike)를 분리 실행 가능하며, 결과를 단일 아카이브(`.npz` + 메타 `.json`)로 직렬화·재사용 | Python `win32com` 배치 자동화 | MUST |

### FR-2. 3D 안구 및 IR 조명 시뮬레이션 (Stage 2A)

| ID | 요구사항 | 구현 상세 | 우선순위 |
|---|---|---|---|
| FR-2.1 | **파라미터 기반 3D 안구 모델**: 각막(곡률 반경·비구면 계수·정반사율), 홍채(텍스처/IR 반사율), 동공(직경 2~7mm 가변), 공막, 상·하 눈꺼풀(개폐도)을 포함하는 3D 안구 메시/해석 모델 제공 | GPU 실시간 3D 렌더러 (GLSL/CUDA/PyTorch) | MUST |
| FR-2.2 | **안구 시선 및 Eyebox 실시간 제어**: 시선 각도(Gaze Yaw/Pitch, 예: ±30°), 안구 3D 위치(Eyebox X/Y 오프셋, Eye Relief Z 변화)를 UI 슬라이더 또는 배치 스크립트로 실시간 제어 | 실시간 파라미터 바인딩 | MUST |
| FR-2.3 | **3D IR LED 어레이 모델링**: 다수(예: 4~16개)의 IR LED별 **3D 위치(X, Y, Z), 발광 방향 벡터, 배광 패턴(Lambertian/FWHM), 상대 광도, 개별 On/Off**를 설정 가능 | JSON/UI 프리셋 + 실시간 편집 | MUST |
| FR-2.4 | **각막 정반사(P1 Glint) 실시간 생성**: 각 IR LED에서 출발해 3D 각막 표면에서 반사되어 사선 IR 카메라 입사동공으로 향하는 **1차 Glint(Purkinje Image P1)** 의 정확한 3D 위치·크기·휘도·가림(눈꺼풀/코/경통)을 계산 | 해석적 Ray-Surface 반사 또는 실시간 GPU 레이캐스트 | MUST |
| FR-2.5 | **광학계 시점 정합(Chief-Ray Alignment)**: 3D 안구 렌더러의 가상 카메라 포즈 및 투영 행렬을 FR-1.7의 **Pancake+IR 결합계 입사동공 및 Chief Ray 매핑**에 정합시켜, 사선 시점에서의 동공 타원화 및 Glint 시차가 물리적으로 일치하도록 보장 | 역방향 광선 기반 투영 정합 | MUST |
| FR-2.6 | **Ground Truth 메타데이터 동시 출력**: 각 프레임마다 렌즈 왜곡 적용 전·후의 **동공 중심/타원 좌표, 각 LED별 Glint 2D 픽셀 좌표(가시 여부 포함), 깊이 맵(Depth Map)** 을 함께 출력 | 후속 ET 평가·분석 HUD 입력 | MUST |

### FR-3. 실시간 GPU 광학 후처리 및 분석 UI (Stage 2B)

| ID | 요구사항 | 우선순위 |
|---|---|---|
| FR-3.1 | **2D 비대칭 왜곡 리매핑**: FR-1.3의 2D 비대칭 LUT를 사용해 GPU 역방향 매핑(Backward Warping, Bicubic/Bilinear 보간)으로 키스톤·비등방성 왜곡을 실시간 적용 | MUST |
| FR-3.2 | **SVD/PCA 기반 공간가변 비대칭 PSF 컨볼루션**: $\text{PSF}(x,y) \approx \sum_{k=1}^{K} w_k(x,y) B_k$ 분해를 이용해 $K$회 FFT 컨볼루션 가중합으로 비대칭 수차를 실시간 재현 (Tier 1 모드에서는 토글 OFF 가능) | MUST |
| FR-3.3 | **사선 RI·비네팅·IR 투과율 보정**: FR-1.6 맵 기반 픽셀별 감쇠 및 클리핑 마스크 적용 | MUST |
| FR-3.4 | **센서 모델링**: 검출기 픽셀 개구 블러(rect 컨볼루션), 노출/게인, IR 센서 샷/리드 노이즈 및 양자화(8/10/12-bit) | SHOULD |
| FR-3.5 | **실시간 성능 목표**: ET 센서 해상도(예: 400×400 ~ 1080p) 기준 **Tier 1 ≥60fps, Tier 2 ≥30fps** (단일 GPU) | MUST |
| FR-3.6 | **실시간 왜곡·Glint 분석 뷰어**: 원본(핀홀) vs Pancake 투과 뷰 나란히/분할 비교, 2D 왜곡 벡터장 오버레이, **Glint별 왜곡 이동량(px) 및 소실 경고**, 동공 축비 변화, `.seq`/`.len` 설계안 A/B 즉시 스위칭 비교 | SHOULD |

### FR-4. 검증 및 정확도 평가

| ID | 요구사항 | 우선순위 |
|---|---|---|---|
| FR-4.1 | **Code V IMS Ground Truth 검증 (2D)**: 동일 `.seq`/`.len`과 동일 2D 테스트 패턴(체커보드, 도트 어레이, 눈 이미지)에 대해 IMS 출력과 GPU 파이프라인 출력을 정량 비교 (PSNR/SSIM, 도트 중심 왜곡 잔차) | MUST |
| FR-4.2 | **비대칭 필드 샘플링 밀도 검증**: IMS PSF diagnostic grid 및 인접 필드 PSF 변화량으로 2D 그리드 밀도(예: 11×11 vs 15×15)와 SVD 기저 수 $K$의 충분성 검증 | MUST |
| FR-4.3 | **3D Glint 위치 정밀도 검증**: 오프라인 Mitsuba 3 또는 Code V 실제 광선추적(Real Ray Trace)으로 계산한 특정 시선/LED의 Glint 상면 도달 좌표와 실시간 파이프라인 출력 Glint 좌표를 정량 비교 (서브픽셀 오차) | MUST |
| FR-4.4 | **검출기 블러 정합**: IMS detector convolution 설정과 GPU 검출기 블러 설정 일치 검증 | SHOULD |

---

## 4. 비기능 요구사항 — 샘플링·성능·정확도 규격

> 기준: `doc/ExamplesLibrary/PSF_ComputationParameters`, Code V IMS 기본값, 사선 비대칭 ET 카메라 요구 정밀도

| 항목 | 규격 | 비고 |
|---|---|---|
| **실시간 프레임레이트** | Tier 1(왜곡+Glint) **≥60fps**, Tier 2(풀 PSF 포함) **≥30fps** | 1080p 이하, 단일 GPU 기준 |
| **오프라인 특성화 소요시간** | Tier 1(왜곡+RI) **≤15초**, Tier 2(풀 특성화) **≤5분** | `.seq`/`.len` 1건 기준, 결과 캐시 재사용 |
| **PSF 필드 샘플 (비대칭 2D 필수)** | 기본 **11×11**, 정밀 **15×15** (1D 방사 샘플링 금지) | 사선 비대칭 수차 급변 구간 대응 |
| **PSF transform grid** | 기본 128×128, 정밀 512×512 | IMS 기본값 128 |
| **동공 광선 수 (rays across diameter)** | 기본 64, 정밀 128 | 사선 동공 클리핑 정밀 반영 |
| **SVD/PCA PSF 기저 수 ($K$)** | 기본 $K = 12$ (범위 8~24), 누적 에너지 **≥99.5%** | 기저 수 자동 선택 옵션 제공 |
| **Nyquist 조건** | PSF 샘플 간격 ≤ $\lambda \cdot F\# / 2$, ET 픽셀 피치와 교차 검증 | 850/940nm 기준 |
| **Zernike 항 수** | 기본 Fringe 37항, 고차 비대칭계 필요 시 64항 확장 | FMA 출력 설정 |
| **영상 정확도 목표 (vs IMS)** | 동일 2D 입력 기준 **PSNR ≥ 40 dB** | FR-4.1 |
| **왜곡·Glint 좌표 정확도** | 특징점/Glint 중심 잔차 **≤ 0.5 px (RMS)** | ET 알고리즘 민감도 기준 |
| **고정밀 티어 (선택)** | BSP(Beam Synthesis Propagation) 회절 정밀 PSF | Pancake 미세 구조/회절 이슈 시 |

---

## 5. 사선 비대칭 렌즈 모델링 지침 (Pancake + IR ET)

1. **결합 순차 모델 구성 (6-DOF Coordinate Break)**
   - Pancake 렌즈 광축과 IR 카메라 광축의 6-DOF 상대 배치(`XDE/YDE/ZDE`, `ADE/BDE/CDE`, `DAR/BEN/REV`)를 단일 `.seq`/`.len`에 통합한다.
   - 눈(Object) → Pancake(사선 투과) → IR 카메라 렌즈 → IR 센서(Image) 경로(또는 역추적 경로)를 일관되게 유지하고, 사선·광각에서의 동공 이동을 고려해 **정확한 Ray Aiming(실제 Stop 중심 탐색)** 을 활성화한다.
2. **Visible 우선 영역 공유 구간 모델링**
   - Pancake의 가시광 최적화 면(비구면/자유곡면/프레넬 등)과 실제 유효구경(Clear Aperture)을 변경 없이 그대로 유지하고, IR 파장(850/940nm)의 유리·플라스틱 분산 데이터($n(\lambda)$)만 정확히 매핑한다.
   - Half-mirror·QWP·RP 면은 `coating/*.mul` 다층막 코팅 데이터를 부착해 사선 입사각(AOI)에 따른 스칼라 IR 투과율이 TRA에 자동 반영되게 한다.
3. **기울어진 물체면(Tilted Object Plane) 기준 설정**
   - 사선 시점에서 안구 각막 정점과 눈꺼풀 평면이 광축에 대해 기울어져 있으므로, 기준 물체면 역시 실제 안구 방향에 맞춰 틸트 설정하여 Phase 1에서도 초점면 오차를 최소화한다.
4. **초광각 IR 카메라 대응**
   - IR 카메라 렌즈 자체가 초광각(예: FOV > 90°)인 경우 극좌표/각도 기반 매핑 및 Tangential/Sagittal 로컬 좌표 처리를 병행한다.

---

## 6. 단계별 발전 로드맵 (Phased Evolution)

우선 **실시간 속도 + `.seq`/`.len` 입력 + 3D 눈/Glint 왜곡 시뮬레이션(Phase 1)** 을 빠르게 완성하고, 이후 물리 정밀도와 분석 기능을 단계적으로 확장한다.

### Phase 1: 실시간 왜곡·PSF·Glint 시뮬레이터 MVP (1–10주, 최우선 목표)

| 주차 | 마일스톤 | 핵심 산출물 |
|---|---|---|
| **1–2** | 사선 비대칭 `.seq`/`.len` 표준 모델 정비 + COM API **Tier 1(초고속 왜곡·RI)** 자동 추출 | 결합 `.seq` 샘플, Tier 1 추출 스크립트 |
| **3–4** | **실시간 3D 안구 + IR LED Glint 렌더러** 구축 (시선/Eyebox/LED 위치 제어 + 입사동공 정합) | 실시간 3D Eye/Glint 렌더러 v0 |
| **5** | GPU **Tier 1 실시간 왜곡 파이프라인** 연동 (`.seq` → 수 초 추출 → ≥60fps 왜곡·Glint 확인) | **초고속 왜곡 시뮬레이터 MVP** |
| **6–7** | COM API **Tier 2(2D 비대칭 PSF + SVD 압축 + Zernike + TRA)** 완성 + GPU **SVD 공간가변 PSF 컨볼루션** 구현 | 풀 실시간 파이프라인 (≥30fps) |
| **8** | **Code V IMS(2D) + 실제 광선(Glint 좌표)** 정량 검증 세트 구축 및 오차 튜닝 | 정량 검증 리포트 (PSNR/좌표 오차) |
| **9–10** | 실시간 분석 HUD(왜곡 벡터, Glint 이동량, 설계안 A/B 비교), GHO 1차 고스트 검토, 문서화 | **v1.0 릴리스** |

### Phase 2: 3D 근거리 깊이(Scheimpflug) 및 ET 성능 정량화 (향후 확장 1)

- **다중 깊이 레이어(Multi-Depth Slice) PSF 보간**: 각막–홍채–눈꺼풀 깊이 구간을 3~5개 슬라이스로 특성화하고, Stage 2A의 Depth Map을 이용해 **사선 기울어진 초점면과 근거리 디포커스 블러**를 실시간 근사
- **ET 알고리즘 연계 평가**: 시뮬레이션 출력 영상에 동공/Glint 검출 및 Gaze 추정 모델을 연결해 Pancake/IR 설계안별 **Gaze 오차(deg)·검출 실패율**을 자동 스코어링
- **설계안 배치 스윕(Batch Sweep)**: IR 카메라 배치(틸트/위치) 및 IR LED 위치 후보군을 자동 순회하며 최적 배치 탐색

### Phase 3: `.seq` 직접 GPU 광선추적 및 고스트/미광 통합 (향후 확장 2)

- **직접 `.seq` 파싱 기반 GPU 물리 광선추적(Direct Lens Ray Tracing)**: `.seq` 표면(비구면/자유곡면/6-DOF 변환)을 CUDA/OptiX/Mitsuba 3 커스텀 카메라로 직접 로드해 `센서 → IR 렌즈 → Pancake → 3D 안구`를 근사 없이 추적 (근거리 3D 가림·깊이·글린트 오차 완전 해소, 오프라인 고정밀 합성데이터셋 생성)
- **고스트·미광·편광 에스컬레이션 연동**: IR LED 직사광 및 Pancake 잔류 반사에 대한 GHO → POL → LightTools/Speos 연계(§7)
- **가시광 디스플레이 경로 확장**: 편광 폴딩(3-pass) 시뮬레이션으로 확장해 Visible–IR 동시 트레이드오프 분석 지원

---

## 7. 리스크 및 에스컬레이션

### 7.1 광학 물리 에스컬레이션 (IR 고스트·편광·미광)

| 단계 | 발동 조건 | 조치 | 도구 |
|---|---|---|---|
| **R0 (기본)** | — | 비대칭 순차 스칼라 IR 투과 모델 유지 | Code V 순차 |
| **R1** | 강한 IR LED로 인한 잔류 IR 고스트(가짜 Glint 등) 의심 | **GHO 고스트 해석** + `GhoVie`/`GhoFoo` 매크로로 2면 고스트 열거·정량화 | Code V 순차 (Systems Analysis Ch.4) |
| **R2** | R1에서 편광 의존 고스트 확인 | **Code V POL 광선추적**으로 QWP/RP/Half-mirror 편광 모델링 (`POL_QuarterWaveplate`, `POL_Cube_Beamsplitter`, `PupAvg_Stokes_FWZ`) | Code V 순차 + POL |
| **R3** | 기구물·경통·코팅 산란/미광까지 필요 | 비순차 도구 연계 (`CVLT_StrayLight_Cellphone` 핸드오프 절차 준용) | LightTools / Speos |

### 7.2 엔지니어링 리스크 및 완화 방안

| 리스크 | 영향 | 완화 방안 |
|---|---|---|
| **사선 비대칭계에서 Ray Aiming 미수렴** | 일부 외곽 필드에서 PSF/왜곡 추출 실패 | Wide-angle/Real Ray Aiming 설정 표준화, 실패 필드 자동 탐지 및 주변 보간/경고 로그 |
| **2D 평면 기반 왜곡 LUT와 3D 안구 시차 불일치** | 시선/안구 위치 변화 시 Glint 위치 오차 증가 | FR-2.5 입사동공·Chief Ray 정합 + 기준 물체면 틸트 적용(Phase 1), 다중 깊이 슬라이스(Phase 2) 및 직접 광선추적(Phase 3)으로 단계 해소 |
| **비대칭 PSF의 SVD 압축 손실** | 외곽 코마/비점수차 블러 왜곡 | 기저 수 $K$ 자동 확장(에너지 ≥99.5%) + 필드별 잔차 히트맵 리포트 |
| **Code V COM API 라이선스 점유** | 설계 변경 시 특성화 대기 | Tier 1(초고속 왜곡) 우선 실행 + 파일 해시 기반 `.npz` 캐싱 + 풀 특성화 백그라운드/야간 배치 지원 |

---

## 8. 변경 이력

| 버전 | 일자 | 주요 변경 내용 |
|---|---|---|
| 1.0 | 2026-06 | 최초 작성. 2단계 파이프라인, IR 경로 단순화, 9–10주 일정 |
| 2.0 | 2026-07-12 | Code V 26 매뉴얼 반영: IMS 기준선 지정, FMA Zernike/PSF centroid 왜곡, TRA+`.mul` 투과율, COM API 자동화, 샘플링 규격 신설, GHO→POL→비순차 3단계 에스컬레이션, BSP 옵션 |
| **3.0** | **2026-12-22** | **사선 비대칭 광학계·실시간 속도·3D 안구/Glint 요구사항 반영**: ① Visible 우선 Pancake 영역의 IR 사선 투과 열화 문제 명시 (§1.1) ② Code V `.seq`/`.len` 직접 입력 및 Tier 1 초고속 왜곡 미리보기 / Tier 2 풀 실시간 모드 분리 (§2.1, FR-1) ③ 3D 안구(시선·Eyebox·동공·눈꺼풀) + 3D IR LED 어레이 기반 실시간 Glint 변화 모델링 신설 (FR-2) ④ 실시간 3D GPU 렌더러와 오프라인 Mitsuba 3 검증기 역할 분리 (§2.1) ⑤ 비대칭 2D PSF(11×11+)의 SVD/PCA 기저 분해 실시간 컨볼루션 및 Glint 좌표 오차 규격(≤0.5px) 신설 (FR-1.4, FR-3.2, §4) ⑥ 실시간 MVP(Phase 1) → 다중 깊이/ET 평가(Phase 2) → `.seq` 직접 GPU 광선추적/고스트(Phase 3) 3단계 발전 로드맵 재구성 (§6) |

---

## 9. 참고 자료 (Code V 26 매뉴얼)

- Diffraction Analysis RM Ch.6 — 2D Image Simulation (`IMS`)
- Diagnostic Analysis RM Ch.9 — Field Map (`FMA`)
- Systems Analysis RM Ch.2 — Transmission Analysis (`TRA`), Ch.4 — Ghost Analysis (`GHO`)
- API Reference Guide — COM API
- Examples Library: `PSF_ComputationParameters`, `POL_QuarterWaveplate`, `POL_Cube_Beamsplitter`, `CVLT_StrayLight_Cellphone`, `LDM_BeamSplitter`, `HLM_FoldedSystems`, `APP_Freeform_AberrationTheory`
- Macros: `GhoVie.seq`, `GhoFoo.seq`, `PupAvg_Stokes_FWZ.seq`, `psfdef.seq`, `Relillum.seq`
