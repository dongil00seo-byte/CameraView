# PRD v2.0: Camera View Modeling Simulation
## IR Eye-Tracking 카메라의 Pancake 렌즈 투과 뷰 고속 시뮬레이터

> 버전: 2.0
> 작성일: 2026-07-12
> 기준 자료: Code V 26 매뉴얼 전체 세트(`10.Code V_26_manual`), PRD v1.0 및 프로젝트 논의
> v1.0 대비 변경: Code V 26 매뉴얼 분석 결과 7개 항목 반영 (§변경 이력 참조)

---

## 1. 개요

### 1.1 목적

렌즈계를 통해 카메라가 "보는" 장면을 픽셀 단위 광선추적 없이 실시간으로 시뮬레이션하는 도구를 만든다. 1차 적용 대상은 **Pancake 렌즈 어셈블리를 투과해 눈을 바라보는 IR Eye-Tracking(ET) 카메라**(Vision Pro류 XR HMD 아키텍처)의 뷰 모델링이다.

### 1.2 핵심 설계 원칙

1. **2단계 파이프라인**: 오프라인 특성화(Code V) → 실시간 GPU 후처리. 전 픽셀 광선추적을 배제한다.
2. **희소 샘플링 + 보간**: 조밀한 픽셀 그리드는 불필요. 희소 필드 그리드에서 Zernike 계수를 추출하고 전해상도로 보간한다.
3. **물리 경로 우선 검증**: 아키텍처 선택 전에 광 경로의 물리를 확정한다(§2).

### 1.3 물리적 전제 — IR 경로 단순화 (v1.0에서 확정)

Pancake의 편광 폴딩 스택(Half-mirror → QWP → Reflective Polarizer)은 **가시광 디스플레이 경로에만 작용**한다. ET 카메라의 IR(850/940nm)은 편광 폴딩 없이 스택을 직진 투과하므로, IR 경로는 **순차(sequential) 굴절 투과 문제**다.

이 단순화의 귀결:

- Mueller/Jones 행렬 데이터 불필요 (에스컬레이션 시에만, §7)
- 비순차 편광 도구(Speos, LightTools) 기본 배제
- 입력은 스칼라 IR 투과율과 굴절률로 축소
- Mitsuba 3 편광 모드 제거
- 예상 기간 ~14주 → **9–10주**

---

## 2. 시스템 아키텍처

```
[오프라인: Code V 26]                          [실시간: GPU]
┌────────────────────────────┐               ┌─────────────────────────┐
│ 렌즈 모델 (.seq/.len)       │               │ 입력 장면 (눈/얼굴 영상) │
│  ├─ FMA: Zernike 계수 맵    │   중간 데이터  │  ├─ 왜곡 리매핑          │
│  ├─ PSF: 희소 필드 PSF 배열 │ ─────────────▶│  ├─ 공간가변 컨볼루션     │
│  ├─ FMA: 왜곡 맵            │  (.npz/.json) │  ├─ RI/투과율 보정       │
│  └─ TRA: RI·IR 투과율 맵    │               │  └─ 검출기 픽셀 블러      │
│ 자동화: COM API (Python)    │               │ 출력: ET 카메라 뷰       │
└────────────────────────────┘               └─────────────────────────┘
            │ 검증(ground truth)                        ▲
            └── Code V IMS (2D Image Simulation) ───────┘
```

### 2.1 구현 경로

| 경로 | 구성 | 용도 |
|---|---|---|
| A. 상용 SW | Code V 단독 — **IMS 옵션으로 직접 구현** | 검증 기준선, 저빈도 정밀 시뮬레이션 |
| B. Python 하이브리드 | Code V 특성화 + Mitsuba 3(비편광) + GPU 후처리 | 실시간·대화형 시뮬레이션 (주 산출물) |

> v2.0 변경: 경로 A는 커스텀 매크로가 아니라 Code V 내장 **IMS(2D Image Simulation)** 로 구현한다. IMS는 본 PRD의 파이프라인과 동일한 구조(희소 PSF 그리드 + 컨볼루션 + chief ray 왜곡 + relative illumination + 검출기 블러)를 이미 제공한다. — Diffraction Analysis RM, Ch.6

---

## 3. 기능 요구사항

### FR-1. 오프라인 특성화 (Code V 26)

| ID | 요구사항 | Code V 기능 | 우선순위 |
|---|---|---|---|
| FR-1.1 | 2D 필드 그리드에서 Zernike 파면 계수 맵 추출 | **FMA** (Field Map, Diagnostic Analysis Ch.9) — Zernike 계수를 필드 그리드로 직접 출력 | MUST |
| FR-1.2 | 희소 필드 그리드 PSF 배열 추출 | PSF 옵션 (Diffraction Analysis) | MUST |
| FR-1.3 | 왜곡 맵 추출 — **PSF centroid 기반(calibrated)** 을 기본 정의로 사용 | FMA의 PSF centroid-based distortion. chief ray 왜곡 대비 이미지 시뮬레이션 정합성 우수 | MUST |
| FR-1.4 | Relative Illumination(비네팅) 맵 + 면별 IR 투과율 | **TRA** (Systems Analysis Ch.2). 면별 `.mul` 다층막 코팅 부착 시 스칼라 IR 투과율 자동 산출 | MUST |
| FR-1.5 | 전 추출 과정의 배치 자동화 | **COM API** (API Reference Guide) — Python(win32com)에서 Code V 구동, 필드 루프·수치 배열 덤프 | MUST |
| FR-1.6 | IR 파장 정의: 850nm, 940nm (설계별 선택) | LDM WL 설정 | MUST |
| FR-1.7 | 중간 데이터 포맷: 필드 좌표, Zernike 계수(항 수 명기), PSF 배열, 왜곡·RI 맵을 단일 아카이브(.npz + 메타 .json)로 직렬화 | — | MUST |

### FR-2. 실시간 GPU 후처리

| ID | 요구사항 | 우선순위 |
|---|---|---|
| FR-2.1 | Zernike 계수 맵 → 전해상도 보간 → 공간가변 PSF 컨볼루션 | MUST |
| FR-2.2 | 왜곡 리매핑 (FR-1.3 맵 기반, 역방향 매핑) | MUST |
| FR-2.3 | RI·투과율 보정 (FR-1.4 맵 기반) | MUST |
| FR-2.4 | ET 카메라 검출기 픽셀 블러 (rect 컨볼루션) | SHOULD |
| FR-2.5 | 목표 성능: 1080p 입력 기준 ≥30fps (GPU 1장) | SHOULD |
| FR-2.6 | Mitsuba 3는 비편광 모드로만 사용 (장면 → 렌즈 입사 영상 생성) | MUST |

### FR-3. 검증

| ID | 요구사항 | 우선순위 |
|---|---|---|
| FR-3.1 | **IMS를 ground truth로 사용**: 동일 렌즈·동일 입력 bmp에 대해 IMS 출력과 GPU 파이프라인 출력을 정량 비교 (PSNR/SSIM, 왜곡 잔차) | MUST |
| FR-3.2 | IMS의 PSF diagnostic grid로 필드 샘플링 밀도의 충분성 판정 (인접 필드 PSF 변화량 기준) | MUST |
| FR-3.3 | 검출기 블러 비교 시 IMS detector convolution 설정 일치 | SHOULD |

---

## 4. 비기능 요구사항 — 샘플링·정확도 규격

> v2.0 신설. 기준: `doc/ExamplesLibrary/PSF_ComputationParameters`, IMS 기본값

| 항목 | 규격 | 비고 |
|---|---|---|
| PSF transform grid | 기본 128×128, 정밀 모드 512×512 | IMS 기본값 128 |
| 동공 광선 수 (rays across diameter) | 기본 64, 정밀 128 | IMS 기본값 64 |
| PSF 필드 샘플 | 기본 9×9 (회전대칭계는 방사 1D도 허용), 비대칭계는 2D 필수 | IMS 기본 5×5는 하한 |
| Nyquist 조건 | PSF 샘플 간격 ≤ λ·F#/2, ET 검출기 픽셀 피치와 교차 검증 | 850/940nm 기준 |
| Zernike 항 수 | 기본 Fringe 37항, 필요 시 확장 | FMA 출력 설정 |
| 수치 정확도 목표 | IMS 대비 PSNR ≥ 40dB (동일 입력, 검증 세트) | FR-3.1 |
| 고정밀 티어(선택) | BSP(Beam Synthesis Propagation)로 회절 정밀 PSF | Pancake 내 미세 구조 이슈 시 |

---

## 5. 렌즈 모델링 지침 (Pancake / ET 경로)

- IR 경로는 순차 굴절 모델로 구성. Half-mirror·QWP·RP 면은 IR 스칼라 투과율만 부여.
- 면별 코팅: `coating/*.mul` 예제 형식의 사용자 정의 다층막 데이터 부착 → TRA가 투과율에 자동 반영.
- 폴딩(가시광) 경로 모델링이 필요해질 경우: `LDM_BeamSplitter`, `HLM_FoldedSystems` 예제 참조.
- ET 카메라 렌즈 자체(초광각인 경우): 극좌표 필드 그리드, tangential/sagittal 로컬 PSF 좌표, chief ray 매핑 테이블 (v1.0 지침 유지).

---

## 6. 마일스톤 (9–10주)

| 주차 | 내용 | 산출물 |
|---|---|---|
| 1–2 | 렌즈 모델 정비, COM API 추출 파이프라인 골격 | seq/len + Python 추출 스크립트 |
| 3–4 | FMA/PSF/TRA 추출 완성, 중간 데이터 포맷 확정 | .npz 특성화 아카이브 |
| 5–6 | GPU 후처리 구현 (왜곡→컨볼루션→RI) | 실시간 파이프라인 v0 |
| 7 | IMS ground truth 검증 세트 구축, 정량 비교 | 검증 리포트 |
| 8 | Mitsuba 3 장면 연동, ET 뷰 데모 | 데모 |
| 9–10 | GHO 고스트 1차 검토(§7), 성능 튜닝, 문서화 | v1.0 릴리스 |

---

## 7. 리스크 및 에스컬레이션

> v2.0 변경: 에스컬레이션을 3단계로 세분화. 비순차 도구 도입 조건을 축소.

| 단계 | 조건 | 조치 | 도구 |
|---|---|---|---|
| R0 (기본) | — | 스칼라 투과 모델 유지 | Code V 순차 |
| R1 | 잔류 IR 고스트 의심 | **GHO 고스트 해석** + GhoVie/GhoFoo 매크로로 2면 고스트 열거·정량화 | Code V 순차 (Systems Analysis Ch.4) |
| R2 | R1에서 편광 의존 고스트 확인 | **Code V POL 광선추적**으로 QWP/RP/Half-mirror 편광 모델링 (`POL_QuarterWaveplate`, `POL_Cube_Beamsplitter` 예제, `PupAvg_Stokes_FWZ` 매크로) | Code V 순차 + POL |
| R3 | 산란·미광까지 필요 | 비순차 도구 연계. `CVLT_StrayLight_Cellphone` 예제의 Code V→LightTools 핸드오프 절차 준용 | LightTools/Speos |

기타 리스크: COM API 라이선스 좌석 점유(추출 배치는 야간 실행), Zernike 보간 오차(비대칭계에서 모멘트 분해 병용, §8).

---

## 8. 확장 로드맵

- **회전 비대칭계**(틸트/디센터, freeform): 전체 2D 필드 샘플링, 모멘트 분해 PSF 보간, NAT 기반 데이터 압축, 3-DOF 초점면 모델. `APP_Freeform_AberrationTheory` 예제 참조.
- **어안/초광각**: equirectangular/cubemap 입력, 극좌표 그리드 (v1.0 지침 유지).
- **가시광 디스플레이 경로**: 편광 폴딩 포함 — R2/R3 인프라 재사용.

---

## 9. 변경 이력

| 버전 | 일자 | 변경 |
|---|---|---|
| 1.0 | 2026-06 | 최초 작성. 2단계 파이프라인, IR 경로 단순화, 9–10주 일정 |
| 2.0 | 2026-07-12 | Code V 26 매뉴얼 반영: ① IMS를 경로 A 구현체 및 ground truth로 지정 (FR-3) ② FMA로 Zernike/왜곡 맵 추출 표준화, PSF centroid 왜곡 정의 채택 (FR-1.1/1.3) ③ TRA + .mul 코팅으로 RI·IR 투과율 추출 (FR-1.4) ④ COM API 배치 자동화 명시 (FR-1.5) ⑤ 샘플링·정확도 규격 신설 (§4) ⑥ 고스트 에스컬레이션을 GHO→POL→비순차 3단계로 재정의 (§7) ⑦ BSP 고정밀 티어 옵션 추가 (§4) |

## 10. 참고 자료 (Code V 26 매뉴얼)

- Diffraction Analysis RM Ch.6 — 2D Image Simulation (IMS)
- Diagnostic Analysis RM Ch.9 — Field Map (FMA)
- Systems Analysis RM Ch.2 — Transmission Analysis (TRA), Ch.4 — Ghost Analysis (GHO)
- API Reference Guide — COM API
- Examples Library: `PSF_ComputationParameters`, `POL_QuarterWaveplate`, `POL_Cube_Beamsplitter`, `CVLT_StrayLight_Cellphone`, `LDM_BeamSplitter`, `HLM_FoldedSystems`, `APP_Freeform_AberrationTheory`
- Macros: `GhoVie.seq`, `GhoFoo.seq`, `PupAvg_Stokes_FWZ.seq`, `psfdef.seq`, `Relillum.seq`
