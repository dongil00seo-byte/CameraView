# CameraView — Oblique Pancake IR Eye-Tracking Real-Time Simulator

**Phase 1 Prototype** implementing [PRD_Camera_View_Modeling_Simulation_v3.0.md](PRD_Camera_View_Modeling_Simulation_v3.0.md).

Simulates how a **Visible-priority Pancake lens** degrades and distorts an **oblique, asymmetric IR Eye-Tracking (ET) camera view** of a **3D human eye illuminated by a 3D IR LED array (Purkinje P1 corneal Glints)** directly from Code V `.seq`/`.len` optical prescriptions.

---

## Architecture (PRD v3.0 Phase 1)

1. **Stage 1 — Direct Code V `.seq`/`.len` Offline Characterization (`src/cameraview/seq_parser.py`, `raytrace_engine.py`, `codev_extractor.py`)**
   - Parses real Code V `.seq` prescriptions (6-DOF `XDE/YDE/ZDE/ADE/BDE/CDE`, `DEC`/`DAR`, even aspheres `ASP/K/A..D`, NIR glass dispersion, `.mul` IR scalar coatings).
   - **Two interchangeable backends**:
     - `StandaloneRaytraceBackend`: Vectorized 3D skew ray tracer with Stop Ray Aiming (runs cross-platform with zero license).
     - `CodeVComBackend`: Windows Code V 26 COM API (`CODEV.Application`) + native `FMA`/`PSF`/`TRA`/`IMS`/`GHO` macro generator for `.seq`/`.len`.
   - **Two execution tiers + SHA-256 `.npz`/`.json` cache**:
     - **Tier 1 (Fast Distortion)**: 2D asymmetric distortion LUT + RI/vignetting in `< 1s`.
     - **Tier 2 (Full Optical)**: 2D asymmetric PSF grid (`11×11`) + **SVD/PCA basis compression (≥99.5% energy)** + 37-term Fringe Zernike OPD.
2. **Stage 2A — Real-Time 3D Eye & IR LED Glint Renderer (`src/cameraview/eye_model.py`)**
   - Parametric 3D eyeball, cornea, textured iris, variable pupil, eyelids, gaze Yaw/Pitch, Eyebox X/Y/Z.
   - Configurable 3D IR LED array + exact analytical 3D Purkinje P1 corneal reflection solver aligned to the characterized optical **Entrance Pupil pose**.
3. **Stage 2B — Real-Time Optical Post-Processing & Analyzer (`src/cameraview/optical_pipeline.py`, `svd_psf.py`)**
   - 2D asymmetric backward distortion warping (PSF centroid LUT)
   - SVD/PCA spatially-varying asymmetric PSF FFT convolution (PyTorch CUDA accelerated when available, SciPy FFT on CPU)
   - Oblique RI / Pancake `.mul` IR transmission, detector aperture blur, optional IR CMOS shot/read noise
   - Real-time Glint displacement (`px`), lost-Glint detection, and pupil contour tracking
4. **3D XYZ Mechanical & Optical CAD View + STEP Import (`src/cameraview/cad_layout.py`, `step_loader.py`)**
   - Extracts exact global Eye-frame `(X, Y, Z)` mm coordinates for every `.seq` surface (Samsung/3M polarization-folded 3-lens Pancake `L1–L3` + `POL+HC`, `3M RP/APF`, `QWP2`, `HM 50/50`, `POL+QWP1`, OLEDoS microdisplay, lower-edge oblique IR camera `L1–L3`, Aperture Stop, IR CMOS Sensor, 3D Eyeball, IR LED ring, real 3-pass folded visible display rays, and IR skew/Glint bounce rays).
   - **ISO 10303-21 CAD STEP (`.step` / `.stp`) Import**: Overlay external mechanical housings/brackets onto the 3D optical assembly (zero-dependency built-in ISO 10303-21 parser + optional OpenCASCADE `OCP` backend, 6-DOF alignment, and automated optical ray-vs-STEP clearance check) via CLI `--step` or browser drag-and-drop in the interactive HTML viewer.
   - Generates 4-view engineering CAD drawings (3D Isometric with arbitrary viewpoint control, Y-Z Side, X-Z Top, X-Y Front) and feeds the interactive 3D orbitable HTML CAD viewer.
5. **FR-4 Verification Suite (`src/cameraview/verifier.py`)**
   - Verifies SVD energy (≥99.5%), 2D pattern PSNR (≥40 dB) & SSIM, and real-ray vs pipeline Glint centroid error (≤0.5 px RMS).

---

## Quick Start

```bash
pip install -e ".[dev]"

# 1. Run unit, CAD/STEP, and FR-4 verification tests
pytest

# 2. Export 4-view 3D XYZ mechanical & optical CAD drawing (with optional .step/.stp housing overlay)
cameraview cad samples/moohan_pancake_ir_et.seq \
  --step samples/moohan_housing_holder.step \
  --step-offset 0 0 0 --step-rot 0 0 0 \
  --elev 24 --azim -45 --out outputs/moohan_cad_step.png

# 3. Run FR-4 quantitative verification on the Moohan Pancake .seq sample
cameraview verify samples/moohan_pancake_ir_et.seq

# 4. Generate a 4-panel diagnostic image (3D Eye + Glints OR oversized 10x10 1-100 numbered Chessboard)
cameraview simulate samples/moohan_pancake_ir_et.seq --scene eye --gaze-yaw 8 --gaze-pitch -5 --out outputs/moohan_sim.png
cameraview simulate samples/moohan_pancake_ir_et.seq --scene chess --chess-squares 10 --chess-size-mm 42 --out outputs/moohan_chess.png

# 5. Export Windows Code V 26 FMA/PSF/TRA and IMS Ground Truth macros
cameraview export-macro samples/moohan_pancake_ir_et.seq --out-dir outputs/codev_macros

# 6. Export the self-contained 60fps interactive 3D CAD + STEP + Phase 1 HTML simulator
python3 scripts/export_interactive_viewer.py --out outputs/cameraview_interactive.html

# 7. Open the standalone offline Parasolid (.x_t/.x_b) -> STEP converter & guide in any browser
#    tools/parasolid_to_step.html (zero server upload, 100% local)
```

---

## Sample Prescriptions & Mechanical CAD

- `samples/moohan_pancake_ir_et.seq`: Polarization-folded 3-lens Pancake (`L1 COP`, `L2 POLYCARB`, `L3 PMMA`; `Hard Protective Layer + Cleanup POL`, `3M RP / APF`, `QWP2`, curved `50/50 Half-Mirror`, `POL+QWP1` + `OLEDoS` at `Z=31.5 mm`) + lower-edge oblique 3-element IR ET camera (`XDE +4.2 mm`, `YDE -13.5 mm`, `Z=35.0 mm`, `ADE 21.45°`, `BDE 6.50°`, 850 nm, `.mul` IR coatings), grounded in Samsung Electronics (`US 2026/0267157 A1` / `WO 2025/095631 A1`, `US 2026/0390589 A1`) and 3M (`US 11,927,783 B2`, `US 10,747,003 B2`) patent architectures.
- `samples/ir_et_baseline_no_pancake.seq`: Oblique IR ET camera baseline without the Pancake lens for instant Design A vs Design B distortion & Glint degradation benchmarking.
- `samples/moohan_housing_holder.step`: Standards-compliant ISO 10303-21 AP214 mechanical housing STEP file (Pancake barrel + OLEDoS rear holding frame with lower IR optical cutout notch + tilted oblique IR camera barrel & mounting bracket).
- `tools/parasolid_to_step.html`: Self-contained offline HTML tool & workflow guide for inspecting Parasolid (`.x_t`/`.x_b`) headers/schemas, converting analytic `.x_t` geometry to ISO 10303-21 AP214 `.step`, and generating local `parasolid-kit[occt]` / CAD export instructions.
- `docs/WORK_HISTORY_AND_PROMPTS.md`: Complete chronological work history, user prompt log, commit timeline, patent references, and verification summary.
