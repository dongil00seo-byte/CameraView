"""Export a self-contained 60fps interactive Phase 1 HTML simulator preloaded with real .seq optical data.

Usage:
    PYTHONPATH=src python3 scripts/export_interactive_viewer.py \
        --pancake samples/moohan_pancake_ir_et.seq \
        --baseline samples/ir_et_baseline_no_pancake.seq \
        --out outputs/cameraview_interactive.html
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom

from cameraview.codev_extractor import characterize_lens
from cameraview.eye_model import EyeParams, default_ir_led_ring
from cameraview.schema import CharacterizationArchive, ExtractionTier, SensorConfig
from cameraview.seq_parser import parse_seq_file
from cameraview.verifier import run_full_verification


def _pack_archive_for_web(
    archive: CharacterizationArchive,
    seq_path: Path,
    lut_w: int = 40,
    lut_h: int = 30,
) -> dict:
    """Pack real ray-traced .seq characterization data compactly for 60fps JS execution."""
    sensor = archive.metadata.sensor
    w, h = sensor.width_px, sensor.height_px
    pitch_mm = sensor.pixel_pitch_um * 1e-3

    # Downsample dense backward warp LUT & RI map to (lut_h, lut_w) normalized to [0, 1]
    zy, zx = lut_h / h, lut_w / w
    bu = zoom(archive.backward_map_u, (zy, zx), order=1) / float(w)
    bv = zoom(archive.backward_map_v, (zy, zx), order=1) / float(h)
    ri = zoom(archive.dense_ri_map, (zy, zx), order=1)

    # Sparse 2D field distortion vectors (ideal -> centroid) in normalized [0,1] coords
    ny, nx = archive.obj_x_mm.shape
    vm = archive.valid_mask
    iu = (archive.ideal_x_mm / pitch_mm + (w - 1) * 0.5) / float(w)
    iv = (-archive.ideal_y_mm / pitch_mm + (h - 1) * 0.5) / float(h)
    du = (archive.centroid_x_mm / pitch_mm + (w - 1) * 0.5) / float(w)
    dv = (-archive.centroid_y_mm / pitch_mm + (h - 1) * 0.5) / float(h)

    field_points = []
    for fy in range(ny):
        for fx in range(nx):
            if vm[fy, fx] and np.isfinite(du[fy, fx]) and np.isfinite(dv[fy, fx]):
                rms_val = float(archive.rms_spot_um[fy, fx]) if archive.rms_spot_um is not None else 6.0
                field_points.append(
                    [
                        round(float(iu[fy, fx]), 5),
                        round(float(iv[fy, fx]), 5),
                        round(float(du[fy, fx]), 5),
                        round(float(dv[fy, fx]), 5),
                        round(float(archive.ri_transmission[fy, fx]), 4),
                        round(rms_val, 2),
                    ]
                )

    # 5x5 PSF mosaic (normalized sqrt intensity for visualization)
    psf_5x5 = []
    if archive.psf_grid is not None:
        pny, pnx, kh, kw = archive.psf_grid.shape
        iy_s = np.linspace(0, pny - 1, 5, dtype=int)
        ix_s = np.linspace(0, pnx - 1, 5, dtype=int)
        for fy in iy_s:
            row = []
            for fx in ix_s:
                p = archive.psf_grid[fy, fx]
                # downsample kernel to 15x15 for tiny JSON footprint
                p15 = zoom(p, (15 / kh, 15 / kw), order=1)
                p15 = np.maximum(p15, 0.0)
                mx = float(np.max(p15))
                if mx > 1e-12:
                    p15 = np.sqrt(p15 / mx)
                row.append([round(float(v), 3) for v in p15.ravel()])
            psf_5x5.append(row)

    # Run FR-4 verification metrics
    system = parse_seq_file(seq_path)
    ver = run_full_verification(
        system, archive, EyeParams(gaze_yaw_deg=6.0, gaze_pitch_deg=-4.0), default_ir_led_ring(8)
    )

    ep = archive.metadata.entrance_pupil
    return {
        "title": archive.metadata.lens_title,
        "filename": seq_path.name,
        "wavelength_nm": archive.metadata.wavelength_nm,
        "extraction_sec": archive.metadata.extraction_time_sec,
        "sensor": {"w": w, "h": h, "pitch_um": sensor.pixel_pitch_um},
        "ep": {
            "pos": [round(v, 4) for v in ep.position_mm],
            "fwd": [round(v, 5) for v in ep.forward_dir],
            "right": [round(v, 5) for v in ep.right_dir],
            "up": [round(v, 5) for v in ep.up_dir],
            "mag_x": round(ep.magnification_x, 5),
            "mag_y": round(ep.magnification_y, 5),
            "oblique_deg": round(ep.oblique_angle_deg, 2),
        },
        "lut_w": lut_w,
        "lut_h": lut_h,
        "bu": [round(float(v), 5) for v in bu.ravel()],
        "bv": [round(float(v), 5) for v in bv.ravel()],
        "ri": [round(float(v), 4) for v in ri.ravel()],
        "fields": field_points,
        "psf_5x5": psf_5x5,
        "svd": {
            "k": archive.metadata.svd_num_components,
            "energy_pct": round(archive.metadata.svd_energy_ratio * 100.0, 2),
        },
        "verify": {
            "pattern_psnr_db": ver.pattern_psnr_db,
            "pattern_ssim": ver.pattern_ssim,
            "glint_rms_px": ver.glint_rms_error_px,
            "mean_ri": round(float(np.mean(archive.dense_ri_map[archive.dense_ri_map > 0.05])), 3),
            "med_rms_um": round(
                float(np.median(archive.rms_spot_um[vm])) if archive.rms_spot_um is not None else 0.0, 1
            ),
        },
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>CameraView Phase 1 — Oblique Pancake IR ET Real-Time Simulator</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased p-4 m-0">
  <div class="max-w-7xl mx-auto space-y-4">
    <!-- Header -->
    <div class="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[var(--border)]">
      <div>
        <h1 class="text-lg font-semibold tracking-tight">CameraView Phase 1 — Oblique Pancake + IR ET Real-Time Simulator</h1>
        <p class="text-xs text-[var(--muted-foreground)] mt-0.5">
          Code V <code>.seq</code> 직접 특성화 데이터 기반 · 3D 안구/IR LED Corneal P1 Glint + 비대칭 왜곡/SVD PSF 실시간 시뮬레이션
        </p>
      </div>
      <div class="flex flex-wrap items-center gap-2 text-xs">
        <button id="btnPancake" class="px-3 py-1.5 rounded-md font-medium border border-[var(--border)] bg-[var(--primary)] text-[var(--primary-foreground)]">
          Design A: Pancake + Oblique IR (.seq)
        </button>
        <button id="btnBaseline" class="px-3 py-1.5 rounded-md font-medium border border-[var(--border)] bg-[var(--card)] text-[var(--foreground)]">
          Design B: No-Pancake Baseline (.seq)
        </button>
        <button id="btnTier" class="px-3 py-1.5 rounded-md font-medium border border-[var(--border)] bg-[var(--secondary)] text-[var(--secondary-foreground)]">
          Mode: Tier 2 (Full PSF + RI)
        </button>
      </div>
    </div>

    <!-- Live Metrics Strip -->
    <div class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 text-xs">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-2.5">
        <div class="text-[var(--muted-foreground)]">Render Speed</div>
        <div id="mFps" class="text-base font-mono font-semibold mt-0.5 tabular-nums">-- fps</div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-2.5">
        <div class="text-[var(--muted-foreground)]">Mean / Max Glint Shift</div>
        <div id="mGlintShift" class="text-base font-mono font-semibold mt-0.5 tabular-nums">-- px</div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-2.5">
        <div class="text-[var(--muted-foreground)]">Pupil Shift</div>
        <div id="mPupilShift" class="text-base font-mono font-semibold mt-0.5 tabular-nums">-- px</div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-2.5">
        <div class="text-[var(--muted-foreground)]">Visible Glints</div>
        <div id="mGlintVis" class="text-base font-mono font-semibold mt-0.5 tabular-nums">-- / 8</div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-2.5">
        <div class="text-[var(--muted-foreground)]">Mean IR Trans · Spot</div>
        <div id="mRiSpot" class="text-base font-mono font-semibold mt-0.5 tabular-nums">--</div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-2.5">
        <div class="text-[var(--muted-foreground)]">FR-4 Verify (PSNR / Glint)</div>
        <div id="mVerify" class="text-base font-mono font-semibold mt-0.5 tabular-nums">--</div>
      </div>
    </div>

    <!-- Main Viewport + Controls -->
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-4">
      <!-- Side-by-side Canvases -->
      <div class="lg:col-span-8 space-y-4">
        <div class="grid grid-cols-1 md:grid-cols-2 gap-3">
          <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
            <div class="flex items-center justify-between text-xs">
              <span class="font-medium">1. Ideal Oblique 3D Eye + P1 Glints (Pre-Optics)</span>
              <span id="epLabel" class="font-mono text-[var(--muted-foreground)]">17.7° oblique</span>
            </div>
            <canvas id="cvIdeal" width="320" height="240" class="w-full rounded border border-[var(--border)] bg-black"></canvas>
          </div>
          <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
            <div class="flex items-center justify-between text-xs">
              <span id="simTitle" class="font-medium">2. Simulated IR ET View (Through Pancake)</span>
              <label class="flex items-center gap-1.5 text-[var(--muted-foreground)] cursor-pointer">
                <input id="chkOverlay" type="checkbox" checked class="accent-[var(--primary)]" />
                Glint Vectors
              </label>
            </div>
            <canvas id="cvSim" width="320" height="240" class="w-full rounded border border-[var(--border)] bg-black"></canvas>
          </div>
        </div>

        <!-- Optical Diagnostics Row -->
        <div class="grid grid-cols-1 md:grid-cols-2 gap-3">
          <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
            <div class="flex items-center justify-between text-xs">
              <span class="font-medium">3. 2D Asymmetric Distortion Map (PSF Centroid)</span>
              <span id="distMeta" class="font-mono text-[var(--muted-foreground)]">11x11 field</span>
            </div>
            <canvas id="cvDist" width="320" height="220" class="w-full rounded border border-[var(--border)]"></canvas>
          </div>
          <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
            <div class="flex items-center justify-between text-xs">
              <span class="font-medium">4. 5x5 Asymmetric PSF Mosaic (SVD Basis)</span>
              <span id="svdMeta" class="font-mono text-[var(--muted-foreground)]">SVD K=--</span>
            </div>
            <canvas id="cvPsf" width="225" height="225" class="w-56 h-56 mx-auto block rounded border border-[var(--border)] bg-black"></canvas>
          </div>
        </div>
      </div>

      <!-- Interactive 3D Eye & IR LED Controls -->
      <div class="lg:col-span-4 bg-[var(--card)] border border-[var(--border)] rounded-lg p-4 space-y-4 text-xs">
        <div class="flex items-center justify-between border-b border-[var(--border)] pb-2">
          <span class="font-semibold text-sm">3D Eye & IR LED Controls</span>
          <button id="btnReset" class="px-2 py-1 rounded border border-[var(--border)] hover:bg-[var(--secondary)]">Reset</button>
        </div>

        <div class="space-y-2.5">
          <div class="font-medium text-[var(--muted-foreground)] uppercase tracking-wider">3D Eyeball Gaze & Eyebox</div>
          <label class="block">
            <div class="flex justify-between"><span>Gaze Yaw</span><span id="vYaw" class="font-mono">6°</span></div>
            <input id="sYaw" type="range" min="-28" max="28" step="1" value="6" class="w-full accent-[var(--primary)]" />
          </label>
          <label class="block">
            <div class="flex justify-between"><span>Gaze Pitch</span><span id="vPitch" class="font-mono">-4°</span></div>
            <input id="sPitch" type="range" min="-22" max="22" step="1" value="-4" class="w-full accent-[var(--primary)]" />
          </label>
          <label class="block">
            <div class="flex justify-between"><span>Eyebox X (mm)</span><span id="vEx" class="font-mono">0.0 mm</span></div>
            <input id="sEx" type="range" min="-4" max="4" step="0.2" value="0" class="w-full accent-[var(--primary)]" />
          </label>
          <label class="block">
            <div class="flex justify-between"><span>Eyebox Y (mm)</span><span id="vEy" class="font-mono">0.0 mm</span></div>
            <input id="sEy" type="range" min="-3" max="3" step="0.2" value="0" class="w-full accent-[var(--primary)]" />
          </label>
          <label class="block">
            <div class="flex justify-between"><span>Eye Relief ΔZ (mm)</span><span id="vEz" class="font-mono">0.0 mm</span></div>
            <input id="sEz" type="range" min="-3" max="3" step="0.2" value="0" class="w-full accent-[var(--primary)]" />
          </label>
          <label class="block">
            <div class="flex justify-between"><span>Pupil Diameter</span><span id="vPupil" class="font-mono">3.8 mm</span></div>
            <input id="sPupil" type="range" min="2.0" max="6.5" step="0.1" value="3.8" class="w-full accent-[var(--primary)]" />
          </label>
          <label class="block">
            <div class="flex justify-between"><span>Eyelid Openness</span><span id="vLid" class="font-mono">0.85</span></div>
            <input id="sLid" type="range" min="0.15" max="1.0" step="0.05" value="0.85" class="w-full accent-[var(--primary)]" />
          </label>
        </div>

        <div class="space-y-2.5 pt-2 border-t border-[var(--border)]">
          <div class="font-medium text-[var(--muted-foreground)] uppercase tracking-wider">3D IR LED Ring (850nm)</div>
          <label class="block">
            <div class="flex justify-between"><span>LED Ring Radius</span><span id="vLedR" class="font-mono">17.5 mm</span></div>
            <input id="sLedR" type="range" min="11" max="24" step="0.5" value="17.5" class="w-full accent-[var(--primary)]" />
          </label>
          <label class="block">
            <div class="flex justify-between"><span>LED Ring Z (mm)</span><span id="vLedZ" class="font-mono">14.5 mm</span></div>
            <input id="sLedZ" type="range" min="8" max="20" step="0.5" value="14.5" class="w-full accent-[var(--primary)]" />
          </label>
          <label class="block">
            <div class="flex justify-between"><span>LED Ring Rotation</span><span id="vLedRot" class="font-mono">22.5°</span></div>
            <input id="sLedRot" type="range" min="0" max="90" step="1.5" value="22.5" class="w-full accent-[var(--primary)]" />
          </label>
          <div>
            <div class="text-[var(--muted-foreground)] mb-1.5">Toggle Individual IR LEDs (0–7)</div>
            <div id="ledGrid" class="grid grid-cols-4 gap-1.5"></div>
          </div>
        </div>

        <div class="pt-2 border-t border-[var(--border)] text-[var(--muted-foreground)] space-y-1">
          <div class="font-medium text-[var(--foreground)]">Source Code V Prescription</div>
          <div id="srcInfo" class="font-mono break-all">--</div>
        </div>
      </div>
    </div>
  </div>

<script>
const LENS_DATA = __LENS_DATA_JSON__;

const state = {
  activeKey: "pancake",
  tier2: true,
  overlay: true,
  yaw: 6, pitch: -4, ex: 0, ey: 0, ez: 0,
  pupil: 3.8, lid: 0.85,
  ledR: 17.5, ledZ: 14.5, ledRot: 22.5,
  ledEnabled: [true, true, true, true, true, true, true, true],
};

const W = 320, H = 240;
const cvIdeal = document.getElementById("cvIdeal");
const cvSim = document.getElementById("cvSim");
const cvDist = document.getElementById("cvDist");
const cvPsf = document.getElementById("cvPsf");
const ctxIdeal = cvIdeal.getContext("2d");
const ctxSim = cvSim.getContext("2d");
const ctxDist = cvDist.getContext("2d");
const ctxPsf = cvPsf.getContext("2d");

const imgIdeal = ctxIdeal.createImageData(W, H);
const imgSim = ctxSim.createImageData(W, H);
const bufIdeal = new Float32Array(W * H);
const bufWarp = new Float32Array(W * H);
const bufBlur = new Float32Array(W * H);
const bufTemp = new Float32Array(W * H);

// Precompute camera ray directions per lens
const rayCache = {};
function getRayGrid(key) {
  if (rayCache[key]) return rayCache[key];
  const d = LENS_DATA[key];
  const ep = d.ep;
  const s_o = Math.hypot(ep.pos[0], ep.pos[1], ep.pos[2]);
  const fx = ep.mag_x * s_o, fy = ep.mag_y * s_o;
  const pitchW = (d.sensor.w * d.sensor.pitch_um * 1e-3) / W;
  const pitchH = (d.sensor.h * d.sensor.pitch_um * 1e-3) / H;
  const dirs = new Float32Array(W * H * 3);
  for (let v = 0; v < H; v++) {
    const sy = -(v - (H - 1) * 0.5) * pitchH;
    const ty = sy / fy;
    for (let u = 0; u < W; u++) {
      const sx = (u - (W - 1) * 0.5) * pitchW;
      const tx = sx / fx;
      let dx = -ep.fwd[0] + tx * ep.right[0] + ty * ep.up[0];
      let dy = -ep.fwd[1] + tx * ep.right[1] + ty * ep.up[1];
      let dz = -ep.fwd[2] + tx * ep.right[2] + ty * ep.up[2];
      const inv = 1.0 / Math.hypot(dx, dy, dz);
      const o = (v * W + u) * 3;
      dirs[o] = dx * inv; dirs[o + 1] = dy * inv; dirs[o + 2] = dz * inv;
    }
  }
  rayCache[key] = { dirs, fx, fy, pitchW, pitchH };
  return rayCache[key];
}

function project3D(p, key) {
  const d = LENS_DATA[key], ep = d.ep, rc = getRayGrid(key);
  const rx = p[0] - ep.pos[0], ry = p[1] - ep.pos[1], rz = p[2] - ep.pos[2];
  const depth = Math.max(1e-3, -(rx * ep.fwd[0] + ry * ep.fwd[1] + rz * ep.fwd[2]));
  const xc = rx * ep.right[0] + ry * ep.right[1] + rz * ep.right[2];
  const yc = rx * ep.up[0] + ry * ep.up[1] + rz * ep.up[2];
  const sx = rc.fx * (xc / depth), sy = rc.fy * (yc / depth);
  return [sx / rc.pitchW + (W - 1) * 0.5, -sy / rc.pitchH + (H - 1) * 0.5];
}

function lidBounds(xRel, op) {
  const arch = Math.max(0, 1 - (xRel / 14.0) ** 2);
  return [(1.2 + 5.6 * op) * arch - 0.5 * (1 - arch), -(0.8 + 4.4 * op) * arch - 0.5 * (1 - arch)];
}

function solveP1Glint(ledPos, camPos, cCenter, cRad, gaze, limbusR, eyeCenter, op) {
  let vx = ledPos[0] - cCenter[0], vy = ledPos[1] - cCenter[1], vz = ledPos[2] - cCenter[2];
  let vn = Math.hypot(vx, vy, vz); vx /= vn; vy /= vn; vz /= vn;
  let cx = camPos[0] - cCenter[0], cy = camPos[1] - cCenter[1], cz = camPos[2] - cCenter[2];
  let cn = Math.hypot(cx, cy, cz); cx /= cn; cy /= cn; cz /= cn;
  let nx = vx + cx, ny = vy + cy, nz = vz + cz;
  let nn = Math.hypot(nx, ny, nz); if (nn < 1e-6) return null;
  nx /= nn; ny /= nn; nz /= nn;
  let px, py, pz;
  for (let it = 0; it < 12; it++) {
    px = cCenter[0] + cRad * nx; py = cCenter[1] + cRad * ny; pz = cCenter[2] + cRad * nz;
    let lx = ledPos[0] - px, ly = ledPos[1] - py, lz = ledPos[2] - pz;
    let ld = Math.hypot(lx, ly, lz);
    let kx = camPos[0] - px, ky = camPos[1] - py, kz = camPos[2] - pz;
    let kd = Math.hypot(kx, ky, kz);
    let bx = lx / ld + kx / kd, by = ly / ld + ky / kd, bz = lz / ld + kz / kd;
    let bn = Math.hypot(bx, by, bz); if (bn < 1e-6) return null;
    nx = bx / bn; ny = by / bn; nz = bz / bn;
  }
  px = cCenter[0] + cRad * nx; py = cCenter[1] + cRad * ny; pz = cCenter[2] + cRad * nz;
  const rx = px - cCenter[0], ry = py - cCenter[1], rz = pz - cCenter[2];
  const ax = rx * gaze[0] + ry * gaze[1] + rz * gaze[2];
  if (ax <= 0) return null;
  const lat = Math.hypot(rx - ax * gaze[0], ry - ax * gaze[1], rz - ax * gaze[2]);
  if (lat > limbusR * 0.99) return null;
  const [yUp, yLo] = lidBounds(px - eyeCenter[0], op);
  const yr = py - eyeCenter[1];
  if (yr > yUp || yr < yLo) return null;
  return [px, py, pz];
}

// Forward map ideal (u,v) -> distorted (u,v) via IDW on real .seq 2D field points
function mapIdealToDistorted(uPx, vPx, key) {
  const d = LENS_DATA[key];
  const un = uPx / W, vn = vPx / H;
  let sw = 0, su = 0, sv = 0, sri = 0;
  for (let i = 0; i < d.fields.length; i++) {
    const f = d.fields[i];
    const d2 = (un - f[0]) ** 2 + (vn - f[1]) ** 2 + 1e-6;
    const w = 1.0 / (d2 * d2);
    sw += w; su += w * f[2]; sv += w * f[3]; sri += w * f[4];
  }
  return [(su / sw) * W, (sv / sw) * H, sri / sw];
}

function sampleLut(arr, lw, lh, uNorm, vNorm) {
  const x = Math.max(0, Math.min(lw - 1.001, uNorm * (lw - 1)));
  const y = Math.max(0, Math.min(lh - 1.001, vNorm * (lh - 1)));
  const x0 = x | 0, y0 = y | 0, dx = x - x0, dy = y - y0;
  const i00 = y0 * lw + x0;
  const a = arr[i00] * (1 - dx) + arr[i00 + 1] * dx;
  const b = arr[i00 + lw] * (1 - dx) + arr[i00 + lw + 1] * dx;
  return a * (1 - dy) + b * dy;
}

function drawDiagnostics() {
  const d = LENS_DATA[state.activeKey];
  const isLight = document.documentElement.classList.contains("light");
  // 1) Distortion Vector Field
  ctxDist.fillStyle = isLight ? "#f8fafc" : "#0b1117";
  ctxDist.fillRect(0, 0, cvDist.width, cvDist.height);
  const scaleX = cvDist.width, scaleY = cvDist.height;
  let maxShiftPx = 0;
  for (const f of d.fields) {
    const sx = (f[2] - f[0]) * d.sensor.w, sy = (f[3] - f[1]) * d.sensor.h;
    maxShiftPx = Math.max(maxShiftPx, Math.hypot(sx, sy));
  }
  document.getElementById("distMeta").textContent = `max ${maxShiftPx.toFixed(1)} px (${d.fields.length}/121 valid)`;
  for (const f of d.fields) {
    const x0 = f[0] * scaleX, y0 = f[1] * scaleY;
    const x1 = f[2] * scaleX, y1 = f[3] * scaleY;
    const shift = Math.hypot((f[2] - f[0]) * d.sensor.w, (f[3] - f[1]) * d.sensor.h);
    const t = Math.min(1, shift / Math.max(10, maxShiftPx));
    ctxDist.strokeStyle = `hsl(${Math.round(210 - 205 * t)}, 90%, ${isLight ? 42 : 58}%)`;
    ctxDist.lineWidth = 1.4;
    ctxDist.beginPath(); ctxDist.moveTo(x0, y0); ctxDist.lineTo(x1, y1); ctxDist.stroke();
    ctxDist.fillStyle = ctxDist.strokeStyle;
    ctxDist.fillRect(x1 - 1.5, y1 - 1.5, 3, 3);
  }

  // 2) 5x5 Asymmetric PSF Mosaic
  const mosaic = ctxPsf.createImageData(225, 225);
  const psf = d.psf_5x5;
  for (let r = 0; r < 5; r++) {
    for (let c = 0; c < 5; c++) {
      const k = psf[r][c];
      for (let py = 0; py < 15; py++) {
        for (let px = 0; px < 15; px++) {
          const v = k[py * 15 + px];
          // Inferno-like palette
          const R = Math.min(255, Math.round(255 * Math.min(1, v * 1.65)));
          const G = Math.min(255, Math.round(255 * Math.pow(v, 1.8)));
          const B = Math.min(255, Math.round(255 * Math.sin(v * Math.PI) * 0.7));
          for (let dy = 0; dy < 3; dy++) {
            for (let dx = 0; dx < 3; dx++) {
              const oy = r * 45 + py * 3 + dy;
              const ox = c * 45 + px * 3 + dx;
              const idx = (oy * 225 + ox) * 4;
              mosaic.data[idx] = R; mosaic.data[idx + 1] = G; mosaic.data[idx + 2] = B; mosaic.data[idx + 3] = 255;
            }
          }
        }
      }
    }
  }
  ctxPsf.putImageData(mosaic, 0, 0);
  document.getElementById("svdMeta").textContent = `SVD K=${d.svd.k} (${d.svd.energy_pct}% energy)`;
  document.getElementById("epLabel").textContent = `${d.ep.oblique_deg}° oblique`;
  document.getElementById("mRiSpot").textContent = `${d.verify.mean_ri} · ${d.verify.med_rms_um}μm`;
  document.getElementById("mVerify").textContent = `${d.verify.pattern_psnr_db}dB · ${d.verify.glint_rms_px}px`;
  document.getElementById("srcInfo").textContent = `${d.filename} (850nm, T2 extract ${d.extraction_sec}s)`;
  document.getElementById("simTitle").textContent =
    state.activeKey === "pancake" ? "2. Simulated IR ET View (Through Pancake)" : "2. Simulated IR ET View (No-Pancake Baseline)";
}

function renderFrame() {
  const t0 = performance.now();
  const key = state.activeKey;
  const d = LENS_DATA[key];
  const ep = d.ep;
  const rc = getRayGrid(key);
  const dirs = rc.dirs;

  // 1) 3D Eye geometry
  const yaw = state.yaw * Math.PI / 180, pitch = state.pitch * Math.PI / 180;
  const gx = Math.cos(pitch) * Math.sin(yaw), gy = Math.sin(pitch), gz = Math.cos(pitch) * Math.cos(yaw);
  const gaze = [gx, gy, gz];
  // Orthonormal iris frame
  let rx = gz, ry = 0, rz = -gx;
  const rn = Math.hypot(rx, ry, rz) || 1; rx /= rn; rz /= rn;
  const ux = gy * rz - gz * ry, uy = gz * rx - gx * rz, uz = gx * ry - gy * rx;

  const eyeR = 12.0, cRad = 7.8, cOff = 5.4, limbusR = 5.7, pupilR = state.pupil * 0.5;
  const eyeC = [state.ex, state.ey, state.ez - (cOff + cRad)];
  const cornC = [eyeC[0] + cOff * gx, eyeC[1] + cOff * gy, eyeC[2] + cOff * gz];

  const rox = ep.pos[0], roy = ep.pos[1], roz = ep.pos[2];
  const ocBx = rox - eyeC[0], ocBy = roy - eyeC[1], ocBz = roz - eyeC[2];
  const cB = ocBx * ocBx + ocBy * ocBy + ocBz * ocBz - eyeR * eyeR;
  const ocCx = rox - cornC[0], ocCy = roy - cornC[1], ocCz = roz - cornC[2];
  const cC = ocCx * ocCx + ocCy * ocCy + ocCz * ocCz - cRad * cRad;
  const skinZ = state.ez - 2.2;
  const op = state.lid;

  // Effective average LED direction for fast diffuse shading
  const leds = [];
  let lxSum = 0, lySum = 0, lzSum = 0, nOn = 0;
  for (let i = 0; i < 8; i++) {
    const a = (state.ledRot + i * 45) * Math.PI / 180;
    const pos = [state.ledR * Math.cos(a), state.ledR * Math.sin(a), state.ledZ];
    leds.push({ id: i, pos, enabled: state.ledEnabled[i] });
    if (state.ledEnabled[i]) { lxSum += pos[0]; lySum += pos[1]; lzSum += pos[2]; nOn++; }
  }
  const lAvg = nOn > 0 ? [lxSum / nOn, lySum / nOn, lzSum / nOn] : [0, 0, 15];
  const lScale = nOn > 0 ? 0.85 : 0.0;

  // Ray-cast 3D eye at 320x240
  for (let v = 0; v < H; v++) {
    const rowOff = v * W;
    for (let u = 0; u < W; u++) {
      const idx = rowOff + u;
      const o3 = idx * 3;
      const dx = dirs[o3], dy = dirs[o3 + 1], dz = dirs[o3 + 2];

      // Intersect eyeball & cornea
      const bB = dx * ocBx + dy * ocBy + dz * ocBz;
      const dB = bB * bB - cB;
      let hitB = dB > 0;
      let tB = hitB ? -bB - Math.sqrt(dB) : 1e6;
      if (tB <= 0) hitB = false;

      const bC = dx * ocCx + dy * ocCy + dz * ocCz;
      const dC = bC * bC - cC;
      let hitC = dC > 0;
      let tC = hitC ? -bC - Math.sqrt(dC) : 1e6;
      let useC = false;
      if (hitC && tC > 0) {
        const pcx = rox + tC * dx - cornC[0], pcy = roy + tC * dy - cornC[1], pcz = roz + tC * dz - cornC[2];
        const ax = pcx * gx + pcy * gy + pcz * gz;
        if (ax > 0) {
          const lx = pcx - ax * gx, ly = pcy - ax * gy, lz = pcz - ax * gz;
          if (lx * lx + ly * ly + lz * lz <= limbusR * limbusR && tC <= tB + 0.5) useC = true;
        }
      }
      const hitEye = hitB || useC;
      const tEye = useC ? tC : tB;
      const tSkin = dz < -1e-5 ? (skinZ - roz) / dz : 45.0;
      const px = rox + (hitEye ? tEye : tSkin) * dx;
      const py = roy + (hitEye ? tEye : tSkin) * dy;
      const pz = roz + (hitEye ? tEye : tSkin) * dz;

      const xRel = px - eyeC[0], yRel = py - eyeC[1];
      const [yUp, yLo] = lidBounds(xRel, op);
      const inFis = yRel <= yUp && yRel >= yLo && Math.abs(xRel) <= 14.0;
      const eyeVis = hitEye && inFis;

      let alb, nx, ny, nz;
      if (eyeVis) {
        if (useC) { nx = (px - cornC[0]) / cRad; ny = (py - cornC[1]) / cRad; nz = (pz - cornC[2]) / cRad; }
        else { nx = (px - eyeC[0]) / eyeR; ny = (py - eyeC[1]) / eyeR; nz = (pz - eyeC[2]) / eyeR; }
        const rgx = px - cornC[0], rgy = py - cornC[1], rgz = pz - cornC[2];
        const ix = rgx * rx + rgy * ry + rgz * rz;
        const iy = rgx * ux + rgy * uy + rgz * uz;
        const rI = Math.hypot(ix, iy);
        const pA = Math.max(0, Math.min(1, (rI - pupilR) / 0.22 + 0.5));
        const lA = Math.max(0, Math.min(1, (rI - limbusR) / 0.35 + 0.5));
        const ang = Math.atan2(iy, ix);
        const irisT = 0.33 + 0.055 * Math.sin(24 * ang + 0.8 * rI) + 0.03 * Math.cos(39 * ang - 1.1 * rI);
        alb = (0.035 * (1 - pA) + irisT * pA) * (1 - lA) + 0.72 * lA;
        const topSh = 1 - 0.25 * Math.exp(-Math.max(0, yUp - yRel) / 1.2);
        alb *= topSh;
      } else {
        nx = Math.max(-0.3, Math.min(0.3, xRel * 0.015));
        ny = Math.max(-0.3, Math.min(0.3, yRel * 0.02));
        nz = 0.94;
        const ld = Math.min(Math.abs(yRel - yUp), Math.abs(yRel - yLo));
        alb = 0.54 * (inFis ? 1.0 : 1.0 - 0.55 * Math.exp(-((ld / 0.65) ** 2)));
      }
      const tlx = lAvg[0] - px, tly = lAvg[1] - py, tlz = lAvg[2] - pz;
      const d2 = tlx * tlx + tly * tly + tlz * tlz + 1;
      const ndl = Math.max(0, (nx * tlx + ny * tly + nz * tlz) / Math.sqrt(d2));
      const att = Math.min(2.1, 484 / d2);
      bufIdeal[idx] = Math.min(1.0, alb * (0.14 + lScale * ndl * att));
    }
  }

  // 2) Exact 3D Purkinje P1 Corneal Glints
  const glints = [];
  for (const led of leds) {
    if (!led.enabled) continue;
    const p3 = solveP1Glint(led.pos, ep.pos, cornC, cRad, gaze, limbusR, eyeC, op);
    if (!p3) continue;
    const uv = project3D(p3, key);
    const [du, dv, riVal] = mapIdealToDistorted(uv[0], uv[1], key);
    const inS = du >= 0 && du < W && dv >= 0 && dv < H;
    const lost = !inS || riVal < 0.08;
    // Scale shift back to native 640x480 sensor pixels for consistency with PRD metrics
    const shiftNative = Math.hypot((du - uv[0]) * (d.sensor.w / W), (dv - uv[1]) * (d.sensor.h / H));
    glints.push({ id: led.id, uv, duv: [du, dv], shiftNative, lost });

    // Splat specular P1 glint on ideal buffer
    const rad = 5, sig2 = 2 * 1.15 * 1.15;
    const x0 = Math.max(0, (uv[0] | 0) - rad), x1 = Math.min(W - 1, (uv[0] | 0) + rad);
    const y0 = Math.max(0, (uv[1] | 0) - rad), y1 = Math.min(H - 1, (uv[1] | 0) + rad);
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const r2 = (x - uv[0]) ** 2 + (y - uv[1]) ** 2;
        bufIdeal[y * W + x] = Math.min(2.2, bufIdeal[y * W + x] + 1.65 * Math.exp(-r2 / sig2));
      }
    }
  }

  // 3) Stage 2B Backward Asymmetric Distortion Warp + RI/Transmission
  const lw = d.lut_w, lh = d.lut_h, buArr = d.bu, bvArr = d.bv, riArr = d.ri;
  for (let v = 0; v < H; v++) {
    const vn = v / (H - 1);
    const rowOff = v * W;
    for (let u = 0; u < W; u++) {
      const un = u / (W - 1);
      const su = sampleLut(buArr, lw, lh, un, vn) * W;
      const sv = sampleLut(bvArr, lw, lh, un, vn) * H;
      const ri = state.tier2 ? sampleLut(riArr, lw, lh, un, vn) : 1.0;
      let val = 0;
      if (su >= 0 && su < W - 1 && sv >= 0 && sv < H - 1) {
        const x0 = su | 0, y0 = sv | 0, fx = su - x0, fy = sv - y0;
        const i00 = y0 * W + x0;
        const a = bufIdeal[i00] * (1 - fx) + bufIdeal[i00 + 1] * fx;
        const b = bufIdeal[i00 + W] * (1 - fx) + bufIdeal[i00 + W + 1] * fx;
        val = a * (1 - fy) + b * fy;
      }
      bufWarp[rowOff + u] = val * ri;
    }
  }

  // 4) Tier 2 Fast Spatially-Varying Asymmetric Blur Approximation (field-dependent radius matched to RMS spot)
  let simSrc = bufWarp;
  if (state.tier2) {
    const blurScale = key === "pancake" ? 1.55 : 0.65;
    // Separable 5-tap asymmetric kernel weighted by local off-axis Pancake blur
    for (let v = 0; v < H; v++) {
      const rO = v * W;
      for (let u = 1; u < W - 1; u++) {
        const k = blurScale * (0.28 + 0.18 * (v / H));
        const c = 1 - 2 * Math.min(0.32, k * 0.22);
        const s = (1 - c) * 0.5;
        bufTemp[rO + u] = bufWarp[rO + u - 1] * s + bufWarp[rO + u] * c + bufWarp[rO + u + 1] * s;
      }
    }
    for (let v = 1; v < H - 1; v++) {
      const rO = v * W;
      for (let u = 0; u < W; u++) {
        const k = blurScale * (0.32 + 0.22 * (1 - v / H));
        const c = 1 - 2 * Math.min(0.34, k * 0.24);
        const s = (1 - c) * 0.5;
        bufBlur[rO + u] = bufTemp[rO - W + u] * s + bufTemp[rO + u] * c + bufTemp[rO + W + u] * s;
      }
    }
    simSrc = bufBlur;
  }

  // Blit both buffers
  for (let i = 0; i < W * H; i++) {
    const a = Math.min(255, Math.max(0, (bufIdeal[i] * 255) | 0));
    const b = Math.min(255, Math.max(0, (simSrc[i] * 255) | 0));
    const o = i * 4;
    imgIdeal.data[o] = a; imgIdeal.data[o + 1] = a; imgIdeal.data[o + 2] = a; imgIdeal.data[o + 3] = 255;
    imgSim.data[o] = b; imgSim.data[o + 1] = b; imgSim.data[o + 2] = b; imgSim.data[o + 3] = 255;
  }
  ctxIdeal.putImageData(imgIdeal, 0, 0);
  ctxSim.putImageData(imgSim, 0, 0);

  // Pupil contour & Glint vector overlays
  const irisDist = Math.sqrt(Math.max(0.1, cRad * cRad - limbusR * limbusR));
  const pCenter3 = [cornC[0] + irisDist * gx, cornC[1] + irisDist * gy, cornC[2] + irisDist * gz];
  const pCenterIdeal = project3D(pCenter3, key);
  const pCenterDist = mapIdealToDistorted(pCenterIdeal[0], pCenterIdeal[1], key);
  const pupilShiftNative = Math.hypot(
    (pCenterDist[0] - pCenterIdeal[0]) * (d.sensor.w / W),
    (pCenterDist[1] - pCenterIdeal[1]) * (d.sensor.h / H)
  );

  if (state.overlay) {
    // Draw pupil contour
    ctxIdeal.strokeStyle = "#38bdf8"; ctxIdeal.lineWidth = 1.1; ctxIdeal.beginPath();
    ctxSim.strokeStyle = "#facc15"; ctxSim.lineWidth = 1.2; ctxSim.beginPath();
    for (let k = 0; k <= 28; k++) {
      const th = (k / 28) * Math.PI * 2;
      const pt = [
        pCenter3[0] + pupilR * (Math.cos(th) * rx + Math.sin(th) * ux),
        pCenter3[1] + pupilR * (Math.cos(th) * ry + Math.sin(th) * uy),
        pCenter3[2] + pupilR * (Math.cos(th) * rz + Math.sin(th) * uz),
      ];
      const uv = project3D(pt, key);
      const duv = mapIdealToDistorted(uv[0], uv[1], key);
      if (k === 0) { ctxIdeal.moveTo(uv[0], uv[1]); ctxSim.moveTo(duv[0], duv[1]); }
      else { ctxIdeal.lineTo(uv[0], uv[1]); ctxSim.lineTo(duv[0], duv[1]); }
    }
    ctxIdeal.stroke(); ctxSim.stroke();

    // Draw Glints & shift arrows
    for (const g of glints) {
      ctxIdeal.strokeStyle = "#38bdf8"; ctxIdeal.lineWidth = 1.2;
      ctxIdeal.beginPath(); ctxIdeal.arc(g.uv[0], g.uv[1], 4, 0, Math.PI * 2); ctxIdeal.stroke();

      ctxSim.strokeStyle = "#f59e0b"; ctxSim.lineWidth = 1.2;
      ctxSim.beginPath(); ctxSim.moveTo(g.uv[0], g.uv[1]); ctxSim.lineTo(g.duv[0], g.duv[1]); ctxSim.stroke();
      ctxSim.strokeStyle = g.lost ? "#ef4444" : "#22c55e"; ctxSim.lineWidth = 1.5;
      ctxSim.beginPath();
      ctxSim.moveTo(g.duv[0] - 4, g.duv[1]); ctxSim.lineTo(g.duv[0] + 4, g.duv[1]);
      ctxSim.moveTo(g.duv[0], g.duv[1] - 4); ctxSim.lineTo(g.duv[0], g.duv[1] + 4);
      ctxSim.stroke();
    }
  }

  // Update HUD metrics
  const dt = Math.max(0.5, performance.now() - t0);
  const visOk = glints.filter(g => !g.lost);
  const meanS = visOk.length ? visOk.reduce((a, b) => a + b.shiftNative, 0) / visOk.length : 0;
  const maxS = visOk.length ? Math.max(...visOk.map(g => g.shiftNative)) : 0;
  document.getElementById("mFps").textContent = `${(1000 / dt).toFixed(0)} fps (${dt.toFixed(1)}ms)`;
  document.getElementById("mGlintShift").textContent = `${meanS.toFixed(1)} / ${maxS.toFixed(1)} px`;
  document.getElementById("mPupilShift").textContent = `${pupilShiftNative.toFixed(1)} px`;
  document.getElementById("mGlintVis").textContent = `${visOk.length} / ${glints.length} (${leds.filter(l=>l.enabled).length} on)`;
}

// Wire controls
function bindSlider(id, valId, prop, fmt) {
  const el = document.getElementById(id), vEl = document.getElementById(valId);
  el.addEventListener("input", () => { state[prop] = parseFloat(el.value); vEl.textContent = fmt(state[prop]); renderFrame(); });
}
bindSlider("sYaw", "vYaw", "yaw", v => `${v}°`);
bindSlider("sPitch", "vPitch", "pitch", v => `${v}°`);
bindSlider("sEx", "vEx", "ex", v => `${v.toFixed(1)} mm`);
bindSlider("sEy", "vEy", "ey", v => `${v.toFixed(1)} mm`);
bindSlider("sEz", "vEz", "ez", v => `${v.toFixed(1)} mm`);
bindSlider("sPupil", "vPupil", "pupil", v => `${v.toFixed(1)} mm`);
bindSlider("sLid", "vLid", "lid", v => v.toFixed(2));
bindSlider("sLedR", "vLedR", "ledR", v => `${v.toFixed(1)} mm`);
bindSlider("sLedZ", "vLedZ", "ledZ", v => `${v.toFixed(1)} mm`);
bindSlider("sLedRot", "vLedRot", "ledRot", v => `${v.toFixed(1)}°`);

const ledGrid = document.getElementById("ledGrid");
for (let i = 0; i < 8; i++) {
  const b = document.createElement("button");
  b.textContent = `LED ${i}`;
  b.className = "py-1 rounded border border-[var(--border)] font-mono bg-[var(--primary)] text-[var(--primary-foreground)]";
  b.addEventListener("click", () => {
    state.ledEnabled[i] = !state.ledEnabled[i];
    b.className = state.ledEnabled[i]
      ? "py-1 rounded border border-[var(--border)] font-mono bg-[var(--primary)] text-[var(--primary-foreground)]"
      : "py-1 rounded border border-[var(--border)] font-mono bg-[var(--background)] text-[var(--muted-foreground)]";
    renderFrame();
  });
  ledGrid.appendChild(b);
}

function updateModeButtons() {
  const p = document.getElementById("btnPancake"), b = document.getElementById("btnBaseline");
  const onCls = "px-3 py-1.5 rounded-md font-medium border border-[var(--border)] bg-[var(--primary)] text-[var(--primary-foreground)]";
  const offCls = "px-3 py-1.5 rounded-md font-medium border border-[var(--border)] bg-[var(--card)] text-[var(--foreground)]";
  p.className = state.activeKey === "pancake" ? onCls : offCls;
  b.className = state.activeKey === "baseline" ? onCls : offCls;
  document.getElementById("btnTier").textContent = state.tier2 ? "Mode: Tier 2 (Full PSF + RI)" : "Mode: Tier 1 (Fast Distortion Only)";
}
document.getElementById("btnPancake").addEventListener("click", () => { state.activeKey = "pancake"; updateModeButtons(); drawDiagnostics(); renderFrame(); });
document.getElementById("btnBaseline").addEventListener("click", () => { state.activeKey = "baseline"; updateModeButtons(); drawDiagnostics(); renderFrame(); });
document.getElementById("btnTier").addEventListener("click", () => { state.tier2 = !state.tier2; updateModeButtons(); renderFrame(); });
document.getElementById("chkOverlay").addEventListener("change", (e) => { state.overlay = e.target.checked; renderFrame(); });
document.getElementById("btnReset").addEventListener("click", () => {
  Object.assign(state, { yaw: 6, pitch: -4, ex: 0, ey: 0, ez: 0, pupil: 3.8, lid: 0.85, ledR: 17.5, ledZ: 14.5, ledRot: 22.5 });
  document.getElementById("sYaw").value = 6; document.getElementById("vYaw").textContent = "6°";
  document.getElementById("sPitch").value = -4; document.getElementById("vPitch").textContent = "-4°";
  document.getElementById("sEx").value = 0; document.getElementById("vEx").textContent = "0.0 mm";
  document.getElementById("sEy").value = 0; document.getElementById("vEy").textContent = "0.0 mm";
  document.getElementById("sEz").value = 0; document.getElementById("vEz").textContent = "0.0 mm";
  document.getElementById("sPupil").value = 3.8; document.getElementById("vPupil").textContent = "3.8 mm";
  document.getElementById("sLid").value = 0.85; document.getElementById("vLid").textContent = "0.85";
  document.getElementById("sLedR").value = 17.5; document.getElementById("vLedR").textContent = "17.5 mm";
  document.getElementById("sLedZ").value = 14.5; document.getElementById("vLedZ").textContent = "14.5 mm";
  document.getElementById("sLedRot").value = 22.5; document.getElementById("vLedRot").textContent = "22.5°";
  renderFrame();
});

window.addEventListener("themechange", () => { drawDiagnostics(); });
updateModeButtons();
drawDiagnostics();
renderFrame();
</script>
</body>
</html>
"""


def build_interactive_html(pancake_seq: Path, baseline_seq: Path) -> str:
    arch_p = characterize_lens(pancake_seq, tier=ExtractionTier.TIER2_FULL_OPTICAL, field_grid=(11, 11))
    arch_b = characterize_lens(baseline_seq, tier=ExtractionTier.TIER2_FULL_OPTICAL, field_grid=(11, 11))
    payload = {
        "pancake": _pack_archive_for_web(arch_p, pancake_seq),
        "baseline": _pack_archive_for_web(arch_b, baseline_seq),
    }
    return HTML_TEMPLATE.replace("__LENS_DATA_JSON__", json.dumps(payload, separators=(",", ":")))


def main() -> int:
    parser = argparse.ArgumentParser(description="Export self-contained interactive Phase 1 HTML simulator")
    parser.add_argument("--pancake", type=Path, default=Path("samples/moohan_pancake_ir_et.seq"))
    parser.add_argument("--baseline", type=Path, default=Path("samples/ir_et_baseline_no_pancake.seq"))
    parser.add_argument("--out", type=Path, default=Path("outputs/cameraview_interactive.html"))
    args = parser.parse_args()

    html = build_interactive_html(args.pancake, args.baseline)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"Exported interactive Phase 1 simulator ({len(html) // 1024} KB): {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
