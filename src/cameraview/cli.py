"""Command-line interface for CameraView Phase 1 prototype.

Subcommands:
- characterize: Load Code V `.seq`/`.len` -> extract Tier 1 / Tier 2 `.npz` + `.json` archive
- simulate:     Render 3D Eye + IR LED Glints through `.seq` lens and save diagnostic comparison PNG
- compare:      Side-by-side Design A vs Design B (e.g. With Pancake vs Baseline) visual & numeric report
- verify:       Run FR-4 quantitative verification suite (SVD energy, PSNR/SSIM, Glint sub-pixel RMS error)
- export-macro: Generate Windows Code V 26 FMA/PSF/TRA and IMS Ground Truth `.seq` macros
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .cad_layout import extract_3d_mechanical_layout, save_cad_multiview_figure
from .codev_extractor import CodeVComBackend, characterize_lens
from .eye_model import EyeParams, default_ir_led_ring
from .optical_pipeline import PipelineOptions, RealTimeOpticalPipeline
from .schema import ExtractionTier
from .seq_parser import parse_seq_file
from .verifier import run_full_verification


def _save_simulation_figure(
    out_path: Path,
    archive,
    res_t1,
    res_t2,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=140)
    fig.patch.set_facecolor("#0f1419")
    for ax in axes.ravel():
        ax.set_facecolor("#161d24")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    # 1) Ideal Oblique 3D Eye + Glints (Pre-Optics)
    ax0 = axes[0, 0]
    ax0.imshow(res_t2.ideal_ir, cmap="gray", vmin=0, vmax=1)
    ax0.set_title("1. Ideal Oblique View (3D Eye + 8 IR LEDs, Pre-Optics)", color="#e2e8f0", fontsize=10)
    if res_t2.pupil_contour_ideal_uv is not None:
        c = res_t2.pupil_contour_ideal_uv
        ax0.plot(np.append(c[:, 0], c[0, 0]), np.append(c[:, 1], c[0, 1]), "c--", lw=1.0, alpha=0.8)
    for g in res_t2.glints:
        if g.visible_on_cornea and g.ideal_uv is not None:
            ax0.plot(g.ideal_uv[0], g.ideal_uv[1], "o", ms=5, mfc="none", mec="#38bdf8", mew=1.2)

    # 2) Post-Optics Tier 2 Simulated ET Camera View (Distortion + SVD Asymmetric PSF + RI)
    ax1 = axes[0, 1]
    ax1.imshow(res_t2.simulated_ir, cmap="gray", vmin=0, vmax=1)
    m = res_t2.metrics
    ax1.set_title(
        f"2. Simulated IR ET View ({archive.metadata.lens_title[:36]}...)\n"
        f"Tier2 {m.frame_time_ms:.1f}ms | Glint shift: mean {m.mean_glint_shift_px:.1f}px, max {m.max_glint_shift_px:.1f}px | RI={m.mean_ri_transmission:.2f}",
        color="#e2e8f0",
        fontsize=9.5,
    )
    c_d = res_t2.pupil_contour_distorted_uv
    ax1.plot(np.append(c_d[:, 0], c_d[0, 0]), np.append(c_d[:, 1], c_d[0, 1]), "y-", lw=1.1, alpha=0.85, label="Distorted pupil")
    for g in res_t2.glints:
        if g.visible_on_cornea and g.ideal_uv is not None and g.distorted_uv is not None:
            color = "#ef4444" if g.lost_in_optics else "#22c55e"
            ax1.annotate(
                "",
                xy=g.distorted_uv,
                xytext=g.ideal_uv,
                arrowprops=dict(arrowstyle="->", color="#f59e0b", lw=1.1),
            )
            ax1.plot(g.distorted_uv[0], g.distorted_uv[1], "+", ms=7, color=color, mew=1.5)

    # 3) 2D Asymmetric Distortion Vector Field (PSF Centroid - Ideal Pinhole)
    ax2 = axes[1, 0]
    w, h = archive.metadata.sensor.width_px, archive.metadata.sensor.height_px
    pitch_mm = archive.metadata.sensor.pixel_pitch_um * 1e-3
    vm = archive.valid_mask
    iu = archive.ideal_x_mm[vm] / pitch_mm + (w - 1) * 0.5
    iv = -archive.ideal_y_mm[vm] / pitch_mm + (h - 1) * 0.5
    du = (archive.centroid_x_mm[vm] - archive.ideal_x_mm[vm]) / pitch_mm
    dv = -(archive.centroid_y_mm[vm] - archive.ideal_y_mm[vm]) / pitch_mm
    mag = np.hypot(du, dv)
    q = ax2.quiver(iu, iv, du, dv, mag, cmap="turbo", scale_units="xy", angles="xy")
    ax2.invert_yaxis()
    ax2.set_xlim(0, w)
    ax2.set_ylim(h, 0)
    ax2.set_title(
        f"3. 2D Asymmetric Distortion Map (PSF Centroid, max={mag.max():.1f} px)",
        color="#e2e8f0",
        fontsize=10,
    )
    cb = fig.colorbar(q, ax=ax2, fraction=0.046, pad=0.04)
    cb.set_label("Shift (px)", color="#cbd5e1", fontsize=8)
    cb.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1")

    # 4) 5x5 Sample of 2D Asymmetric PSFs Across Field
    ax3 = axes[1, 1]
    if archive.psf_grid is not None:
        ny, nx, kh, kw = archive.psf_grid.shape
        iy_s = np.linspace(0, ny - 1, 5, dtype=int)
        ix_s = np.linspace(0, nx - 1, 5, dtype=int)
        mosaic = np.zeros((5 * kh, 5 * kw), dtype=np.float32)
        for r, fy in enumerate(iy_s):
            for c_i, fx in enumerate(ix_s):
                p = archive.psf_grid[fy, fx]
                p_norm = p / max(float(np.max(p)), 1e-9)
                mosaic[r * kh : (r + 1) * kh, c_i * kw : (c_i + 1) * kw] = np.sqrt(p_norm)
        ax3.imshow(mosaic, cmap="inferno")
        ax3.set_title(
            f"4. 2D Asymmetric PSF Mosaic (5x5 fields, sqrt scale)\n"
            f"SVD K={archive.metadata.svd_num_components} ({archive.metadata.svd_energy_ratio*100:.2f}% energy)",
            color="#e2e8f0",
            fontsize=9.5,
        )
    else:
        ax3.imshow(archive.dense_ri_map, cmap="viridis")
        ax3.set_title("4. Dense RI * IR Transmission Map (Tier 1)", color="#e2e8f0", fontsize=10)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def _save_chessboard_figure(out_path: Path, archive, res) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), dpi=140)
    fig.patch.set_facecolor("#0f1419")
    for ax in axes:
        ax.set_facecolor("#161d24")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    ax0, ax1 = axes
    h, w = res.ideal_ir.shape
    ax0.imshow(res.ideal_ir, cmap="gray", vmin=0, vmax=1)
    ax0.set_title(
        f"1. Ideal Oblique {res.squares}x{res.squares} Numbered (1-{res.squares*res.squares}) Chessboard ({res.board_size_mm:.0f} mm > IR FOV)",
        color="#e2e8f0",
        fontsize=9.5,
    )
    ci = res.corners_ideal_uv
    ax0.plot(ci[:, :, 0].ravel(), ci[:, :, 1].ravel(), "o", ms=2.5, color="#38bdf8", alpha=0.85)
    ax0.set_xlim(0, w)
    ax0.set_ylim(h, 0)

    ax1.imshow(res.simulated_ir, cmap="gray", vmin=0, vmax=1)
    ax1.set_title(
        f"2. Simulated IR ET View ({archive.metadata.lens_title[:38]}...)\n"
        f"In-FOV Corners: {res.visible_corners}/{res.total_corners} | FOV Fill: {res.fov_coverage_ratio*100:.0f}% | Shift: mean {res.mean_corner_shift_px:.1f} px, max {res.max_corner_shift_px:.1f} px",
        color="#e2e8f0",
        fontsize=9.0,
    )
    cd = res.corners_distorted_uv
    vm = res.corner_valid_mask
    for r in range(cd.shape[0]):
        ax1.plot(cd[r, :, 0], cd[r, :, 1], "-", color="#facc15", lw=0.8, alpha=0.75)
    for c in range(cd.shape[1]):
        ax1.plot(cd[:, c, 0], cd[:, c, 1], "-", color="#facc15", lw=0.8, alpha=0.75)
    ax1.plot(cd[vm, 0], cd[vm, 1], "+", ms=4.5, color="#22c55e", mew=1.1)
    ax1.set_xlim(0, w)
    ax1.set_ylim(h, 0)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cameraview", description="CameraView Phase 1 IR ET Simulator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_char = sub.add_parser("characterize", help="Characterize a Code V .seq/.len file into .npz/.json")
    p_char.add_argument("lens", type=Path)
    p_char.add_argument("--tier", choices=["tier1", "tier2"], default="tier2")
    p_char.add_argument("--wavelength", type=float, default=850.0)
    p_char.add_argument("--grid", type=int, default=11, help="2D asymmetric field grid size (NxN)")
    p_char.add_argument("--out", type=Path, required=True)

    p_sim = sub.add_parser("simulate", help="Simulate 3D Eye or 10x10 Chessboard through a .seq lens")
    p_sim.add_argument("lens", type=Path)
    p_sim.add_argument("--scene", choices=["eye", "chess"], default="eye")
    p_sim.add_argument("--wavelength", type=float, default=850.0)
    p_sim.add_argument("--gaze-yaw", type=float, default=8.0)
    p_sim.add_argument("--gaze-pitch", type=float, default=-5.0)
    p_sim.add_argument("--eyebox-x", type=float, default=0.0)
    p_sim.add_argument("--eyebox-y", type=float, default=0.0)
    p_sim.add_argument("--eyebox-z", type=float, default=0.0)
    p_sim.add_argument("--pupil-mm", type=float, default=3.8)
    p_sim.add_argument("--chess-squares", type=int, default=10)
    p_sim.add_argument("--chess-size-mm", type=float, default=42.0)
    p_sim.add_argument("--cache-dir", type=Path, default=Path(".cache/cameraview"))
    p_sim.add_argument("--out", type=Path, default=Path("outputs/simulation.png"))

    p_ver = sub.add_parser("verify", help="Run FR-4 quantitative verification on a .seq lens")
    p_ver.add_argument("lens", type=Path)
    p_ver.add_argument("--wavelength", type=float, default=850.0)
    p_ver.add_argument("--grid", type=int, default=11)

    p_mac = sub.add_parser("export-macro", help="Export Windows Code V 26 FMA/PSF/TRA & IMS macros")
    p_mac.add_argument("lens", type=Path)
    p_mac.add_argument("--out-dir", type=Path, default=Path("outputs/codev_macros"))

    p_cad = sub.add_parser("cad", help="Export 4-view 3D XYZ mechanical/optical CAD layout drawing")
    p_cad.add_argument("lens", type=Path)
    p_cad.add_argument("--wavelength", type=float, default=850.0)
    p_cad.add_argument("--gaze-yaw", type=float, default=8.0)
    p_cad.add_argument("--gaze-pitch", type=float, default=-5.0)
    p_cad.add_argument("--elev", type=float, default=18.0, help="3D Iso elevation angle (deg)")
    p_cad.add_argument("--azim", type=float, default=-58.0, help="3D Iso azimuth angle (deg)")
    p_cad.add_argument("--target-xyz", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    p_cad.add_argument("--span-mm", type=float, default=35.0, help="Half-span around target-xyz (mm)")
    p_cad.add_argument(
        "--step",
        type=Path,
        action="append",
        default=None,
        help="Optional mechanical CAD STEP (.step/.stp) file(s) to overlay in 3D XYZ CAD view",
    )
    p_cad.add_argument(
        "--step-offset",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("DX", "DY", "DZ"),
        help="STEP translation offset in Eye global XYZ (mm)",
    )
    p_cad.add_argument(
        "--step-rot",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("RX", "RY", "RZ"),
        help="STEP Euler rotation in degrees (RX, RY, RZ)",
    )
    p_cad.add_argument("--step-scale", type=float, default=1.0, help="Uniform scale multiplier for STEP model")
    p_cad.add_argument("--out", type=Path, default=Path("outputs/moohan_cad.png"))

    args = parser.parse_args(argv)

    if args.cmd == "characterize":
        tier = (
            ExtractionTier.TIER1_FAST_DISTORTION
            if args.tier == "tier1"
            else ExtractionTier.TIER2_FULL_OPTICAL
        )
        arch = characterize_lens(
            args.lens,
            wavelength_nm=args.wavelength,
            tier=tier,
            field_grid=(args.grid, args.grid),
        )
        npz_p, json_p = arch.save(args.out)
        print(f"Saved characterization archive: {npz_p} and {json_p}")
        print(json.dumps(arch.metadata.to_dict(), indent=2))
        return 0

    if args.cmd == "simulate":
        arch = characterize_lens(
            args.lens,
            wavelength_nm=args.wavelength,
            tier=ExtractionTier.TIER2_FULL_OPTICAL,
            cache_dir=args.cache_dir,
        )
        pipe = RealTimeOpticalPipeline(arch)
        if args.scene == "chess":
            res_c = pipe.simulate_chessboard_frame(
                squares=args.chess_squares,
                board_size_mm=args.chess_size_mm,
                offset_xyz_mm=(args.eyebox_x, args.eyebox_y, args.eyebox_z),
                tilt_yaw_deg=0.0,
                tilt_pitch_deg=0.0,
                options=PipelineOptions(enable_psf=True),
            )
            _save_chessboard_figure(args.out, arch, res_c)
            print(f"Saved {args.chess_squares}x{args.chess_squares} chessboard diagnostic image: {args.out}")
            print(
                json.dumps(
                    {
                        "squares": res_c.squares,
                        "board_size_mm": res_c.board_size_mm,
                        "visible_corners": res_c.visible_corners,
                        "total_corners": res_c.total_corners,
                        "mean_corner_shift_px": res_c.mean_corner_shift_px,
                        "max_corner_shift_px": res_c.max_corner_shift_px,
                        "frame_time_ms": res_c.frame_time_ms,
                    },
                    indent=2,
                )
            )
            return 0

        eye = EyeParams(
            gaze_yaw_deg=args.gaze_yaw,
            gaze_pitch_deg=args.gaze_pitch,
            eyebox_x_mm=args.eyebox_x,
            eyebox_y_mm=args.eyebox_y,
            eyebox_z_mm=args.eyebox_z,
            pupil_diameter_mm=args.pupil_mm,
        )
        leds = default_ir_led_ring(8)
        r1 = pipe.simulate_eye_frame(eye, leds, PipelineOptions(enable_psf=False))
        r2 = pipe.simulate_eye_frame(eye, leds, PipelineOptions(enable_psf=True))
        _save_simulation_figure(args.out, arch, r1, r2)
        print(f"Saved diagnostic image: {args.out}")
        print("Tier 1 metrics:", json.dumps(asdict(r1.metrics), indent=2))
        print("Tier 2 metrics:", json.dumps(asdict(r2.metrics), indent=2))
        return 0

    if args.cmd == "verify":
        system = parse_seq_file(args.lens)
        arch = characterize_lens(
            args.lens,
            wavelength_nm=args.wavelength,
            tier=ExtractionTier.TIER2_FULL_OPTICAL,
            field_grid=(args.grid, args.grid),
        )
        report = run_full_verification(system, arch, EyeParams(gaze_yaw_deg=6.0, gaze_pitch_deg=-4.0), default_ir_led_ring(8))
        print(json.dumps(asdict(report), indent=2))
        return 0

    if args.cmd == "export-macro":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        char_macro = CodeVComBackend.generate_characterization_macro(args.lens, args.out_dir)
        ims_macro = CodeVComBackend.generate_ims_ground_truth_macro(
            args.lens, args.out_dir / "input_pattern.bmp", args.out_dir / "ims_gt.bmp"
        )
        p1 = args.out_dir / f"{args.lens.stem}_characterize.seq"
        p2 = args.out_dir / f"{args.lens.stem}_ims_ground_truth.seq"
        p1.write_text(char_macro, encoding="utf-8")
        p2.write_text(ims_macro, encoding="utf-8")
        print(f"Exported Code V 26 macros:\n  - {p1}\n  - {p2}")
        return 0

    if args.cmd == "cad":
        from .step_loader import check_step_ray_clearance, load_step_file

        system = parse_seq_file(args.lens)
        eye = EyeParams(gaze_yaw_deg=args.gaze_yaw, gaze_pitch_deg=args.gaze_pitch)
        step_palette = ["#94a3b8", "#fb7185", "#2dd4bf", "#c084fc"]
        step_models = []
        if args.step:
            for si, spath in enumerate(args.step):
                sm = load_step_file(
                    spath,
                    offset_xyz_mm=tuple(args.step_offset),
                    rot_xyz_deg=tuple(args.step_rot),
                    scale=args.step_scale,
                    color_hint=step_palette[si % len(step_palette)],
                )
                step_models.append(sm)
        layout = extract_3d_mechanical_layout(
            system,
            wavelength_nm=args.wavelength,
            eye=eye,
            leds=default_ir_led_ring(8),
            step_models=step_models,
        )
        target = tuple(args.target_xyz) if args.target_xyz is not None else None
        out = save_cad_multiview_figure(
            layout,
            args.out,
            elev=args.elev,
            azim=args.azim,
            target_xyz=target,
            span_mm=args.span_mm,
        )
        print(f"Saved 4-view 3D XYZ mechanical CAD drawing: {out}")
        if step_models:
            print("\nLoaded CAD STEP Models:")
            for sm in step_models:
                lo, hi = sm.bbox_min_xyz, sm.bbox_max_xyz
                rep = check_step_ray_clearance(sm, layout.ray_paths)
                status = "CLEAR" if rep.rays_clipped == 0 else f"CLIPPED ({rep.rays_clipped}/{rep.rays_checked} rays)"
                print(
                    f"  - {sm.name} ({sm.backend}): {sm.face_count} faces, {sm.edge_count} edges, "
                    f"BBox X=[{lo[0]:.1f},{hi[0]:.1f}] Y=[{lo[1]:.1f},{hi[1]:.1f}] Z=[{lo[2]:.1f},{hi[2]:.1f}] mm | "
                    f"Optical Clearance: {status}"
                )
        print("\nGlobal Eye-Frame Surface Coordinates (mm):")
        print(f"{'Idx':>3}  {'Label':<24} {'X':>7} {'Y':>7} {'Z':>7}  {'CIR':>5}  {'Glass':<10} {'Coating'}")
        for sf in layout.surface_frames:
            ox, oy, oz = sf.origin_mm
            print(
                f"{sf.index:>3}  {sf.label:<24} {ox:>7.2f} {oy:>7.2f} {oz:>7.2f}  "
                f"{sf.clear_aperture_mm:>5.2f}  {sf.glass:<10} {sf.coating}"
            )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
