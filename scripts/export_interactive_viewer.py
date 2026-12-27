"""Export a self-contained 60fps interactive Phase 1 HTML simulator + 3D XYZ Mechanical CAD viewer.

Extracts both optical characterization (2D cubic distortion fit, aperture hull, SVD/FR-4 metrics)
and exact 3D XYZ mechanical CAD geometry (surfaces, 6-DOF transforms, aspheric sag, traced 3D rays)
directly from any pair of Code V `.seq` prescriptions.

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
from scipy.spatial import ConvexHull

from cameraview.cad_layout import extract_3d_mechanical_layout
from cameraview.codev_extractor import characterize_lens
from cameraview.eye_model import EyeParams, default_ir_led_ring
from cameraview.schema import ExtractionTier
from cameraview.seq_parser import parse_seq_file
from cameraview.verifier import run_full_verification


def _poly3_basis(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [np.ones_like(u), u, v, u * u, u * v, v * v, u**3, u * u * v, u * v * v, v**3]
    )


def pack_lens_for_interactive_cad(seq_path: Path) -> dict:
    """Pack both real-time optical model & exact 3D XYZ mechanical CAD geometry for a `.seq` file."""
    system = parse_seq_file(seq_path)
    arch = characterize_lens(
        seq_path, tier=ExtractionTier.TIER2_FULL_OPTICAL, field_grid=(11, 11)
    )
    layout = extract_3d_mechanical_layout(system, wavelength_nm=arch.metadata.wavelength_nm)
    ver = run_full_verification(
        system, arch, EyeParams(gaze_yaw_deg=6.0, gaze_pitch_deg=-4.0), default_ir_led_ring(8)
    )

    s = arch.metadata.sensor
    w, h, pm = s.width_px, s.height_px, s.pixel_pitch_um * 1e-3
    vm = arch.valid_mask
    iu = (arch.ideal_x_mm[vm] / pm + (w - 1) * 0.5) / w - 0.5
    iv = (-arch.ideal_y_mm[vm] / pm + (h - 1) * 0.5) / h - 0.5
    du = (arch.centroid_x_mm[vm] / pm + (w - 1) * 0.5) / w - 0.5
    dv = (-arch.centroid_y_mm[vm] / pm + (h - 1) * 0.5) / h - 0.5
    ri = arch.ri_transmission[vm]

    bf = _poly3_basis(iu, iv)
    bb = _poly3_basis(du, dv)
    fwd_u = np.linalg.lstsq(bf, du, rcond=None)[0]
    fwd_v = np.linalg.lstsq(bf, dv, rcond=None)[0]
    bwd_u = np.linalg.lstsq(bb, iu, rcond=None)[0]
    bwd_v = np.linalg.lstsq(bb, iv, rcond=None)[0]
    ri_c = np.linalg.lstsq(bb, ri, rcond=None)[0]
    hull = ConvexHull(np.column_stack([du + 0.5, dv + 0.5]))
    hull_pts = [[round(float(du[i] + 0.5), 4), round(float(dv[i] + 0.5), 4)] for i in hull.vertices]

    surfs = []
    for surf, frame in zip(system.surfaces, layout.surface_frames):
        surfs.append(
            {
                "i": frame.index,
                "lbl": frame.label,
                "xyz": [round(v, 2) for v in frame.origin_mm],
                "rot": [[round(float(x), 5) for x in row] for row in frame.rot_local_to_world],
                "r": 0.0 if abs(surf.curvature) < 1e-12 else round(surf.radius, 4),
                "k": surf.conic,
                "a4": surf.asphere_coeffs[0],
                "a6": surf.asphere_coeffs[1],
                "cir": round(frame.clear_aperture_mm, 2),
                "thi": round(surf.thickness, 3),
                "gla": surf.glass,
                "coat": surf.coating,
                "sto": surf.is_stop,
                "tilt": [round(surf.ade, 1), round(surf.bde, 1)],
            }
        )
    els = [
        {"fi": e.front_index, "bi": e.back_index, "cat": e.category, "ca": round(e.clear_aperture_mm, 2)}
        for e in layout.elements
    ]
    rays = []
    vis_rays = []
    for rp in layout.ray_paths:
        pts_rounded = [[round(float(v), 2) for v in pt] for pt in rp.points_xyz]
        if rp.group == "chief":
            rays.append({"c": rp.color_hint, "g": "chief", "p": pts_rounded})
        elif rp.group == "marginal" and rp.label == "Center (0, 0)":
            rays.append({"c": "#7dd3fc", "g": "marg", "p": pts_rounded})
        elif rp.group == "vis_folded":
            vis_rays.append({"c": rp.color_hint, "lbl": rp.label, "p": pts_rounded})

    films = []
    for flm in layout.optical_films:
        # Subsample curves cleanly to keep JSON compact while preserving smooth 3D arcs
        yz_pts = [[round(float(v), 2) for v in pt] for pt in flm.yz_curve_xyz[::2]]
        if not np.allclose(flm.yz_curve_xyz[-1], flm.yz_curve_xyz[::2][-1]):
            yz_pts.append([round(float(v), 2) for v in flm.yz_curve_xyz[-1]])
        xz_pts = [[round(float(v), 2) for v in pt] for pt in flm.xz_curve_xyz[::2]]
        if not np.allclose(flm.xz_curve_xyz[-1], flm.xz_curve_xyz[::2][-1]):
            xz_pts.append([round(float(v), 2) for v in flm.xz_curve_xyz[-1]])
        rim_pts = [[round(float(v), 2) for v in pt] for pt in flm.rim_xyz[::2]]
        films.append(
            {
                "tag": flm.short_tag,
                "name": flm.name,
                "col": flm.color_hint,
                "z": round(float(flm.z_mm), 2),
                "ca": round(float(flm.clear_aperture_mm), 2),
                "yz": yz_pts,
                "xz": xz_pts,
                "rim": rim_pts,
            }
        )

    disp = (
        [[round(float(v), 2) for v in pt] for pt in layout.display_corners_xyz]
        if layout.display_corners_xyz is not None
        else None
    )
    pk_els = [e for e in layout.elements if e.category == "pancake"]
    pk_z_range = (
        [
            round(float(min(e.front_frame.origin_mm[2] for e in pk_els)), 2),
            round(float(max(e.back_frame.origin_mm[2] for e in pk_els)), 2),
        ]
        if pk_els
        else None
    )
    cb_surf = next((s for s in system.surfaces if s.has_decenter), None)
    ir_tilt = [round(cb_surf.ade, 2), round(cb_surf.bde, 2)] if cb_surf else [0.0, 0.0]

    ep = arch.metadata.entrance_pupil
    return {
        "filename": seq_path.name,
        "title": system.title,
        "ep": {
            "pos": [round(v, 3) for v in ep.position_mm],
            "fwd": [round(v, 4) for v in ep.forward_dir],
            "right": [round(v, 4) for v in ep.right_dir],
            "up": [round(v, 4) for v in ep.up_dir],
            "mag_x": round(ep.magnification_x, 4),
            "mag_y": round(ep.magnification_y, 4),
            "oblique_deg": round(ep.oblique_angle_deg, 2),
        },
        "fwd_u": [round(float(x), 6) for x in fwd_u],
        "fwd_v": [round(float(x), 6) for x in fwd_v],
        "bwd_u": [round(float(x), 6) for x in bwd_u],
        "bwd_v": [round(float(x), 6) for x in bwd_v],
        "ri_c": [round(float(x), 5) for x in ri_c],
        "hull": hull_pts,
        "svd": {"k": arch.metadata.svd_num_components, "energy": round(arch.metadata.svd_energy_ratio * 100.0, 2)},
        "verify": {
            "psnr": ver.pattern_psnr_db,
            "glint_rms": ver.glint_rms_error_px,
            "mean_ri": round(float(np.mean(arch.dense_ri_map[arch.dense_ri_map > 0.05])), 3),
            "spot_um": round(float(np.median(arch.rms_spot_um[vm])) if arch.rms_spot_um is not None else 0.0, 1),
        },
        "cad": {
            "surfs": surfs,
            "els": els,
            "rays": rays,
            "vis_rays": vis_rays,
            "films": films,
            "disp": disp,
            "has_folded": layout.has_folded_pancake,
            "pk_z": pk_z_range,
            "pk_count": len(pk_els),
            "ir_tilt": ir_tilt,
            "ir_vtx": [round(v, 2) for v in layout.ir_cam_vertex_xyz],
            "sen_c": [round(v, 2) for v in layout.sensor_center_xyz],
        },
    }


def pack_step_for_interactive_cad(step_path: Path) -> dict | None:
    """Pack a CAD STEP (.step/.stp) model into compact JSON for the interactive 3D HTML viewer."""
    if not step_path.exists():
        return None
    from cameraview.step_loader import load_step_file

    sm = load_step_file(step_path)
    edges = []
    for e in sm.edges_xyz:
        # Subsample dense circle/spline polylines cleanly to keep HTML lightweight
        step = 2 if len(e) > 28 else 1
        pts = [[round(float(v), 2) for v in pt] for pt in e[::step]]
        if step > 1 and not np.allclose(e[-1], e[::step][-1]):
            pts.append([round(float(v), 2) for v in e[-1]])
        edges.append(pts)
    # Subsample triangles slightly if extremely dense (>1500 tris) to preserve 60fps canvas rendering
    tris_arr = sm.triangles_xyz
    if len(tris_arr) > 1500:
        idx = np.linspace(0, len(tris_arr) - 1, 1500, dtype=int)
        tris_arr = tris_arr[idx]
    tris = [
        [[round(float(v), 2) for v in pt] for pt in tri]
        for tri in tris_arr
    ]
    return {
        "name": f"{step_path.name}",
        "parts": sm.part_names,
        "faces": sm.face_count,
        "edges_n": sm.edge_count,
        "unit": sm.unit_to_mm,
        "edges": edges,
        "tris": tris,
    }


def build_interactive_html(
    pancake_seq: Path,
    baseline_seq: Path,
    sample_step: Path | None = None,
) -> str:
    payload = {
        "pancake": pack_lens_for_interactive_cad(pancake_seq),
        "baseline": pack_lens_for_interactive_cad(baseline_seq),
        "sample_step": pack_step_for_interactive_cad(sample_step) if sample_step else None,
    }
    template_path = Path(__file__).with_name("interactive_template.html")
    template = template_path.read_text(encoding="utf-8")
    return template.replace("__LENS_DATA_JSON__", json.dumps(payload, separators=(",", ":")))


def main() -> int:
    parser = argparse.ArgumentParser(description="Export interactive 3D CAD + Phase 1 simulator HTML")
    parser.add_argument("--pancake", type=Path, default=Path("samples/moohan_pancake_ir_et.seq"))
    parser.add_argument("--baseline", type=Path, default=Path("samples/ir_et_baseline_no_pancake.seq"))
    parser.add_argument("--step", type=Path, default=Path("samples/moohan_housing_holder.step"))
    parser.add_argument("--out", type=Path, default=Path("outputs/cameraview_interactive.html"))
    args = parser.parse_args()

    html = build_interactive_html(args.pancake, args.baseline, sample_step=args.step)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"Exported interactive 3D CAD + Phase 1 simulator ({len(html) // 1024} KB): {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
