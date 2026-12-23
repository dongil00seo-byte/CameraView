"""Tests for 3D XYZ mechanical & optical CAD layout extraction and drawing export."""

from pathlib import Path

import numpy as np

from cameraview.cad_layout import extract_3d_mechanical_layout, save_cad_multiview_figure
from cameraview.seq_parser import parse_seq_file

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def test_extract_3d_mechanical_layout_moohan_pancake():
    system = parse_seq_file(SAMPLES_DIR / "moohan_pancake_ir_et.seq")
    layout = extract_3d_mechanical_layout(system, wavelength_nm=850.0)

    # Polarization-folded 3-lens Pancake (L1 COP + L2 POLYCARB + L3 PMMA + thin POL film) + 3 IR camera lens elements
    pancake_els = [e for e in layout.elements if e.category == "pancake"]
    ir_els = [e for e in layout.elements if e.category == "ir_camera"]
    assert len(pancake_els) >= 3
    assert len(ir_els) == 3

    # Verify polarization-folded stack metadata: POL+HC, 3M RP, QWP2, HM 50/50, POL+QWP1 & OLEDoS display
    assert layout.has_folded_pancake is True
    assert layout.display_corners_xyz is not None
    assert layout.display_corners_xyz.shape == (4, 3)
    film_tags = {f.short_tag for f in layout.optical_films}
    assert {"POL+HC", "3M RP", "QWP2", "HM 50/50", "POL+QWP1"}.issubset(film_tags)

    # Verify global XYZ vertex of lower-edge IR camera coordinate break (X=+4.2, Y=-13.5, Z=35.0 mm)
    assert np.allclose(layout.ir_cam_vertex_xyz, (4.2, -13.5, 35.0), atol=1e-4)

    # Verify sensor sits behind the IR lens along the tilted optical axis
    sx, sy, sz = layout.sensor_center_xyz
    assert sz > 40.0
    assert sy < -13.5  # tilted downward (-Y)
    assert sx > 4.2  # tilted toward +X

    # Verify real 3D skew ray polylines, Glint bounce rays, and 3-pass folded visible rays traced cleanly
    chief_rays = [r for r in layout.ray_paths if r.group == "chief"]
    glint_rays = [r for r in layout.ray_paths if r.group == "glint"]
    vis_folded_rays = [r for r in layout.ray_paths if r.group == "vis_folded"]
    assert len(chief_rays) >= 3
    assert len(glint_rays) >= 2
    assert len(vis_folded_rays) >= 3
    for r in chief_rays:
        assert r.points_xyz.shape[1] == 3
        assert np.all(np.isfinite(r.points_xyz))
    for vr in vis_folded_rays:
        # 3-pass folded ray must reverse Z direction inside cavity (3M RP bounce back to HM, then back to Eye)
        dz = np.diff(vr.points_xyz[:, 2])
        assert np.any(dz > 1.0) and np.any(dz < -1.0)


def test_save_cad_multiview_png(tmp_path: Path):
    system = parse_seq_file(SAMPLES_DIR / "moohan_pancake_ir_et.seq")
    layout = extract_3d_mechanical_layout(system, wavelength_nm=850.0)
    out = save_cad_multiview_figure(
        layout,
        tmp_path / "moohan_cad.png",
        elev=32.0,
        azim=-25.0,
        target_xyz=(4.2, -13.5, 36.0),
        span_mm=18.0,
    )
    assert out.exists()
    assert out.stat().st_size > 20_000
