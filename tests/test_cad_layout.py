"""Tests for 3D XYZ mechanical & optical CAD layout extraction and drawing export."""

from pathlib import Path

import numpy as np

from cameraview.cad_layout import extract_3d_mechanical_layout, save_cad_multiview_figure
from cameraview.seq_parser import parse_seq_file

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def test_extract_3d_mechanical_layout_moohan_pancake():
    system = parse_seq_file(SAMPLES_DIR / "moohan_pancake_ir_et.seq")
    layout = extract_3d_mechanical_layout(system, wavelength_nm=850.0)

    # 2 Pancake elements + 3 IR camera lens elements = 5 solid lens elements
    pancake_els = [e for e in layout.elements if e.category == "pancake"]
    ir_els = [e for e in layout.elements if e.category == "ir_camera"]
    assert len(pancake_els) == 2
    assert len(ir_els) == 3

    # Verify global XYZ vertex of IR camera coordinate break matches .seq (X=+3.8, Y=-10.5, Z=35.0 mm)
    assert np.allclose(layout.ir_cam_vertex_xyz, (3.8, -10.5, 35.0), atol=1e-4)

    # Verify sensor sits behind the IR lens along the tilted optical axis
    sx, sy, sz = layout.sensor_center_xyz
    assert sz > 40.0
    assert sy < -10.5  # tilted downward (-Y)
    assert sx > 3.8  # tilted toward +X

    # Verify real 3D skew ray polylines & Glint bounce rays traced cleanly
    chief_rays = [r for r in layout.ray_paths if r.group == "chief"]
    glint_rays = [r for r in layout.ray_paths if r.group == "glint"]
    assert len(chief_rays) >= 3
    assert len(glint_rays) >= 2
    for r in chief_rays:
        assert r.points_xyz.shape[1] == 3
        assert np.all(np.isfinite(r.points_xyz))


def test_save_cad_multiview_png(tmp_path: Path):
    system = parse_seq_file(SAMPLES_DIR / "moohan_pancake_ir_et.seq")
    layout = extract_3d_mechanical_layout(system, wavelength_nm=850.0)
    out = save_cad_multiview_figure(
        layout,
        tmp_path / "moohan_cad.png",
        elev=32.0,
        azim=-25.0,
        target_xyz=(4.0, -11.0, 36.0),
        span_mm=18.0,
    )
    assert out.exists()
    assert out.stat().st_size > 20_000
