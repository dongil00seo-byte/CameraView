"""Unit & integration tests for ISO 10303-21 CAD STEP (.step/.stp) import, 6-DOF alignment, and ray clearance."""

from pathlib import Path

import numpy as np
import pytest

from cameraview.cad_layout import extract_3d_mechanical_layout, save_cad_multiview_figure
from cameraview.seq_parser import parse_seq_file
from cameraview.step_loader import (
    check_step_ray_clearance,
    load_step_file,
    parse_step_text,
    transform_step_model,
)

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def test_load_sample_moohan_housing_step_and_clearance(tmp_path: Path):
    step_path = SAMPLES_DIR / "moohan_housing_holder.step"
    assert step_path.exists()

    model = load_step_file(step_path)
    assert model.face_count == 54
    assert model.edge_count == 180
    assert model.triangles_xyz.ndim == 3 and model.triangles_xyz.shape[1:] == (3, 3)
    assert len(model.triangles_xyz) >= 600
    assert model.unit_to_mm == pytest.approx(1.0)

    # Bounding box spans Pancake barrel (R=30.2 mm, Z=12.2..45.1 mm)
    lo, hi = model.bbox_min_xyz, model.bbox_max_xyz
    assert lo[0] == pytest.approx(-30.2, abs=0.2)
    assert hi[0] == pytest.approx(30.2, abs=0.2)
    assert lo[2] == pytest.approx(12.2, abs=0.2)
    assert hi[2] > 44.0

    # Optical clearance check: nominal housing clears all IR + Glint + VIS 3-pass rays
    system = parse_seq_file(SAMPLES_DIR / "moohan_pancake_ir_et.seq")
    layout = extract_3d_mechanical_layout(system, wavelength_nm=850.0, step_models=[model])
    assert len(layout.step_models) == 1
    rep_clear = check_step_ray_clearance(model, layout.ray_paths)
    assert rep_clear.rays_checked >= 20
    assert rep_clear.rays_clipped == 0

    # Shifting housing sideways into the optical axis must trigger mechanical ray-clipping detection
    shifted = transform_step_model(model, offset_xyz_mm=(28.0, 0.0, 0.0))
    rep_clipped = check_step_ray_clearance(shifted, layout.ray_paths)
    assert rep_clipped.rays_clipped > 0

    # 4-view CAD PNG export with STEP overlay succeeds cleanly
    out_png = save_cad_multiview_figure(layout, tmp_path / "cad_with_step.png")
    assert out_png.exists() and out_png.stat().st_size > 25_000


def test_step_6dof_transform_and_unit_conversion_and_compound_bspline():
    # Minimal STEP snippet in INCHES containing a compound rational B-spline edge + line
    step_inch = """
    ISO-10303-21;
    HEADER;
    FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
    ENDSEC;
    DATA;
    #1 = ( CONVERSION_BASED_UNIT('INCH',#2) LENGTH_UNIT() NAMED_UNIT(#3) );
    #10 = CARTESIAN_POINT('',(0.0, 0.0, 0.0));
    #11 = CARTESIAN_POINT('',(0.5, 0.5, 0.0));
    #12 = CARTESIAN_POINT('',(1.0, 0.0, 0.0));
    #13 = VERTEX_POINT('',#10);
    #14 = VERTEX_POINT('',#12);
    #15 = ( BOUNDED_CURVE() B_SPLINE_CURVE(2,(#10,#11,#12),.UNSPECIFIED.,.F.,.F.)
            B_SPLINE_CURVE_WITH_KNOTS((3,3),(0.0,1.0),.UNSPECIFIED.)
            RATIONAL_B_SPLINE_CURVE((1.0,1.0,1.0)) );
    #16 = EDGE_CURVE('',#13,#14,#15,.T.);
    ENDSEC;
    END-ISO-10303-21;
    """
    m = parse_step_text(step_inch, name="inch_spline")
    assert m.unit_to_mm == pytest.approx(25.4)
    assert m.edge_count == 1
    e0 = m.edges_xyz[0]
    assert np.allclose(e0[0], [0.0, 0.0, 0.0], atol=1e-4)
    assert np.allclose(e0[-1], [25.4, 0.0, 0.0], atol=1e-4)
    # Midpoint of quadratic Bezier (0,0)-(12.7,12.7)-(25.4,0) is at (12.7, 6.35, 0)
    mid = e0[len(e0) // 2]
    assert mid[1] > 5.0

    # Apply 6-DOF transform: 90 deg rotation about Z + translate (10, -5, 20) + scale 0.5
    m2 = transform_step_model(m, offset_xyz_mm=(10.0, -5.0, 20.0), rot_xyz_deg=(0.0, 0.0, 90.0), scale=0.5)
    assert np.allclose(m2.edges_xyz[0][0], [10.0, -5.0, 20.0], atol=1e-4)
    # (25.4, 0, 0) * 0.5 -> (12.7, 0, 0) -> rotZ(90) -> (0, 12.7, 0) -> +(10, -5, 20) = (10, 7.7, 20)
    assert np.allclose(m2.edges_xyz[0][-1], [10.0, 7.7, 20.0], atol=1e-4)
