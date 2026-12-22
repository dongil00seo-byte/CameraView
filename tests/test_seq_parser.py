"""Unit tests for Code V .seq parser (FR-1.1)."""

from pathlib import Path

import pytest

from cameraview.seq_parser import parse_seq_file, parse_seq_text

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def test_parse_moohan_pancake_seq():
    seq_path = SAMPLES_DIR / "moohan_pancake_ir_et.seq"
    system = parse_seq_file(seq_path)

    assert "Pancake" in system.title
    assert 850.0 in system.wavelengths_nm
    assert system.sensor_hint == (640, 480, 4.0)
    assert len(system.surfaces) >= 13

    # Verify stop surface exists
    stop_idx = system.stop_index
    assert system.surfaces[stop_idx].is_stop
    assert system.surfaces[stop_idx].clear_aperture == pytest.approx(0.65)

    # Verify 6-DOF oblique camera coordinate break parsed properly
    coord_breaks = [s for s in system.surfaces if s.has_decenter]
    assert len(coord_breaks) == 1
    cb = coord_breaks[0]
    assert cb.xde == pytest.approx(3.8)
    assert cb.yde == pytest.approx(-10.5)
    assert cb.ade == pytest.approx(16.7)
    assert cb.bde == pytest.approx(6.2)

    # Verify Pancake aspheric surfaces & .mul IR transmission coatings
    aspheres = [s for s in system.surfaces if s.is_asphere]
    assert len(aspheres) == 2
    assert aspheres[0].conic == pytest.approx(-0.40)
    assert aspheres[0].asphere_coeffs[0] == pytest.approx(2.8e-6)

    hm = [s for s in system.surfaces if "HALF_MIRROR" in s.label][0]
    assert system.surface_ir_transmission(hm, 850.0) == pytest.approx(0.88)
    assert system.refractive_index("PMMA", 850.0) == pytest.approx(1.4838, abs=1e-4)
    assert system.refractive_index("POLYCARB", 850.0) == pytest.approx(1.5695, abs=1e-4)


def test_parse_inline_numeric_glass_and_dar():
    seq = """
    TITLE 'Inline Test'
    DIM M
    WL 850.0
    SO INF 20.0 AIR
    S 50.0 2.0 1.5200
      DAR
      XDE 1.5
      ADE 5.0
      CIR 10.0
    S INF 1.0 AIR
      STO
      CIR 2.0
    SI INF 0.0 AIR
    """
    sys = parse_seq_text(seq)
    assert sys.surfaces[1].decenter_type == "DAR"
    assert sys.surfaces[1].xde == pytest.approx(1.5)
    assert sys.refractive_index(sys.surfaces[1].glass, 850.0) == pytest.approx(1.52)
    assert sys.stop_index == 2
