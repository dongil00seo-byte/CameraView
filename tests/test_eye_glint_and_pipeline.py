"""Tests for Stage 2A (3D Eye + IR LED Corneal P1 Glints) & Stage 2B (Real-time Pipeline)."""

from pathlib import Path

import numpy as np

from cameraview.codev_extractor import characterize_lens
from cameraview.eye_model import EyeParams, default_ir_led_ring
from cameraview.optical_pipeline import PipelineOptions, RealTimeOpticalPipeline
from cameraview.schema import ExtractionTier, SensorConfig

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def test_glints_change_with_gaze_and_led_positions():
    sensor = SensorConfig(width_px=320, height_px=240, pixel_pitch_um=8.0)
    arch = characterize_lens(
        SAMPLES_DIR / "moohan_pancake_ir_et.seq",
        tier=ExtractionTier.TIER2_FULL_OPTICAL,
        field_grid=(9, 9),
        sensor=sensor,
        psf_size_px=21,
    )
    pipe = RealTimeOpticalPipeline(arch)
    leds = default_ir_led_ring(8)

    r_center = pipe.simulate_eye_frame(EyeParams(gaze_yaw_deg=0.0, gaze_pitch_deg=0.0), leds)
    r_gaze = pipe.simulate_eye_frame(EyeParams(gaze_yaw_deg=15.0, gaze_pitch_deg=-10.0), leds)

    # Glints must move when eyeball rotates (cornea center shifts around eyeball center)
    g0_c = [g.distorted_uv for g in r_center.glints if g.visible_on_cornea and g.distorted_uv is not None]
    g0_g = [g.distorted_uv for g in r_gaze.glints if g.visible_on_cornea and g.distorted_uv is not None]
    assert len(g0_c) >= 6
    assert len(g0_g) >= 4
    assert r_center.pupil_center_distorted_uv != r_gaze.pupil_center_distorted_uv

    # Disabling half the LEDs reduces visible glints
    leds_half = default_ir_led_ring(8)
    for led in leds_half[4:]:
        led.enabled = False
    r_half = pipe.simulate_eye_frame(EyeParams(), leds_half)
    assert r_half.metrics.visible_glints_ideal <= 4

    # Closing eyelid occludes corneal glints
    r_closed = pipe.simulate_eye_frame(EyeParams(eyelid_openness=0.05), leds)
    assert r_closed.metrics.visible_glints_ideal < r_center.metrics.visible_glints_ideal


def test_pancake_introduces_higher_distortion_and_lower_ir_transmission_than_baseline():
    sensor = SensorConfig(width_px=320, height_px=240, pixel_pitch_um=8.0)
    arch_base = characterize_lens(
        SAMPLES_DIR / "ir_et_baseline_no_pancake.seq",
        tier=ExtractionTier.TIER1_FAST_DISTORTION,
        field_grid=(9, 9),
        sensor=sensor,
    )
    arch_pk = characterize_lens(
        SAMPLES_DIR / "moohan_pancake_ir_et.seq",
        tier=ExtractionTier.TIER1_FAST_DISTORTION,
        field_grid=(9, 9),
        sensor=sensor,
    )
    eye = EyeParams(gaze_yaw_deg=5.0, gaze_pitch_deg=-4.0)
    leds = default_ir_led_ring(8)

    r_base = RealTimeOpticalPipeline(arch_base).simulate_eye_frame(eye, leds, PipelineOptions(enable_psf=False))
    r_pk = RealTimeOpticalPipeline(arch_pk).simulate_eye_frame(eye, leds, PipelineOptions(enable_psf=False))

    # Passing obliquely through the 3-lens polarization-folded Pancake must measurably increase Glint distortion
    # and significantly reduce IR transmission (POL + 3M RP + QWP2 + HM losses) vs no-Pancake baseline
    assert r_pk.metrics.mean_glint_shift_px > r_base.metrics.mean_glint_shift_px * 1.5
    assert r_pk.metrics.max_glint_shift_px > r_base.metrics.max_glint_shift_px * 1.4
    assert r_pk.metrics.mean_ri_transmission < r_base.metrics.mean_ri_transmission * 0.70
    assert r_pk.simulated_ir.shape == (240, 320)
    assert 0.0 <= float(np.min(r_pk.simulated_ir)) <= float(np.max(r_pk.simulated_ir)) <= 1.0


def test_chessboard_10x10_oversized_numbered_pancake_distortion():
    sensor = SensorConfig(width_px=320, height_px=240, pixel_pitch_um=8.0)
    arch_base = characterize_lens(
        SAMPLES_DIR / "ir_et_baseline_no_pancake.seq",
        tier=ExtractionTier.TIER1_FAST_DISTORTION,
        field_grid=(9, 9),
        sensor=sensor,
    )
    arch_pk = characterize_lens(
        SAMPLES_DIR / "moohan_pancake_ir_et.seq",
        tier=ExtractionTier.TIER1_FAST_DISTORTION,
        field_grid=(9, 9),
        sensor=sensor,
    )
    pipe_base = RealTimeOpticalPipeline(arch_base)
    pipe_pk = RealTimeOpticalPipeline(arch_pk)

    c_base = pipe_base.simulate_chessboard_frame(
        squares=10, board_size_mm=42.0, show_numbers=True, options=PipelineOptions(enable_psf=False)
    )
    c_pk = pipe_pk.simulate_chessboard_frame(
        squares=10, board_size_mm=42.0, show_numbers=True, options=PipelineOptions(enable_psf=False)
    )
    c_pk_nonum = pipe_pk.simulate_chessboard_frame(
        squares=10, board_size_mm=42.0, show_numbers=False, options=PipelineOptions(enable_psf=False)
    )

    assert c_pk.total_corners == 81  # 9x9 internal corners for 10x10 chessboard
    assert c_pk.corners_ideal_uv.shape == (9, 9, 2)
    assert c_pk.corners_distorted_uv.shape == (9, 9, 2)
    # Oversized 42 mm board must strictly exceed the full IR camera FOV (~31.4 x 26.2 mm)
    assert c_pk.board_size_mm >= 40.0
    assert c_pk.fov_coverage_ratio >= 0.99
    assert c_pk.visible_corners >= 35
    # Passing through polarization-folded Pancake must cause measurably larger distortion than baseline
    assert c_pk.mean_corner_shift_px > c_base.mean_corner_shift_px * 1.25
    assert c_pk.max_corner_shift_px > c_base.max_corner_shift_px * 1.3
    assert c_pk.simulated_ir.shape == (240, 320)
    # Numbers 1..100 must produce clear high-contrast strokes inside the squares
    diff_nums = float(np.mean(np.abs(c_pk.ideal_ir - c_pk_nonum.ideal_ir)))
    assert diff_nums > 0.04
