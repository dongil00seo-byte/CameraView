"""FR-4 Quantitative Verification tests (PRD v3.0 §4 pass criteria)."""

from pathlib import Path

from cameraview.codev_extractor import characterize_lens
from cameraview.eye_model import EyeParams, default_ir_led_ring
from cameraview.schema import ExtractionTier
from cameraview.seq_parser import parse_seq_file
from cameraview.verifier import run_full_verification

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def test_moohan_pancake_passes_prd_v3_verification_targets():
    seq_path = SAMPLES_DIR / "moohan_pancake_ir_et.seq"
    system = parse_seq_file(seq_path)
    arch = characterize_lens(
        seq_path,
        wavelength_nm=850.0,
        tier=ExtractionTier.TIER2_FULL_OPTICAL,
        field_grid=(11, 11),
    )
    report = run_full_verification(
        system,
        arch,
        EyeParams(gaze_yaw_deg=6.0, gaze_pitch_deg=-4.0),
        default_ir_led_ring(8),
    )

    assert report.passed_svd_energy, f"SVD energy below 99.5%: {report.svd_energy_ratio}"
    assert report.passed_psnr_40db, f"2D pattern PSNR below 40 dB: {report.pattern_psnr_db}"
    assert report.passed_glint_subpixel, f"Glint RMS error > 0.5 px: {report.glint_rms_error_px}"
    assert report.glints_checked >= 6
    assert report.pattern_ssim >= 0.99
