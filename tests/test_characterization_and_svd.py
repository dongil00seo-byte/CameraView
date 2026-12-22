"""Tests for Stage 1 two-tier characterization, disk caching, and SVD asymmetric PSF compression."""

from pathlib import Path

import numpy as np

from cameraview.codev_extractor import CodeVComBackend, characterize_lens
from cameraview.schema import CharacterizationArchive, ExtractionTier, SensorConfig

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def test_tier1_fast_distortion_and_cache(tmp_path: Path):
    seq_path = SAMPLES_DIR / "moohan_pancake_ir_et.seq"
    sensor = SensorConfig(width_px=320, height_px=240, pixel_pitch_um=8.0)

    arch1 = characterize_lens(
        seq_path,
        wavelength_nm=850.0,
        tier=ExtractionTier.TIER1_FAST_DISTORTION,
        field_grid=(9, 9),
        sensor=sensor,
        cache_dir=tmp_path,
    )
    assert arch1.metadata.tier == ExtractionTier.TIER1_FAST_DISTORTION.value
    assert arch1.metadata.extraction_time_sec < 15.0  # PRD §4 Tier 1 target
    assert arch1.psf_grid is None
    assert arch1.backward_map_u.shape == (240, 320)
    assert arch1.dense_ri_map.shape == (240, 320)
    assert arch1.metadata.entrance_pupil.oblique_angle_deg > 10.0

    # Verify cache hit produces identical archive
    arch_cached = characterize_lens(
        seq_path,
        wavelength_nm=850.0,
        tier=ExtractionTier.TIER1_FAST_DISTORTION,
        field_grid=(9, 9),
        sensor=sensor,
        cache_dir=tmp_path,
    )
    assert np.allclose(arch1.backward_map_u, arch_cached.backward_map_u)
    assert arch_cached.metadata.source_sha256 == arch1.metadata.source_sha256


def test_tier2_asymmetric_psf_svd_and_save_load(tmp_path: Path):
    seq_path = SAMPLES_DIR / "moohan_pancake_ir_et.seq"
    sensor = SensorConfig(width_px=320, height_px=240, pixel_pitch_um=8.0)

    arch = characterize_lens(
        seq_path,
        wavelength_nm=850.0,
        tier=ExtractionTier.TIER2_FULL_OPTICAL,
        field_grid=(9, 9),
        sensor=sensor,
        psf_size_px=25,
    )
    assert arch.psf_grid is not None
    assert arch.svd_basis is not None
    assert arch.svd_weights_dense is not None
    assert arch.zernike_coeffs is not None
    assert arch.zernike_coeffs.shape == (9, 9, 37)
    # PRD §4: SVD cumulative energy >= 99.5%
    assert arch.metadata.svd_energy_ratio >= 0.995
    assert 8 <= arch.metadata.svd_num_components <= 24

    # Save & reload archive round-trip
    out_npz, out_json = arch.save(tmp_path / "moohan_t2.npz")
    assert out_npz.exists() and out_json.exists()
    reloaded = CharacterizationArchive.load(out_npz)
    assert reloaded.metadata.lens_title == arch.metadata.lens_title
    assert np.allclose(reloaded.svd_basis, arch.svd_basis)
    assert np.allclose(reloaded.centroid_x_mm, arch.centroid_x_mm, equal_nan=True)


def test_codev_com_macro_generation(tmp_path: Path):
    seq_path = SAMPLES_DIR / "moohan_pancake_ir_et.seq"
    char_macro = CodeVComBackend.generate_characterization_macro(seq_path, tmp_path)
    assert "fma" in char_macro and "cen y" in char_macro and "ztr 37" in char_macro
    assert "psf" in char_macro and "tra" in char_macro

    ims_macro = CodeVComBackend.generate_ims_ground_truth_macro(
        seq_path, tmp_path / "in.bmp", tmp_path / "out.bmp"
    )
    assert "ims" in ims_macro and "dst y" in ims_macro and "ril y" in ims_macro
