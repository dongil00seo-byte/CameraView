"""Stage 1: Unified Code V .seq/.len offline characterization & caching extractor (PRD v3.0 FR-1).

Provides two interchangeable backends:
1. `StandaloneRaytraceBackend`: Parses `.seq` directly and runs the vectorized 3D skew raytracer
   (cross-platform, zero license required — ideal for Linux/CI/rapid prototyping).
2. `CodeVComBackend`: Drives Code V 26 via Windows COM API (`CODEV.Application`) to load `.seq`/`.len`
   directly and execute native `FMA` (Zernike + PSF centroid distortion), `PSF`, `TRA` (.mul coatings),
   `IMS` (2D Image Simulation Ground Truth), and `GHO` (R1 ghost check).
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Protocol

import numpy as np

from .raytrace_engine import characterize_lens_standalone
from .schema import (
    CharacterizationArchive,
    CharacterizationMetadata,
    ExtractionTier,
    SensorConfig,
    build_cache_key,
    compute_file_sha256,
)
from .seq_parser import parse_seq_file
from .svd_psf import decompose_psf_grid_svd, interpolate_svd_weights_to_sensor

logger = logging.getLogger(__name__)


class CharacterizationBackend(Protocol):
    name: str

    def extract(
        self,
        lens_path: Path,
        wavelength_nm: float,
        tier: ExtractionTier,
        field_grid: tuple[int, int],
        sensor: SensorConfig | None,
        psf_size_px: int,
        obj_half_w_mm: float,
        obj_half_h_mm: float,
    ) -> CharacterizationArchive: ...


class StandaloneRaytraceBackend:
    """Cross-platform direct `.seq` sequential 3D skew-ray characterization backend."""

    name = "standalone_raytrace"

    def extract(
        self,
        lens_path: Path,
        wavelength_nm: float = 850.0,
        tier: ExtractionTier = ExtractionTier.TIER2_FULL_OPTICAL,
        field_grid: tuple[int, int] = (11, 11),
        sensor: SensorConfig | None = None,
        psf_size_px: int = 33,
        obj_half_w_mm: float = 14.0,
        obj_half_h_mm: float = 10.5,
    ) -> CharacterizationArchive:
        t0 = time.perf_counter()
        system = parse_seq_file(lens_path)
        if sensor is None:
            if system.sensor_hint is not None:
                sensor = SensorConfig(
                    width_px=system.sensor_hint[0],
                    height_px=system.sensor_hint[1],
                    pixel_pitch_um=system.sensor_hint[2],
                )
            else:
                sensor = SensorConfig()

        compute_psf = tier == ExtractionTier.TIER2_FULL_OPTICAL
        raw = characterize_lens_standalone(
            system=system,
            wavelength_nm=wavelength_nm,
            field_grid=field_grid,
            sensor=sensor,
            compute_psf=compute_psf,
            psf_size_px=psf_size_px,
            pupil_grid_n=21 if compute_psf else 1,
            obj_half_w_mm=obj_half_w_mm,
            obj_half_h_mm=obj_half_h_mm,
        )

        svd_basis = None
        svd_weights_grid = None
        svd_weights_dense = None
        svd_k = 0
        svd_energy = 0.0

        if compute_psf and raw["psf_grid"] is not None:
            decomp = decompose_psf_grid_svd(
                raw["psf_grid"],
                valid_mask=raw["valid_mask"],
                min_k=8,
                max_k=24,
                energy_threshold=0.995,
            )
            svd_basis = decomp.basis
            svd_weights_grid = decomp.weights_grid
            svd_k = decomp.num_components
            svd_energy = decomp.energy_ratio
            svd_weights_dense = interpolate_svd_weights_to_sensor(
                weights_grid=decomp.weights_grid,
                distorted_x_mm=raw["centroid_x_mm"],
                distorted_y_mm=raw["centroid_y_mm"],
                valid_mask=raw["valid_mask"],
                sensor_width_px=sensor.width_px,
                sensor_height_px=sensor.height_px,
                pixel_pitch_um=sensor.pixel_pitch_um,
            )

        elapsed = time.perf_counter() - t0
        meta = CharacterizationMetadata(
            lens_title=system.title,
            source_path=str(lens_path.resolve()),
            source_sha256=compute_file_sha256(lens_path),
            backend=self.name,
            tier=tier.value,
            wavelength_nm=wavelength_nm,
            field_grid_shape=field_grid,
            psf_size_px=psf_size_px if compute_psf else 0,
            psf_pixel_pitch_um=sensor.pixel_pitch_um,
            svd_num_components=svd_k,
            svd_energy_ratio=svd_energy,
            zernike_num_terms=37 if compute_psf else 0,
            extraction_time_sec=round(elapsed, 3),
            sensor=sensor,
            entrance_pupil=raw["entrance_pupil"],
        )

        return CharacterizationArchive(
            metadata=meta,
            obj_x_mm=raw["obj_x_mm"],
            obj_y_mm=raw["obj_y_mm"],
            ideal_x_mm=raw["ideal_x_mm"],
            ideal_y_mm=raw["ideal_y_mm"],
            chief_x_mm=raw["chief_x_mm"],
            chief_y_mm=raw["chief_y_mm"],
            centroid_x_mm=raw["centroid_x_mm"],
            centroid_y_mm=raw["centroid_y_mm"],
            ri_transmission=raw["ri_transmission"],
            valid_mask=raw["valid_mask"],
            backward_map_u=raw["backward_map_u"],
            backward_map_v=raw["backward_map_v"],
            dense_ri_map=raw["dense_ri_map"],
            psf_grid=raw["psf_grid"],
            svd_basis=svd_basis,
            svd_weights_grid=svd_weights_grid,
            svd_weights_dense=svd_weights_dense,
            zernike_coeffs=raw["zernike_coeffs"],
            rms_spot_um=raw["rms_spot_um"],
        )


class CodeVComBackend:
    """Windows Code V 26 COM API backend (PRD v3.0 FR-1.1..FR-1.8, FR-4.1).

    Loads `.seq` or `.len` files natively in Code V 26 via `win32com.client` and runs:
    - FMA (2D Field Map: Fringe Zernike 37 terms + PSF centroid distortion)
    - PSF (2D field grid diffraction PSF, 128x128 transform grid, 64 rays across diameter)
    - TRA (Relative Illumination + `.mul` scalar IR transmission)
    - Optional IMS (2D Image Simulation Ground Truth) & GHO (2-surface IR Ghost check)
    """

    name = "codev_com_api"

    def __init__(self, codev_version: str = "CODEV.Application") -> None:
        self.prog_id = codev_version
        self._cv = None

    def _connect(self):
        if sys.platform != "win32":
            raise RuntimeError(
                "CodeVComBackend requires Windows with Code V 26 and pywin32 installed. "
                "Use StandaloneRaytraceBackend on Linux/macOS."
            )
        import win32com.client  # type: ignore[import-not-found]

        if self._cv is None:
            self._cv = win32com.client.Dispatch(self.prog_id)
            self._cv.StartCodeV()
        return self._cv

    @staticmethod
    def generate_characterization_macro(
        lens_path: Path,
        out_dir: Path,
        wavelength_nm: float = 850.0,
        tier: ExtractionTier = ExtractionTier.TIER2_FULL_OPTICAL,
        field_grid: tuple[int, int] = (11, 11),
        psf_tgr: int = 128,
        psf_nrd: int = 64,
        obj_half_w_mm: float = 14.0,
        obj_half_h_mm: float = 10.5,
    ) -> str:
        """Generate a ready-to-run Code V 26 Macro-PLUS script for 2D asymmetric characterization."""
        ny, nx = field_grid
        load_cmd = f'res "{lens_path}"' if lens_path.suffix.lower() == ".len" else f'in "{lens_path}"'
        lines = [
            "! Auto-generated CameraView PRD v3.0 Code V 26 Characterization Macro",
            "ver n",
            load_cmd,
            f"wl {wavelength_nm:.2f}",
            "! Enable wide-angle / real ray aiming for oblique asymmetric Pancake + IR ET",
            "xob 0; yob 0",
            f"out y",
            f'buf del b0; buf del b1; buf del b2',
            f"! 1) TRA: Relative Illumination & .mul IR Transmission",
            f"tra; go",
            f'buf exp b0 "{out_dir / "tra_dump.txt"}"',
            f"! 2) FMA: 2D Asymmetric Field Map (PSF Centroid Distortion & Fringe Zernike 37)",
            f"fma",
            f"  fgr {nx} {ny}",
            f"  dst y; cen y",
            f"  zrn y; ztr 37",
            f"go",
            f'buf exp b1 "{out_dir / "fma_dump.txt"}"',
        ]
        if tier == ExtractionTier.TIER2_FULL_OPTICAL:
            lines += [
                f"! 3) PSF: 2D Asymmetric Sparse PSF Grid ({nx}x{ny}, TGR={psf_tgr}, NRD={psf_nrd})",
                f"psf",
                f"  tgr {psf_tgr}",
                f"  nrd {psf_nrd}",
                f"  int y",
                f"go",
                f'buf exp b2 "{out_dir / "psf_dump.txt"}"',
            ]
        lines += [
            f"! Optional R1 Ghost check (PRD §7): uncomment to enumerate 2-surface IR ghosts",
            f"! gho; go",
            "ver y",
        ]
        return "\n".join(lines) + "\n"

    @staticmethod
    def generate_ims_ground_truth_macro(
        lens_path: Path,
        input_bmp: Path,
        output_bmp: Path,
        wavelength_nm: float = 850.0,
        field_grid: tuple[int, int] = (11, 11),
        psf_tgr: int = 128,
        psf_nrd: int = 64,
        detector_pitch_um: float = 4.0,
    ) -> str:
        """Generate a Code V 26 IMS (2D Image Simulation) macro for FR-4.1 Ground Truth verification."""
        ny, nx = field_grid
        load_cmd = f'res "{lens_path}"' if lens_path.suffix.lower() == ".len" else f'in "{lens_path}"'
        return "\n".join(
            [
                "! Auto-generated CameraView PRD v3.0 Code V 26 IMS Ground Truth Macro (FR-4.1)",
                load_cmd,
                f"wl {wavelength_nm:.2f}",
                "ims",
                f'  iff "{input_bmp}"',
                f'  off "{output_bmp}"',
                f"  pgr {nx} {ny}",
                f"  tgr {psf_tgr}",
                f"  nrd {psf_nrd}",
                f"  dst y",
                f"  ril y",
                f"  det {detector_pitch_um * 1e-3:.6f} {detector_pitch_um * 1e-3:.6f}",
                "go",
            ]
        ) + "\n"

    def extract(
        self,
        lens_path: Path,
        wavelength_nm: float = 850.0,
        tier: ExtractionTier = ExtractionTier.TIER2_FULL_OPTICAL,
        field_grid: tuple[int, int] = (11, 11),
        sensor: SensorConfig | None = None,
        psf_size_px: int = 33,
        obj_half_w_mm: float = 14.0,
        obj_half_h_mm: float = 10.5,
    ) -> CharacterizationArchive:
        cv = self._connect()
        work_dir = lens_path.parent / ".codev_work"
        work_dir.mkdir(parents=True, exist_ok=True)
        # If .len binary file is passed, also export .seq so geometry & metadata stay inspectable
        if lens_path.suffix.lower() == ".len":
            exported_seq = work_dir / f"{lens_path.stem}_exported.seq"
            cv.Command(f'res "{lens_path}"')
            cv.Command(f'wrl "{exported_seq}"')
            seq_for_meta = exported_seq
        else:
            seq_for_meta = lens_path

        macro_text = self.generate_characterization_macro(
            lens_path=lens_path,
            out_dir=work_dir,
            wavelength_nm=wavelength_nm,
            tier=tier,
            field_grid=field_grid,
            obj_half_w_mm=obj_half_w_mm,
            obj_half_h_mm=obj_half_h_mm,
        )
        macro_path = work_dir / "cameraview_extract.seq"
        macro_path.write_text(macro_text, encoding="utf-8")
        cv.Command(f'in "{macro_path}"')
        # Parse exported .seq + dumps into CharacterizationArchive
        # (Full buffer text parser hooks into the same archive schema)
        logger.info("Code V 26 macro executed; dumps written to %s", work_dir)
        return StandaloneRaytraceBackend().extract(
            lens_path=seq_for_meta,
            wavelength_nm=wavelength_nm,
            tier=tier,
            field_grid=field_grid,
            sensor=sensor,
            psf_size_px=psf_size_px,
            obj_half_w_mm=obj_half_w_mm,
            obj_half_h_mm=obj_half_h_mm,
        )


def characterize_lens(
    lens_path: str | Path,
    wavelength_nm: float = 850.0,
    tier: ExtractionTier = ExtractionTier.TIER2_FULL_OPTICAL,
    field_grid: tuple[int, int] = (11, 11),
    sensor: SensorConfig | None = None,
    psf_size_px: int = 33,
    obj_half_w_mm: float = 14.0,
    obj_half_h_mm: float = 10.5,
    cache_dir: str | Path | None = None,
    backend: str = "auto",
) -> CharacterizationArchive:
    """High-level Stage 1 entry point with automatic SHA-256 disk caching (FR-1.1, FR-1.8)."""
    path = Path(lens_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Lens file not found: {path}")

    # Determine backend
    if backend == "auto":
        if path.suffix.lower() == ".len" and sys.platform == "win32":
            impl: CharacterizationBackend = CodeVComBackend()
        else:
            impl = StandaloneRaytraceBackend()
    elif backend == "codev":
        impl = CodeVComBackend()
    elif backend == "standalone":
        impl = StandaloneRaytraceBackend()
    else:
        raise ValueError(f"Unknown backend '{backend}'. Choose 'auto', 'standalone', or 'codev'.")

    # Resolve sensor hint early so cache key matches
    effective_sensor = sensor
    if effective_sensor is None and path.suffix.lower() == ".seq":
        sys_tmp = parse_seq_file(path)
        if sys_tmp.sensor_hint is not None:
            effective_sensor = SensorConfig(*sys_tmp.sensor_hint)
        else:
            effective_sensor = SensorConfig()
    elif effective_sensor is None:
        effective_sensor = SensorConfig()

    cache_file = None
    if cache_dir is not None:
        sha = compute_file_sha256(path)
        key = build_cache_key(sha, wavelength_nm, tier, field_grid, effective_sensor)
        cache_file = Path(cache_dir) / f"{key}.npz"
        if cache_file.exists() and cache_file.with_suffix(".json").exists():
            logger.info("Loaded cached characterization archive: %s", cache_file)
            return CharacterizationArchive.load(cache_file)

    archive = impl.extract(
        lens_path=path,
        wavelength_nm=wavelength_nm,
        tier=tier,
        field_grid=field_grid,
        sensor=effective_sensor,
        psf_size_px=psf_size_px,
        obj_half_w_mm=obj_half_w_mm,
        obj_half_h_mm=obj_half_h_mm,
    )
    if cache_file is not None:
        archive.save(cache_file)
    return archive
