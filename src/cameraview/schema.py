"""Intermediate characterization archive schema (.npz + .json) and cache helpers (PRD v3.0 FR-1.8)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np


class ExtractionTier(str, Enum):
    """Two-tier offline characterization mode (PRD v3.0 §2.1)."""

    TIER1_FAST_DISTORTION = "tier1_fast_distortion"
    TIER2_FULL_OPTICAL = "tier2_full_optical"


@dataclass
class SensorConfig:
    """IR Eye-Tracking image sensor specification."""

    width_px: int = 640
    height_px: int = 480
    pixel_pitch_um: float = 4.0  # 640*4um = 2.56mm, 480*4um = 1.92mm
    bit_depth: int = 10
    read_noise_e: float = 2.5
    full_well_e: float = 12000.0

    @property
    def width_mm(self) -> float:
        return self.width_px * self.pixel_pitch_um * 1e-3

    @property
    def height_mm(self) -> float:
        return self.height_px * self.pixel_pitch_um * 1e-3


@dataclass
class EntrancePupilPose:
    """Effective entrance pupil pose in Object (Eye) 3D coordinates (PRD v3.0 FR-1.7, FR-2.5)."""

    position_mm: tuple[float, float, float]  # (x, y, z) in Eye frame
    forward_dir: tuple[float, float, float]  # unit vector looking toward sensor (+Z optical direction)
    up_dir: tuple[float, float, float]  # unit vector matching sensor +Y
    right_dir: tuple[float, float, float]  # unit vector matching sensor +X
    object_plane_z_mm: float = 0.0
    object_half_width_mm: float = 14.0
    object_half_height_mm: float = 10.5
    efl_approx_mm: float = 3.8
    magnification_x: float = -0.1
    magnification_y: float = -0.1
    oblique_angle_deg: float = 0.0


@dataclass
class CharacterizationMetadata:
    """Serializable metadata accompanying the .npz optical characterization archive."""

    schema_version: str = "3.0"
    lens_title: str = ""
    source_path: str = ""
    source_sha256: str = ""
    backend: str = "standalone_raytrace"  # "codev_com_api" or "standalone_raytrace"
    tier: str = ExtractionTier.TIER2_FULL_OPTICAL.value
    wavelength_nm: float = 850.0
    field_grid_shape: tuple[int, int] = (11, 11)  # (ny, nx)
    psf_size_px: int = 33
    psf_pixel_pitch_um: float = 4.0
    svd_num_components: int = 12
    svd_energy_ratio: float = 0.0
    zernike_num_terms: int = 37
    extraction_time_sec: float = 0.0
    sensor: SensorConfig = field(default_factory=SensorConfig)
    entrance_pupil: EntrancePupilPose = field(
        default_factory=lambda: EntrancePupilPose(
            position_mm=(0.0, 0.0, 35.0),
            forward_dir=(0.0, 0.0, 1.0),
            up_dir=(0.0, 1.0, 0.0),
            right_dir=(1.0, 0.0, 0.0),
        )
    )
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CharacterizationMetadata":
        d = dict(data)
        d["sensor"] = SensorConfig(**d["sensor"])
        ep = dict(d["entrance_pupil"])
        ep["position_mm"] = tuple(ep["position_mm"])
        ep["forward_dir"] = tuple(ep["forward_dir"])
        ep["up_dir"] = tuple(ep["up_dir"])
        ep["right_dir"] = tuple(ep["right_dir"])
        d["entrance_pupil"] = EntrancePupilPose(**ep)
        d["field_grid_shape"] = tuple(d["field_grid_shape"])
        return cls(**d)


@dataclass
class CharacterizationArchive:
    """Complete offline optical characterization data consumed by the real-time GPU/CPU pipeline.

    All 2D field grids have shape (ny, nx) covering the full asymmetric 2D field.
    Coordinate convention:
        - Object field coordinates (obj_x_mm, obj_y_mm): mm on the reference Eye object plane.
        - Image coordinates (img_x_mm, img_y_mm): mm on the IR sensor plane (centered at 0,0).
        - Ideal pinhole reference (ideal_x_mm, ideal_y_mm): undistorted rectilinear projection
          aligned to the oblique entrance pupil pose.
    """

    metadata: CharacterizationMetadata
    # 2D object field coordinates (ny, nx) in mm
    obj_x_mm: np.ndarray
    obj_y_mm: np.ndarray
    # Ideal undistorted sensor coordinates (ny, nx) in mm (pinhole aligned to entrance pupil)
    ideal_x_mm: np.ndarray
    ideal_y_mm: np.ndarray
    # Chief ray landing coordinates (ny, nx) in mm
    chief_x_mm: np.ndarray
    chief_y_mm: np.ndarray
    # PSF centroid landing coordinates (ny, nx) in mm (FR-1.3 default distortion definition)
    centroid_x_mm: np.ndarray
    centroid_y_mm: np.ndarray
    # Relative illumination * IR scalar transmission * vignetting (ny, nx), in [0, 1]
    ri_transmission: np.ndarray
    # Valid ray mask (ny, nx) bool
    valid_mask: np.ndarray
    # Precomputed dense backward warp maps at sensor resolution (H, W) -> ideal pixel (u, v)
    backward_map_u: np.ndarray
    backward_map_v: np.ndarray
    # Dense RI/transmission map at sensor resolution (H, W)
    dense_ri_map: np.ndarray
    # Optional Tier 2 arrays
    psf_grid: np.ndarray | None = None  # (ny, nx, Kpsf, Kpsf) normalized per field
    svd_basis: np.ndarray | None = None  # (K, Kpsf, Kpsf)
    svd_weights_grid: np.ndarray | None = None  # (K, ny, nx)
    svd_weights_dense: np.ndarray | None = None  # (K, H, W)
    zernike_coeffs: np.ndarray | None = None  # (ny, nx, Nz) in waves
    rms_spot_um: np.ndarray | None = None  # (ny, nx) geometric RMS spot radius in um

    def save(self, archive_path: str | Path) -> tuple[Path, Path]:
        """Serialize to `<stem>.npz` and `<stem>.json` (PRD v3.0 FR-1.8)."""
        npz_path = Path(archive_path)
        if npz_path.suffix != ".npz":
            npz_path = npz_path.with_suffix(".npz")
        json_path = npz_path.with_suffix(".json")
        npz_path.parent.mkdir(parents=True, exist_ok=True)

        arrays: dict[str, np.ndarray] = {
            "obj_x_mm": self.obj_x_mm.astype(np.float32),
            "obj_y_mm": self.obj_y_mm.astype(np.float32),
            "ideal_x_mm": self.ideal_x_mm.astype(np.float32),
            "ideal_y_mm": self.ideal_y_mm.astype(np.float32),
            "chief_x_mm": self.chief_x_mm.astype(np.float32),
            "chief_y_mm": self.chief_y_mm.astype(np.float32),
            "centroid_x_mm": self.centroid_x_mm.astype(np.float32),
            "centroid_y_mm": self.centroid_y_mm.astype(np.float32),
            "ri_transmission": self.ri_transmission.astype(np.float32),
            "valid_mask": self.valid_mask.astype(np.bool_),
            "backward_map_u": self.backward_map_u.astype(np.float32),
            "backward_map_v": self.backward_map_v.astype(np.float32),
            "dense_ri_map": self.dense_ri_map.astype(np.float32),
        }
        optional_fields = [
            "psf_grid",
            "svd_basis",
            "svd_weights_grid",
            "svd_weights_dense",
            "zernike_coeffs",
            "rms_spot_um",
        ]
        for name in optional_fields:
            val = getattr(self, name)
            if val is not None:
                arrays[name] = val.astype(np.float32)

        np.savez_compressed(npz_path, **arrays)
        json_path.write_text(json.dumps(self.metadata.to_dict(), indent=2), encoding="utf-8")
        return npz_path, json_path

    @classmethod
    def load(cls, archive_path: str | Path) -> "CharacterizationArchive":
        """Load characterization archive from `.npz` + `.json`."""
        npz_path = Path(archive_path)
        if npz_path.suffix != ".npz":
            npz_path = npz_path.with_suffix(".npz")
        json_path = npz_path.with_suffix(".json")
        metadata = CharacterizationMetadata.from_dict(
            json.loads(json_path.read_text(encoding="utf-8"))
        )
        with np.load(npz_path) as data:
            def _opt(key: str) -> np.ndarray | None:
                return data[key] if key in data else None

            return cls(
                metadata=metadata,
                obj_x_mm=data["obj_x_mm"],
                obj_y_mm=data["obj_y_mm"],
                ideal_x_mm=data["ideal_x_mm"],
                ideal_y_mm=data["ideal_y_mm"],
                chief_x_mm=data["chief_x_mm"],
                chief_y_mm=data["chief_y_mm"],
                centroid_x_mm=data["centroid_x_mm"],
                centroid_y_mm=data["centroid_y_mm"],
                ri_transmission=data["ri_transmission"],
                valid_mask=data["valid_mask"],
                backward_map_u=data["backward_map_u"],
                backward_map_v=data["backward_map_v"],
                dense_ri_map=data["dense_ri_map"],
                psf_grid=_opt("psf_grid"),
                svd_basis=_opt("svd_basis"),
                svd_weights_grid=_opt("svd_weights_grid"),
                svd_weights_dense=_opt("svd_weights_dense"),
                zernike_coeffs=_opt("zernike_coeffs"),
                rms_spot_um=_opt("rms_spot_um"),
            )


def compute_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest for cache invalidation (FR-1.1, FR-1.8)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_cache_key(
    seq_sha256: str,
    wavelength_nm: float,
    tier: ExtractionTier,
    field_grid: tuple[int, int],
    sensor: SensorConfig,
) -> str:
    """Deterministic cache filename key for an offline characterization run."""
    payload = (
        f"{seq_sha256[:16]}_{wavelength_nm:.1f}nm_{tier.value}_"
        f"{field_grid[0]}x{field_grid[1]}_{sensor.width_px}x{sensor.height_px}_"
        f"{sensor.pixel_pitch_um:.2f}um"
    )
    return payload
