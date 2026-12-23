"""Stage 2B: Real-time GPU/CPU optical post-processing pipeline & distortion/Glint analyzer (PRD v3.0 FR-3).

Pipeline stages:
1. 2D asymmetric backward distortion warping (PSF Centroid LUT — Tier 1 & Tier 2)
2. SVD/PCA spatially-varying asymmetric PSF FFT convolution (Tier 2; toggleable for Tier 1)
3. Oblique Relative Illumination, vignetting, and Pancake IR scalar transmission
4. Detector pixel aperture blur (rect filter) + realistic IR CMOS shot/read noise & quantization
5. Real-time Glint & Pupil distortion metrics (displacement px, lost glints, pupil ellipse shift)
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.ndimage import convolve1d, map_coordinates

from .eye_model import EyeParams, GlintRecord, IrLed, RealTimeEyeRenderer, RenderedEyeScene
from .schema import CharacterizationArchive, ExtractionTier
from .svd_psf import FastSvdPsfConvolver


@dataclass
class PipelineOptions:
    """Runtime switches for the real-time optical simulator."""

    enable_psf: bool = True  # False = Tier 1 Ultra-Fast Distortion Mode
    enable_ri_vignetting: bool = True
    enable_detector_blur: bool = True
    enable_sensor_noise: bool = False
    warp_order: int = 1  # 1 = bilinear (fastest), 3 = bicubic
    exposure_gain: float = 1.0
    noise_seed: int | None = None


@dataclass
class SimulationMetrics:
    """Real-time quantitative optical degradation metrics for HUD & A/B comparison (FR-3.6)."""

    frame_time_ms: float
    fps_equiv: float
    tier_used: str
    visible_glints_ideal: int
    visible_glints_after_optics: int
    lost_glints_count: int
    mean_glint_shift_px: float
    max_glint_shift_px: float
    pupil_shift_px: float
    mean_ri_transmission: float


@dataclass
class SimulationFrameResult:
    """Complete output of a single simulated ET camera frame."""

    ideal_ir: np.ndarray  # (H, W) float32 [0, 1] pre-optics view
    simulated_ir: np.ndarray  # (H, W) float32 [0, 1] post-optics ET sensor view
    depth_map_mm: np.ndarray  # (H, W) float32
    glints: list[GlintRecord]
    pupil_center_ideal_uv: tuple[float, float] | None
    pupil_center_distorted_uv: tuple[float, float] | None
    pupil_contour_ideal_uv: np.ndarray
    pupil_contour_distorted_uv: np.ndarray
    metrics: SimulationMetrics


class RealTimeOpticalPipeline:
    """Real-time IR ET camera simulator powered by a Code V `CharacterizationArchive`."""

    def __init__(self, archive: CharacterizationArchive) -> None:
        self.archive = archive
        self.sensor = archive.metadata.sensor
        self.h = self.sensor.height_px
        self.w = self.sensor.width_px
        self.pitch_mm = self.sensor.pixel_pitch_um * 1e-3

        # Backward warp coordinates arranged for scipy.ndimage.map_coordinates: [row(v), col(u)]
        self._warp_coords = np.stack(
            [archive.backward_map_v, archive.backward_map_u], axis=0
        ).astype(np.float32)
        self._dense_ri = archive.dense_ri_map.astype(np.float32)

        # Optional SVD spatially-varying PSF convolver (available in Tier 2 archives)
        self._psf_convolver: FastSvdPsfConvolver | None = None
        if archive.svd_basis is not None and archive.svd_weights_dense is not None:
            self._psf_convolver = FastSvdPsfConvolver(
                archive.svd_basis, archive.svd_weights_dense
            )

        # Forward interpolator: ideal (u, v) -> distorted (u, v) for exact Glint & Pupil coordinate mapping
        valid = (
            archive.valid_mask
            & np.isfinite(archive.centroid_x_mm)
            & np.isfinite(archive.centroid_y_mm)
        )
        ideal_u = archive.ideal_x_mm[valid] / self.pitch_mm + (self.w - 1) * 0.5
        ideal_v = -archive.ideal_y_mm[valid] / self.pitch_mm + (self.h - 1) * 0.5
        dist_u = archive.centroid_x_mm[valid] / self.pitch_mm + (self.w - 1) * 0.5
        dist_v = -archive.centroid_y_mm[valid] / self.pitch_mm + (self.h - 1) * 0.5
        pts_ideal = np.column_stack([ideal_u, ideal_v])
        self._fwd_u = LinearNDInterpolator(pts_ideal, dist_u)
        self._fwd_v = LinearNDInterpolator(pts_ideal, dist_v)
        self._fwd_u_near = NearestNDInterpolator(pts_ideal, dist_u)
        self._fwd_v_near = NearestNDInterpolator(pts_ideal, dist_v)

        # Stage 2A real-time 3D Eye renderer aligned to this archive's Entrance Pupil
        self.eye_renderer = RealTimeEyeRenderer(archive.metadata.entrance_pupil, self.sensor)

    def map_ideal_uv_to_distorted(self, uv: np.ndarray) -> np.ndarray:
        """Map (N, 2) ideal pixel coordinates forward through the lens distortion map."""
        pts = np.asarray(uv, dtype=np.float64)
        u_out = self._fwd_u(pts)
        v_out = self._fwd_v(pts)
        nan_m = np.isnan(u_out) | np.isnan(v_out)
        if np.any(nan_m):
            u_out[nan_m] = self._fwd_u_near(pts[nan_m])
            v_out[nan_m] = self._fwd_v_near(pts[nan_m])
        return np.column_stack([u_out, v_out])

    def apply_optics(
        self,
        ideal_image: np.ndarray,
        options: PipelineOptions | None = None,
    ) -> np.ndarray:
        """Apply Stage 2B optical post-processing to a 2D ideal IR image (H, W)."""
        opts = options or PipelineOptions()
        img = np.asarray(ideal_image, dtype=np.float32)

        # 1) 2D Asymmetric Backward Distortion Remapping (FR-3.1)
        warped = map_coordinates(
            img, self._warp_coords, order=opts.warp_order, mode="constant", cval=0.0
        ).astype(np.float32)

        # 2) SVD/PCA Spatially-Varying Asymmetric PSF Convolution (FR-3.2)
        if opts.enable_psf and self._psf_convolver is not None:
            warped = self._psf_convolver.convolve(warped)

        # 3) Oblique Relative Illumination, Vignetting & Pancake IR Transmission (FR-3.3)
        if opts.enable_ri_vignetting:
            warped = warped * self._dense_ri

        # 4) Detector pixel aperture rect blur (FR-3.4, lightweight separable sub-pixel MTF)
        if opts.enable_detector_blur:
            k_det = np.array([0.125, 0.75, 0.125], dtype=np.float32)
            warped = convolve1d(warped, k_det, axis=0, mode="nearest")
            warped = convolve1d(warped, k_det, axis=1, mode="nearest")

        # Exposure gain
        out = warped * np.float32(opts.exposure_gain)

        # 5) Optional IR CMOS shot/read noise & N-bit quantization (FR-3.4)
        if opts.enable_sensor_noise:
            rng = np.random.default_rng(opts.noise_seed)
            fw = float(self.sensor.full_well_e)
            electrons = np.clip(out, 0.0, 1.5) * fw
            shot = rng.poisson(np.maximum(electrons, 0.0)).astype(np.float32)
            read = rng.normal(0.0, self.sensor.read_noise_e, size=out.shape).astype(np.float32)
            out = np.clip((shot + read) / fw, 0.0, 1.0)
            levels = float((1 << self.sensor.bit_depth) - 1)
            out = np.round(out * levels) / levels
        else:
            out = np.clip(out, 0.0, 1.0)

        return out.astype(np.float32)

    def simulate_eye_frame(
        self,
        eye: EyeParams,
        leds: list[IrLed],
        options: PipelineOptions | None = None,
    ) -> SimulationFrameResult:
        """Run complete Stage 2A (3D Eye + Glint) + Stage 2B (GPU/CPU Optics) frame simulation."""
        opts = options or PipelineOptions()
        t0 = time.perf_counter()

        scene: RenderedEyeScene = self.eye_renderer.render(eye, leds)
        sim_ir = self.apply_optics(scene.ir_image, opts)

        # Track Glint displacements & optical vignetting loss
        updated_glints: list[GlintRecord] = []
        shifts: list[float] = []
        vis_ideal = 0
        vis_after = 0
        lost_count = 0

        for g in scene.glints:
            if g.visible_on_cornea and g.ideal_uv is not None:
                vis_ideal += 1
                d_uv = self.map_ideal_uv_to_distorted(np.array([g.ideal_uv]))[0]
                du, dv = float(d_uv[0]), float(d_uv[1])
                shift = float(np.hypot(du - g.ideal_uv[0], dv - g.ideal_uv[1]))
                in_sensor = (0.0 <= du < self.w) and (0.0 <= dv < self.h)
                ri_val = (
                    float(self._dense_ri[int(round(dv)), int(round(du))])
                    if in_sensor and (0 <= int(round(dv)) < self.h) and (0 <= int(round(du)) < self.w)
                    else 0.0
                )
                lost = (not in_sensor) or (ri_val < 0.08)
                if lost:
                    lost_count += 1
                else:
                    vis_after += 1
                    shifts.append(shift)
                updated_glints.append(
                    GlintRecord(
                        led_id=g.led_id,
                        enabled=g.enabled,
                        visible_on_cornea=True,
                        cornea_point_3d_mm=g.cornea_point_3d_mm,
                        ideal_uv=g.ideal_uv,
                        distorted_uv=(du, dv),
                        shift_px=shift,
                        ri_at_glint=ri_val,
                        lost_in_optics=lost,
                    )
                )
            else:
                updated_glints.append(g)

        # Map pupil center & contour forward
        pupil_dist_center = None
        pupil_shift = 0.0
        if scene.pupil_center_ideal_uv is not None:
            p_d = self.map_ideal_uv_to_distorted(np.array([scene.pupil_center_ideal_uv]))[0]
            pupil_dist_center = (float(p_d[0]), float(p_d[1]))
            pupil_shift = float(
                np.hypot(
                    p_d[0] - scene.pupil_center_ideal_uv[0],
                    p_d[1] - scene.pupil_center_ideal_uv[1],
                )
            )
        pupil_dist_contour = self.map_ideal_uv_to_distorted(scene.pupil_contour_ideal_uv).astype(
            np.float32
        )

        elapsed_ms = (time.perf_counter() - t0) * 1e3
        tier_used = (
            ExtractionTier.TIER2_FULL_OPTICAL.value
            if (opts.enable_psf and self._psf_convolver is not None)
            else ExtractionTier.TIER1_FAST_DISTORTION.value
        )
        metrics = SimulationMetrics(
            frame_time_ms=round(elapsed_ms, 2),
            fps_equiv=round(1000.0 / max(elapsed_ms, 1e-3), 1),
            tier_used=tier_used,
            visible_glints_ideal=vis_ideal,
            visible_glints_after_optics=vis_after,
            lost_glints_count=lost_count,
            mean_glint_shift_px=round(float(np.mean(shifts)) if shifts else 0.0, 2),
            max_glint_shift_px=round(float(np.max(shifts)) if shifts else 0.0, 2),
            pupil_shift_px=round(pupil_shift, 2),
            mean_ri_transmission=round(float(np.mean(self._dense_ri[self._dense_ri > 0.05])), 3),
        )

        return SimulationFrameResult(
            ideal_ir=np.clip(scene.ir_image, 0.0, 1.0),
            simulated_ir=sim_ir,
            depth_map_mm=scene.depth_map_mm,
            glints=updated_glints,
            pupil_center_ideal_uv=scene.pupil_center_ideal_uv,
            pupil_center_distorted_uv=pupil_dist_center,
            pupil_contour_ideal_uv=scene.pupil_contour_ideal_uv,
            pupil_contour_distorted_uv=pupil_dist_contour,
            metrics=metrics,
        )

    def simulate_chessboard_frame(
        self,
        squares: int = 10,
        board_size_mm: float = 42.0,
        offset_xyz_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
        tilt_yaw_deg: float = 0.0,
        tilt_pitch_deg: float = 0.0,
        show_numbers: bool = True,
        options: PipelineOptions | None = None,
    ) -> "ChessboardFrameResult":
        """Simulate a physical NxN (default 10x10, 38mm > IR FOV) numbered chessboard at the Eye position."""
        opts = options or PipelineOptions()
        t0 = time.perf_counter()

        scene = self.eye_renderer.render_chessboard_target(
            squares=squares,
            board_size_mm=board_size_mm,
            offset_xyz_mm=offset_xyz_mm,
            tilt_yaw_deg=tilt_yaw_deg,
            tilt_pitch_deg=tilt_pitch_deg,
            show_numbers=show_numbers,
        )
        sim_ir = self.apply_optics(scene.ir_image, opts)

        n_int = squares - 1
        ideal_flat = scene.corners_ideal_uv.reshape(-1, 2)
        in_hull = np.isfinite(self._fwd_u(ideal_flat))
        dist_flat = self.map_ideal_uv_to_distorted(ideal_flat)
        dist_grid = dist_flat.reshape(n_int, n_int, 2).astype(np.float32)

        shifts = np.hypot(dist_flat[:, 0] - ideal_flat[:, 0], dist_flat[:, 1] - ideal_flat[:, 1])
        valid = np.zeros(len(dist_flat), dtype=bool)
        for i, (du, dv) in enumerate(dist_flat):
            if not in_hull[i]:
                continue
            ui, vi = int(round(du)), int(round(dv))
            if 0 <= ui < self.w and 0 <= vi < self.h and self._dense_ri[vi, ui] >= 0.08:
                valid[i] = True

        elapsed_ms = (time.perf_counter() - t0) * 1e3
        valid_shifts = shifts[valid]
        return ChessboardFrameResult(
            ideal_ir=scene.ir_image,
            simulated_ir=sim_ir,
            corners_ideal_uv=scene.corners_ideal_uv,
            corners_distorted_uv=dist_grid,
            corner_valid_mask=valid.reshape(n_int, n_int),
            squares=squares,
            board_size_mm=board_size_mm,
            visible_corners=int(np.sum(valid)),
            total_corners=int(n_int * n_int),
            mean_corner_shift_px=round(float(np.mean(valid_shifts)) if valid_shifts.size else 0.0, 2),
            max_corner_shift_px=round(float(np.max(valid_shifts)) if valid_shifts.size else 0.0, 2),
            frame_time_ms=round(elapsed_ms, 2),
            fov_coverage_ratio=round(scene.fov_coverage_ratio, 4),
        )


@dataclass
class ChessboardFrameResult:
    """Output bundle for a simulated 10x10 numbered chessboard distortion check."""

    ideal_ir: np.ndarray
    simulated_ir: np.ndarray
    corners_ideal_uv: np.ndarray  # (N-1, N-1, 2)
    corners_distorted_uv: np.ndarray  # (N-1, N-1, 2)
    corner_valid_mask: np.ndarray  # (N-1, N-1) bool
    squares: int
    board_size_mm: float
    visible_corners: int
    total_corners: int
    mean_corner_shift_px: float
    max_corner_shift_px: float
    frame_time_ms: float
    fov_coverage_ratio: float = 1.0

