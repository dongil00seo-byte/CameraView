"""3D XYZ mechanical & optical CAD geometry extractor and engineering multiview plotter.

Computes exact global Eye-frame (X, Y, Z in mm) 3D geometry directly from any Code V `.seq`
prescription:
- Surface local-to-world 6-DOF frames (handling DEC new-axis & DAR decenter-and-return)
- Lens element 3D meshes/profiles (front sag + back sag + outer mechanical rim at CIR)
- Aperture stop diaphragm ring & tilted IR CMOS sensor rectangle
- Real 3D skew ray polylines traced through every optical surface in global XYZ
- 3D Eye + 3D IR LED array + corneal P1 Glint reflection bounce paths
- 4-view engineering CAD figure (3D Isometric, Y-Z Side, X-Z Top, X-Y Front)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .eye_model import EyeParams, IrLed, default_ir_led_ring, solve_corneal_p1_glint
from .raytrace_engine import (
    _rotation_matrix_deg,
    _surface_sag_and_grad,
    aim_rays_to_stop,
    estimate_entrance_pupil_pose,
    trace_rays,
)
from .schema import SensorConfig
from .seq_parser import LensSystem, Surface
from .step_loader import StepModel3D


@dataclass
class SurfaceFrame3D:
    """Global XYZ coordinate frame for an optical surface in the Eye coordinate system."""

    index: int
    label: str
    kind: str
    origin_mm: tuple[float, float, float]
    rot_local_to_world: np.ndarray  # (3, 3)
    radius_mm: float
    thickness_mm: float
    glass: str
    clear_aperture_mm: float
    is_stop: bool
    is_asphere: bool
    coating: str
    xde: float
    yde: float
    zde: float
    ade: float
    bde: float
    cde: float


@dataclass
class LensElement3D:
    """Solid glass/polymer optical element bounded by front and back surfaces."""

    name: str
    front_index: int
    back_index: int
    glass: str
    category: str  # "pancake" or "ir_camera"
    front_frame: SurfaceFrame3D
    back_frame: SurfaceFrame3D
    clear_aperture_mm: float
    # Sampled 3D rings & meridian cross-sections in global XYZ (mm)
    yz_outline_xyz: np.ndarray  # (M, 3) closed 2D meridian profile in local Y-Z transformed to world
    xz_outline_xyz: np.ndarray  # (M, 3) closed 2D meridian profile in local X-Z transformed to world
    front_rim_xyz: np.ndarray  # (N_ring, 3)
    back_rim_xyz: np.ndarray  # (N_ring, 3)
    front_grid_xyz: np.ndarray  # (Nr, Nt, 3)
    back_grid_xyz: np.ndarray  # (Nr, Nt, 3)


@dataclass
class OpticalFilm3D:
    """Thin polarization or beam-splitting optical film layer on a Pancake surface or Display."""

    name: str
    short_tag: str  # e.g., "POL", "3M RP", "QWP", "HM", "QWP1+POL"
    surface_index: int  # -1 for virtual display-side films not in IR sequential path
    z_mm: float
    clear_aperture_mm: float
    color_hint: str
    yz_curve_xyz: np.ndarray  # (N, 3)
    xz_curve_xyz: np.ndarray  # (N, 3)
    rim_xyz: np.ndarray  # (N_ring, 3)


@dataclass
class RayPath3D:
    """Real traced 3D ray polyline in global XYZ coordinates (mm)."""

    label: str
    group: str  # "chief", "marginal", "glint", "vis_folded"
    points_xyz: np.ndarray  # (N_pts, 3)
    color_hint: str = "#38bdf8"


@dataclass
class MechanicalLayout3D:
    """Complete 3D mechanical/optical CAD representation of the Pancake + IR ET system."""

    lens_title: str
    wavelength_nm: float
    surface_frames: list[SurfaceFrame3D]
    elements: list[LensElement3D]
    stop_ring_xyz: np.ndarray  # (N, 3)
    sensor_corners_xyz: np.ndarray  # (4, 3)
    sensor_center_xyz: tuple[float, float, float]
    pancake_axis_xyz: np.ndarray  # (2, 3)
    ir_cam_axis_xyz: np.ndarray  # (2, 3)
    ray_paths: list[RayPath3D]
    eye_center_xyz: tuple[float, float, float]
    cornea_center_xyz: tuple[float, float, float]
    eye_radius_mm: float
    cornea_radius_mm: float
    led_positions_xyz: list[tuple[float, float, float]] = field(default_factory=list)
    oblique_angle_deg: float = 0.0
    ir_cam_vertex_xyz: tuple[float, float, float] = (0.0, 0.0, 35.0)
    optical_films: list[OpticalFilm3D] = field(default_factory=list)
    display_corners_xyz: np.ndarray | None = None  # (4, 3) OLEDoS panel when folded pancake present
    has_folded_pancake: bool = False
    step_models: list[StepModel3D] = field(default_factory=list)


def compute_surface_frames(system: LensSystem) -> list[SurfaceFrame3D]:
    """Compute exact global 3D origin and local->world rotation for every surface in a .seq system."""
    frames: list[SurfaceFrame3D] = []
    pos = np.zeros(3, dtype=np.float64)
    rot = np.eye(3, dtype=np.float64)  # local -> world

    for idx, surf in enumerate(system.surfaces):
        if idx > 0:
            prev_thi = system.surfaces[idx - 1].thickness
            pos = pos + rot @ np.array([0.0, 0.0, prev_thi], dtype=np.float64)

        surf_pos = pos.copy()
        surf_rot = rot.copy()
        r_mat = None
        dec_vec = None

        if surf.has_decenter:
            dec_vec = np.array([surf.xde, surf.yde, surf.zde], dtype=np.float64)
            r_mat = _rotation_matrix_deg(surf.ade, surf.bde, surf.cde)
            surf_pos = surf_pos + surf_rot @ dec_vec
            surf_rot = surf_rot @ r_mat

        ca = surf.clear_aperture if surf.clear_aperture is not None else (
            14.0 if surf.kind == "SO" else (1.6 if surf.kind == "SI" else 2.5)
        )
        frames.append(
            SurfaceFrame3D(
                index=idx,
                label=surf.label or f"S{idx}",
                kind=surf.kind,
                origin_mm=(float(surf_pos[0]), float(surf_pos[1]), float(surf_pos[2])),
                rot_local_to_world=surf_rot.copy(),
                radius_mm=surf.radius,
                thickness_mm=surf.thickness,
                glass=surf.glass,
                clear_aperture_mm=float(ca),
                is_stop=surf.is_stop,
                is_asphere=surf.is_asphere,
                coating=surf.coating,
                xde=surf.xde,
                yde=surf.yde,
                zde=surf.zde,
                ade=surf.ade,
                bde=surf.bde,
                cde=surf.cde,
            )
        )

        # Persist new coordinate frame unless DAR (Decenter and Return)
        if surf.has_decenter and surf.decenter_type != "DAR":
            pos = surf_pos
            rot = surf_rot

    return frames


def _local_to_world(frame: SurfaceFrame3D, pts_local: np.ndarray) -> np.ndarray:
    """Transform (..., 3) local surface points into global Eye XYZ coordinates."""
    origin = np.array(frame.origin_mm, dtype=np.float64)
    return pts_local @ frame.rot_local_to_world.T + origin


def _sample_surface_meridian(
    surf: Surface, frame: SurfaceFrame3D, ca: float, axis: str = "y", n_pts: int = 33
) -> np.ndarray:
    """Sample a 1D curved meridian profile (either Y-Z or X-Z) in global XYZ."""
    s = np.linspace(-ca, ca, n_pts)
    if axis == "y":
        x, y = np.zeros_like(s), s
    else:
        x, y = s, np.zeros_like(s)
    z, _, _, _ = _surface_sag_and_grad(surf, x, y)
    pts_local = np.column_stack([x, y, z])
    return _local_to_world(frame, pts_local)


def _sample_surface_ring_and_grid(
    surf: Surface, frame: SurfaceFrame3D, ca: float, n_ring: int = 48, n_rad: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Sample outer circular rim (n_ring, 3) and polar surface grid (n_rad, n_ring, 3) in world XYZ."""
    thetas = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)
    rs = np.linspace(0.0, ca, n_rad)
    rr, tt = np.meshgrid(rs, thetas, indexing="ij")
    x = rr * np.cos(tt)
    y = rr * np.sin(tt)
    z, _, _, _ = _surface_sag_and_grad(surf, x.ravel(), y.ravel())
    pts_local = np.stack([x.ravel(), y.ravel(), z], axis=1).reshape(n_rad, n_ring, 3)
    grid_world = _local_to_world(frame, pts_local)
    rim_world = grid_world[-1]
    return rim_world, grid_world


def trace_3d_ray_polylines(
    system: LensSystem,
    frames: list[SurfaceFrame3D],
    origins: np.ndarray,
    directions: np.ndarray,
    wavelength_nm: float,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Trace N rays and record exact global XYZ intersection vertices at every surface."""
    p = np.asarray(origins, dtype=np.float64).copy()
    d = np.asarray(directions, dtype=np.float64).copy()
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-15)

    n_rays = len(p)
    valid = np.ones(n_rays, dtype=bool)
    n_surf = len(system.surfaces)
    # World coordinates per ray per surface: (N_rays, N_surf, 3)
    verts_world = np.full((n_rays, n_surf, 3), np.nan, dtype=np.float64)
    verts_world[:, 0, :] = _local_to_world(frames[0], p)

    n_curr = system.refractive_index(system.surfaces[0].glass, wavelength_nm)
    z_step = system.surfaces[0].thickness

    for idx in range(1, n_surf):
        surf = system.surfaces[idx]
        p[:, 2] -= z_step

        r_mat = None
        dec_vec = None
        if surf.has_decenter:
            dec_vec = np.array([surf.xde, surf.yde, surf.zde], dtype=np.float64)
            r_mat = _rotation_matrix_deg(surf.ade, surf.bde, surf.cde)
            p = (p - dec_vec) @ r_mat
            d = d @ r_mat

        dz_safe = np.where(np.abs(d[:, 2]) > 1e-12, d[:, 2], 1e-12)
        t = -p[:, 2] / dz_safe
        if abs(surf.curvature) >= 1e-12 or surf.is_asphere:
            for _ in range(7):
                xi = p[:, 0] + t * d[:, 0]
                yi = p[:, 1] + t * d[:, 1]
                zi = p[:, 2] + t * d[:, 2]
                sag, dz_dx, dz_dy, ok = _surface_sag_and_grad(surf, xi, yi)
                f_val = zi - sag
                df = d[:, 2] - dz_dx * d[:, 0] - dz_dy * d[:, 1]
                dt = f_val / np.where(np.abs(df) > 1e-12, df, 1e-12)
                t = np.where(ok & valid, t - dt, t)
                valid &= ok

        p = p + t[:, None] * d
        if surf.clear_aperture is not None:
            valid &= (p[:, 0] ** 2 + p[:, 1] ** 2) <= (surf.clear_aperture ** 2 + 1e-6)

        verts_world[:, idx, :] = _local_to_world(frames[idx], p)

        n_next = system.refractive_index(surf.glass, wavelength_nm)
        if idx < n_surf - 1 and abs(n_next - n_curr) > 1e-6:
            _, dz_dx, dz_dy, ok = _surface_sag_and_grad(surf, p[:, 0], p[:, 1])
            valid &= ok
            normal = np.stack([-dz_dx, -dz_dy, np.ones_like(dz_dx)], axis=1)
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-15)
            cos_i = np.sum(d * normal, axis=1)
            normal = np.where((cos_i < 0.0)[:, None], -normal, normal)
            cos_i = np.abs(cos_i)
            eta = n_curr / n_next
            sin2_t = (eta * eta) * np.maximum(0.0, 1.0 - cos_i * cos_i)
            valid &= sin2_t < (1.0 - 1e-9)
            cos_t = np.sqrt(np.maximum(0.0, 1.0 - sin2_t))
            d_new = eta * d + (cos_t - eta * cos_i)[:, None] * normal
            d_new /= np.maximum(np.linalg.norm(d_new, axis=1, keepdims=True), 1e-15)
            d = np.where(valid[:, None], d_new, d)

        if surf.has_decenter and surf.decenter_type == "DAR" and r_mat is not None and dec_vec is not None:
            p = p @ r_mat.T + dec_vec
            d = d @ r_mat.T

        n_curr = n_next
        z_step = surf.thickness

    polylines: list[np.ndarray] = []
    for r_i in range(n_rays):
        pts = verts_world[r_i]
        polylines.append(pts[np.all(np.isfinite(pts), axis=1)])
    return polylines, valid


def extract_3d_mechanical_layout(
    system: LensSystem,
    wavelength_nm: float = 850.0,
    sensor: SensorConfig | None = None,
    eye: EyeParams | None = None,
    leds: list[IrLed] | None = None,
    step_models: list[StepModel3D] | None = None,
) -> MechanicalLayout3D:
    """Build complete 3D mechanical/optical CAD layout in global Eye XYZ coordinates."""
    if sensor is None:
        sensor = SensorConfig(*system.sensor_hint) if system.sensor_hint is not None else SensorConfig()
    if eye is None:
        eye = EyeParams(gaze_yaw_deg=8.0, gaze_pitch_deg=-5.0)
    if leds is None:
        leds = default_ir_led_ring(8)

    frames = compute_surface_frames(system)

    # Identify glass/polymer lens elements (surface i with glass != AIR paired with surface i+1)
    elements: list[LensElement3D] = []
    dec_idx = next((f.index for f in frames if abs(f.xde) > 1e-6 or abs(f.yde) > 1e-6 or abs(f.ade) > 1e-6), len(frames))

    for i in range(1, len(system.surfaces) - 1):
        s_front = system.surfaces[i]
        n_mat = system.refractive_index(s_front.glass, wavelength_nm)
        if abs(n_mat - 1.0) > 1e-4:
            s_back = system.surfaces[i + 1]
            f_front = frames[i]
            f_back = frames[i + 1]
            ca = max(f_front.clear_aperture_mm, f_back.clear_aperture_mm)
            for s_chk in (s_front, s_back):
                if not math.isinf(s_chk.radius) and abs(s_chk.radius) > 1e-6 and not s_chk.is_asphere:
                    ca = min(ca, 0.88 * abs(s_chk.radius))
            cat = "pancake" if i < dec_idx else "ir_camera"

            yz_f = _sample_surface_meridian(s_front, f_front, ca, axis="y")
            yz_b = _sample_surface_meridian(s_back, f_back, ca, axis="y")
            yz_closed = np.vstack([yz_f, yz_b[::-1], yz_f[0:1]])

            xz_f = _sample_surface_meridian(s_front, f_front, ca, axis="x")
            xz_b = _sample_surface_meridian(s_back, f_back, ca, axis="x")
            xz_closed = np.vstack([xz_f, xz_b[::-1], xz_f[0:1]])

            f_rim, f_grid = _sample_surface_ring_and_grid(s_front, f_front, ca)
            b_rim, b_grid = _sample_surface_ring_and_grid(s_back, f_back, ca)

            elements.append(
                LensElement3D(
                    name=f"{s_front.label or f'L{i}'} ({s_front.glass})",
                    front_index=i,
                    back_index=i + 1,
                    glass=s_front.glass,
                    category=cat,
                    front_frame=f_front,
                    back_frame=f_back,
                    clear_aperture_mm=ca,
                    yz_outline_xyz=yz_closed,
                    xz_outline_xyz=xz_closed,
                    front_rim_xyz=f_rim,
                    back_rim_xyz=b_rim,
                    front_grid_xyz=f_grid,
                    back_grid_xyz=b_grid,
                )
            )

    # Stop ring & IR CMOS sensor 3D geometry
    stop_frame = frames[system.stop_index]
    th = np.linspace(0.0, 2.0 * math.pi, 49)
    r_stop = stop_frame.clear_aperture_mm
    stop_ring_xyz = _local_to_world(
        stop_frame, np.column_stack([r_stop * np.cos(th), r_stop * np.sin(th), np.zeros_like(th)])
    )

    sensor_frame = frames[-1]
    hw, hh = sensor.width_mm * 0.5, sensor.height_mm * 0.5
    s_corners_local = np.array(
        [[-hw, -hh, 0.0], [hw, -hh, 0.0], [hw, hh, 0.0], [-hw, hh, 0.0]], dtype=np.float64
    )
    sensor_corners_xyz = _local_to_world(sensor_frame, s_corners_local)

    # Optical axes: Pancake/Display axis (Z=0..40 along +Z) & Oblique IR Camera axis
    pancake_axis_xyz = np.array([[0.0, 0.0, -15.0], [0.0, 0.0, 38.0]], dtype=np.float64)
    if dec_idx < len(frames):
        cam_break = frames[dec_idx]
        cam_origin = np.array(cam_break.origin_mm, dtype=np.float64)
        cam_z = cam_break.rot_local_to_world[:, 2]
        # Extend backward toward Eye and forward past sensor
        ir_cam_axis_xyz = np.vstack([cam_origin - 38.0 * cam_z, cam_origin + 14.0 * cam_z])
        ir_cam_vertex = cam_break.origin_mm
    else:
        ir_cam_axis_xyz = pancake_axis_xyz.copy()
        ir_cam_vertex = frames[system.stop_index].origin_mm

    # Trace real 3D skew ray fans from Eye across asymmetric fields (Center, Top, Bottom, Left, Right)
    field_specs = [
        ("Center (0, 0)", (0.0, 0.0), "#38bdf8"),
        ("Upper (+Y)", (0.0, 9.0), "#22c55e"),
        ("Lower (-Y)", (0.0, -9.0), "#f59e0b"),
        ("Right (+X)", (11.0, 0.0), "#a855f7"),
        ("Left (-X)", (-11.0, 0.0), "#ec4899"),
    ]
    stop_targets_fan = np.array(
        [[0.0, 0.0], [0.0, 0.85 * r_stop], [0.0, -0.85 * r_stop], [0.85 * r_stop, 0.0], [-0.85 * r_stop, 0.0]],
        dtype=np.float64,
    )
    obj_list = []
    tgt_list = []
    meta_list = []
    for label, (ox, oy), col in field_specs:
        for k, tgt in enumerate(stop_targets_fan):
            obj_list.append([ox, oy, 0.0])
            tgt_list.append(tgt)
            meta_list.append((label, "chief" if k == 0 else "marginal", col))

    obj_arr = np.array(obj_list, dtype=np.float64)
    tgt_arr = np.array(tgt_list, dtype=np.float64)
    dirs, aim_ok = aim_rays_to_stop(system, obj_arr, tgt_arr, wavelength_nm, max_iters=8)
    polylines, valid = trace_3d_ray_polylines(system, frames, obj_arr, dirs, wavelength_nm)

    ray_paths: list[RayPath3D] = []
    for i, pts in enumerate(polylines):
        if aim_ok[i] and valid[i] and len(pts) >= 2:
            label, grp, col = meta_list[i]
            ray_paths.append(RayPath3D(label=label, group=grp, points_xyz=pts, color_hint=col))

    # 3D Eye geometry + Corneal P1 Glint bounce rays (LED -> Cornea -> Pancake -> IR Sensor)
    ep = estimate_entrance_pupil_pose(system, wavelength_nm, 14.0, 10.5)
    yaw, pitch = math.radians(eye.gaze_yaw_deg), math.radians(eye.gaze_pitch_deg)
    gaze = np.array(
        [math.cos(pitch) * math.sin(yaw), math.sin(pitch), math.cos(pitch) * math.cos(yaw)],
        dtype=np.float64,
    )
    apex_d = eye.cornea_center_offset_mm + eye.cornea_radius_mm
    eye_center = np.array([eye.eyebox_x_mm, eye.eyebox_y_mm, eye.eyebox_z_mm - apex_d], dtype=np.float64)
    cornea_center = eye_center + eye.cornea_center_offset_mm * gaze
    ep_pos = np.array(ep.position_mm, dtype=np.float64)

    for led in leds[:4]:  # Include 4 representative LED bounce rays for CAD clarity
        if not led.enabled:
            continue
        l_pos = np.array(led.position_mm, dtype=np.float64)
        vis, p_g = solve_corneal_p1_glint(
            l_pos, ep_pos, cornea_center, eye.cornea_radius_mm, gaze, eye.limbus_radius_mm, eye_center, eye.eyelid_openness
        )
        if vis and p_g is not None:
            # Project glint point along ray to Surface 0 and trace through optics
            t0 = -ep_pos[2] / (p_g[2] - ep_pos[2])
            p_s0 = ep_pos + t0 * (p_g - ep_pos)
            g_dir, g_ok = aim_rays_to_stop(system, p_s0[None, :], np.zeros((1, 2)), wavelength_nm)
            g_poly, g_val = trace_3d_ray_polylines(system, frames, p_s0[None, :], g_dir, wavelength_nm)
            if g_ok[0] and g_val[0] and len(g_poly[0]) >= 2:
                # Full physical Glint path: IR LED -> Cornea reflection point -> Pancake -> IR Camera -> Sensor
                full_pts = np.vstack([l_pos[None, :], p_g[None, :], g_poly[0][1:]])
                ray_paths.append(
                    RayPath3D(
                        label=f"Glint LED{led.led_id}",
                        group="glint",
                        points_xyz=full_pts,
                        color_hint="#ef4444",
                    )
                )

    # Polarization-folded Pancake optical films (POL, 3M RP, QWP, Half-Mirror, OLEDoS Display)
    # and real 3-pass visible folded display ray tracing (Samsung US2026/0267157 + 3M US11,927,783)
    optical_films: list[OpticalFilm3D] = []
    display_corners_xyz: np.ndarray | None = None
    has_folded_pancake = False

    pk_indices = [i for i in range(1, dec_idx) if system.surfaces[i].label.upper().startswith("PANCAKE")]
    rp_idx: int | None = None
    hm_idx: int | None = None
    for idx in pk_indices:
        lbl = system.surfaces[idx].label.upper()
        coat = system.surfaces[idx].coating.upper()
        surf = system.surfaces[idx]
        frm = frames[idx]
        ca_f = frm.clear_aperture_mm

        def _add_film(name: str, tag: str, color: str) -> None:
            yz_c = _sample_surface_meridian(surf, frm, ca_f, axis="y", n_pts=33)
            xz_c = _sample_surface_meridian(surf, frm, ca_f, axis="x", n_pts=33)
            rim_c, _ = _sample_surface_ring_and_grid(surf, frm, ca_f, n_ring=48, n_rad=2)
            optical_films.append(
                OpticalFilm3D(
                    name=name,
                    short_tag=tag,
                    surface_index=idx,
                    z_mm=float(frm.origin_mm[2]),
                    clear_aperture_mm=float(ca_f),
                    color_hint=color,
                    yz_curve_xyz=yz_c,
                    xz_curve_xyz=xz_c,
                    rim_xyz=rim_c,
                )
            )

        if "HARD_POL" in lbl or "POL_CLEANUP" in coat:
            _add_film("Hard Coat + Cleanup Linear POL", "POL+HC", "#f472b6")
        if "3MRP" in lbl or "_RP" in lbl or "RP_" in coat or "3M_RP" in coat:
            rp_idx = idx
            _add_film("3M Reflective Polarizer (3M RP / APF)", "3M RP", "#22d3ee")
        if "QWP" in lbl or "QWP" in coat:
            _add_film("Quarter-Wave Plate (QWP2, 45°)", "QWP2", "#a78bfa")
        if "HALF_MIRROR" in lbl or "HM_" in coat:
            hm_idx = idx
            _add_film("50/50 Curved Half-Mirror (BS)", "HM 50/50", "#facc15")

    if rp_idx is not None and hm_idx is not None and pk_indices:
        has_folded_pancake = True
        last_pk_idx = pk_indices[-1]
        first_pk_idx = pk_indices[0]
        z_disp = float(frames[last_pk_idx].origin_mm[2]) + 4.7  # ~31.5 mm OLEDoS conjugate
        disp_half = 11.0  # 22x22 mm (~1.2" OLEDoS active panel), clears oblique IR cam at Y=-13.5mm
        display_corners_xyz = np.array(
            [
                [-disp_half, -disp_half, z_disp],
                [disp_half, -disp_half, z_disp],
                [disp_half, disp_half, z_disp],
                [-disp_half, disp_half, z_disp],
            ],
            dtype=np.float64,
        )
        # Virtual display-side polarization films (POL_DISP + QWP1 at Z = z_disp - 0.5mm)
        z_qwp1 = z_disp - 0.55
        s_grid = np.linspace(-disp_half, disp_half, 17)
        th_d = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
        optical_films.append(
            OpticalFilm3D(
                name="Display POL + QWP1 (Lin-X -> LHC)",
                short_tag="POL+QWP1",
                surface_index=-1,
                z_mm=z_qwp1,
                clear_aperture_mm=disp_half,
                color_hint="#c084fc",
                yz_curve_xyz=np.column_stack([np.zeros_like(s_grid), s_grid, np.full_like(s_grid, z_qwp1)]),
                xz_curve_xyz=np.column_stack([s_grid, np.zeros_like(s_grid), np.full_like(s_grid, z_qwp1)]),
                rim_xyz=np.column_stack([disp_half * np.cos(th_d), disp_half * np.sin(th_d), np.full_like(th_d, z_qwp1)]),
            )
        )

        # Trace real 3-pass polarization-folded visible rays (550nm):
        # Pass 1 (-Z): Display -> L3 -> HM(T) -> L2 -> L1 -> 3M_RP [Bounce 1: Reflect +Z]
        # Pass 2 (+Z): 3M_RP -> L1 -> L2 -> HM [Bounce 2: Curved Concave Reflect -Z]
        # Pass 3 (-Z): HM -> L2 -> L1 -> 3M_RP(T) -> POL/HC -> Eye (Z=0)
        vis_rays = _trace_visible_folded_pancake_rays(
            system=system,
            frames=frames,
            first_pk_idx=first_pk_idx,
            last_pk_idx=last_pk_idx,
            rp_idx=rp_idx,
            hm_idx=hm_idx,
            z_disp=z_disp,
            wavelength_nm=550.0,
        )
        ray_paths.extend(vis_rays)

    return MechanicalLayout3D(
        lens_title=system.title,
        wavelength_nm=wavelength_nm,
        surface_frames=frames,
        elements=elements,
        stop_ring_xyz=stop_ring_xyz,
        sensor_corners_xyz=sensor_corners_xyz,
        sensor_center_xyz=sensor_frame.origin_mm,
        pancake_axis_xyz=pancake_axis_xyz,
        ir_cam_axis_xyz=ir_cam_axis_xyz,
        ray_paths=ray_paths,
        eye_center_xyz=(float(eye_center[0]), float(eye_center[1]), float(eye_center[2])),
        cornea_center_xyz=(float(cornea_center[0]), float(cornea_center[1]), float(cornea_center[2])),
        eye_radius_mm=eye.eyeball_radius_mm,
        cornea_radius_mm=eye.cornea_radius_mm,
        led_positions_xyz=[led.position_mm for led in leds if led.enabled],
        oblique_angle_deg=ep.oblique_angle_deg,
        ir_cam_vertex_xyz=ir_cam_vertex,
        optical_films=optical_films,
        display_corners_xyz=display_corners_xyz,
        has_folded_pancake=has_folded_pancake,
        step_models=list(step_models) if step_models else [],
    )


def _intersect_and_interact_axial_surface(
    p: np.ndarray,
    d: np.ndarray,
    surf: Surface,
    z_surf: float,
    n_in: float,
    n_out: float,
    reflect: bool = False,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Intersect a single 3D ray with a rotationally centered Pancake surface at z_surf and refract/reflect."""
    p_loc = np.array([p[0], p[1], p[2] - z_surf], dtype=np.float64)
    if abs(d[2]) < 1e-9:
        return p, d, False
    t = -p_loc[2] / d[2]
    for _ in range(8):
        xi = np.array([p_loc[0] + t * d[0]])
        yi = np.array([p_loc[1] + t * d[1]])
        zi = p_loc[2] + t * d[2]
        sag, gx, gy, ok = _surface_sag_and_grad(surf, xi, yi)
        if not ok[0]:
            return p, d, False
        f_val = zi - float(sag[0])
        df = d[2] - float(gx[0]) * d[0] - float(gy[0]) * d[1]
        if abs(df) < 1e-12:
            return p, d, False
        t -= f_val / df

    p_hit_loc = p_loc + t * d
    if surf.clear_aperture is not None and (p_hit_loc[0] ** 2 + p_hit_loc[1] ** 2) > (surf.clear_aperture ** 2 + 1e-3):
        return p, d, False
    p_hit = np.array([p_hit_loc[0], p_hit_loc[1], p_hit_loc[2] + z_surf], dtype=np.float64)

    _, gx, gy, ok = _surface_sag_and_grad(surf, np.array([p_hit_loc[0]]), np.array([p_hit_loc[1]]))
    if not ok[0]:
        return p_hit, d, False
    nrm = np.array([-float(gx[0]), -float(gy[0]), 1.0], dtype=np.float64)
    nrm /= max(float(np.linalg.norm(nrm)), 1e-15)
    cos_i = float(np.dot(d, nrm))
    if cos_i < 0.0:
        nrm = -nrm
        cos_i = -cos_i

    if reflect:
        d_new = d - 2.0 * float(np.dot(d, nrm)) * nrm
        d_new /= max(float(np.linalg.norm(d_new)), 1e-15)
        return p_hit, d_new, True

    if abs(n_out - n_in) > 1e-6:
        eta = n_in / n_out
        sin2_t = eta * eta * max(0.0, 1.0 - cos_i * cos_i)
        if sin2_t >= 1.0 - 1e-9:
            return p_hit, d, False
        cos_t = math.sqrt(max(0.0, 1.0 - sin2_t))
        d_new = eta * d + (cos_t - eta * cos_i) * nrm
        d_new /= max(float(np.linalg.norm(d_new)), 1e-15)
        return p_hit, d_new, True
    return p_hit, d, True


def _trace_visible_folded_pancake_rays(
    system: LensSystem,
    frames: list[SurfaceFrame3D],
    first_pk_idx: int,
    last_pk_idx: int,
    rp_idx: int,
    hm_idx: int,
    z_disp: float,
    wavelength_nm: float = 550.0,
) -> list[RayPath3D]:
    """Trace exact 3-pass polarization-folded visible display rays from OLEDoS to Eye."""
    s_eye = min(rp_idx, hm_idx)
    s_disp = max(rp_idx, hm_idx)
    if s_eye == s_disp:
        return []

    # Approximate visible refractive index at 550nm from NIR catalog
    def _n_after(idx: int) -> float:
        gla = system.surfaces[idx].glass
        n850 = system.refractive_index(gla, 850.0)
        return n850 if abs(n850 - 1.0) < 1e-4 else (n850 + 0.012)

    def _n_before(idx: int) -> float:
        return _n_after(idx - 1) if idx > 0 else 1.0

    # 3 Y-Z meridian fields + 2 X-Z fields so 3-pass zigzag is clearly visible in 3D, Side & Top views
    vis_launches = [
        ("VIS Folded +Y", (0.0, 7.0), (0.0, 0.08, -1.0), "#2dd4bf"),
        ("VIS Folded Center", (0.0, 2.0), (0.0, 0.02, -1.0), "#34d399"),
        ("VIS Folded -Y", (0.0, -5.5), (0.0, -0.06, -1.0), "#2dd4bf"),
        ("VIS Folded +X", (6.5, 0.0), (0.07, 0.0, -1.0), "#38bdf8"),
        ("VIS Folded -X", (-6.5, 0.0), (-0.07, 0.0, -1.0), "#38bdf8"),
    ]

    paths: list[RayPath3D] = []
    for label, (x0, y0), d_init, col in vis_launches:
        p = np.array([x0, y0, z_disp], dtype=np.float64)
        d = np.array(d_init, dtype=np.float64)
        d /= max(float(np.linalg.norm(d)), 1e-15)
        pts = [p.copy()]
        ok_all = True

        # Pass 1 (-Z): Display -> last_pk_idx ... down to s_eye (Bounce 1: Reflect at 3M RP!)
        for idx in range(last_pk_idx, s_eye - 1, -1):
            is_bounce1 = idx == s_eye
            n_in = _n_after(idx)
            n_out = _n_before(idx)
            p, d, ok = _intersect_and_interact_axial_surface(
                p, d, system.surfaces[idx], frames[idx].origin_mm[2], n_in, n_out, reflect=is_bounce1
            )
            if not ok:
                ok_all = False
                break
            pts.append(p.copy())

        if not ok_all:
            continue

        # Pass 2 (+Z): s_eye+1 ... up to s_disp (Bounce 2: Curved Half-Mirror Reflect!)
        for idx in range(s_eye + 1, s_disp + 1):
            is_bounce2 = idx == s_disp
            n_in = _n_before(idx)
            n_out = _n_after(idx)
            p, d, ok = _intersect_and_interact_axial_surface(
                p, d, system.surfaces[idx], frames[idx].origin_mm[2], n_in, n_out, reflect=is_bounce2
            )
            if not ok:
                ok_all = False
                break
            pts.append(p.copy())

        if not ok_all:
            continue

        # Pass 3 (-Z): s_disp-1 ... down to first_pk_idx (Transmits 3M RP + POL + HC -> Eye!)
        for idx in range(s_disp - 1, first_pk_idx - 1, -1):
            n_in = _n_after(idx)
            n_out = _n_before(idx)
            p, d, ok = _intersect_and_interact_axial_surface(
                p, d, system.surfaces[idx], frames[idx].origin_mm[2], n_in, n_out, reflect=False
            )
            if not ok:
                ok_all = False
                break
            pts.append(p.copy())

        if ok_all and d[2] < -1e-6:
            # Propagate final transmitted visible ray to Eye plane Z = 0
            t_eye = (0.0 - p[2]) / d[2]
            if t_eye > 0.0:
                pts.append(p + t_eye * d)
            paths.append(
                RayPath3D(
                    label=label,
                    group="vis_folded",
                    points_xyz=np.asarray(pts, dtype=np.float64),
                    color_hint=col,
                )
            )

    return paths


def save_cad_multiview_figure(
    layout: MechanicalLayout3D,
    out_path: str | Path,
    elev: float = 18.0,
    azim: float = -58.0,
    target_xyz: tuple[float, float, float] | None = None,
    span_mm: float = 35.0,
) -> Path:
    """Render a 4-view mechanical CAD engineering drawing (3D Iso, Y-Z Side, X-Z Top, X-Y Front)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    step_note = (
        f" | STEP: {', '.join(sm.name for sm in layout.step_models)}"
        if layout.step_models
        else ""
    )
    fig = plt.figure(figsize=(15, 11), dpi=145)
    fig.patch.set_facecolor("#0b1117")
    fig.suptitle(
        f"3D Mechanical & Optical CAD Layout — {layout.lens_title}{step_note}\n"
        f"Oblique IR Camera: {layout.oblique_angle_deg:.1f}° | Break Vertex XYZ=({layout.ir_cam_vertex_xyz[0]:.1f}, "
        f"{layout.ir_cam_vertex_xyz[1]:.1f}, {layout.ir_cam_vertex_xyz[2]:.1f}) mm | Sensor XYZ=({layout.sensor_center_xyz[0]:.1f}, "
        f"{layout.sensor_center_xyz[1]:.1f}, {layout.sensor_center_xyz[2]:.1f}) mm",
        color="#f1f5f9",
        fontsize=11,
        fontweight="bold",
    )

    # 1) 3D Isometric CAD View
    ax3d = fig.add_subplot(2, 2, 1, projection="3d")
    ax3d.set_facecolor("#0f172a")
    ax3d.set_title(
        f"1. 3D Isometric CAD View (elev={elev:.0f}°, azim={azim:.0f}°, mm)",
        color="#e2e8f0",
        fontsize=10,
        pad=8,
    )

    # Imported CAD STEP mechanical housing/brackets (shaded translucent mesh + crisp B-Rep edges)
    for sm in layout.step_models:
        if sm.triangles_xyz.size > 0:
            step_tris = [
                [(p[2], p[0], p[1]) for p in tri]
                for tri in sm.triangles_xyz
            ]
            step_poly = Poly3DCollection(
                step_tris,
                facecolors=sm.color_hint,
                edgecolors="none",
                alpha=min(0.28, sm.opacity),
            )
            ax3d.add_collection3d(step_poly)
        for edge in sm.edges_xyz:
            ax3d.plot(edge[:, 2], edge[:, 0], edge[:, 1], color=sm.color_hint, lw=0.75, alpha=0.82)

    # Eyeball & Cornea wireframe spheres
    u_s, v_s = np.mgrid[0 : 2 * np.pi : 24j, 0 : np.pi : 14j]
    ex, ey, ez = layout.eye_center_xyz
    ax3d.plot_wireframe(
        ez + layout.eye_radius_mm * np.cos(u_s) * np.sin(v_s),
        ex + layout.eye_radius_mm * np.sin(u_s) * np.sin(v_s),
        ey + layout.eye_radius_mm * np.cos(v_s),
        color="#64748b",
        alpha=0.22,
        lw=0.6,
    )
    cx, cy, cz = layout.cornea_center_xyz
    ax3d.plot_wireframe(
        cz + layout.cornea_radius_mm * np.cos(u_s) * np.sin(v_s),
        cx + layout.cornea_radius_mm * np.sin(u_s) * np.sin(v_s),
        cy + layout.cornea_radius_mm * np.cos(v_s),
        color="#38bdf8",
        alpha=0.30,
        lw=0.6,
    )

    # Plot optical elements in 3D (mapped to Matplotlib axes: X_plot=Z_opt, Y_plot=X_opt, Z_plot=Y_opt so optical Z runs horizontally!)
    for el in layout.elements:
        col = "#38bdf8" if el.category == "pancake" else "#fbbf24"
        alpha = 0.22 if el.category == "pancake" else 0.35
        for grid in (el.front_grid_xyz, el.back_grid_xyz):
            ax3d.plot_surface(
                grid[:, :, 2], grid[:, :, 0], grid[:, :, 1], color=col, alpha=alpha, linewidth=0, shade=True
            )
        for rim in (el.front_rim_xyz, el.back_rim_xyz):
            r_c = np.vstack([rim, rim[0:1]])
            ax3d.plot(r_c[:, 2], r_c[:, 0], r_c[:, 1], color=col, lw=1.1, alpha=0.85)
        # Mechanical outer barrel ribs
        for k in range(0, len(el.front_rim_xyz), max(1, len(el.front_rim_xyz) // 8)):
            p0, p1 = el.front_rim_xyz[k], el.back_rim_xyz[k]
            ax3d.plot([p0[2], p1[2]], [p0[0], p1[0]], [p0[1], p1[1]], color=col, lw=0.7, alpha=0.55)

    # Polarization films & OLEDoS microdisplay in 3D
    for film in layout.optical_films:
        r_f = np.vstack([film.rim_xyz, film.rim_xyz[0:1]])
        ax3d.plot(r_f[:, 2], r_f[:, 0], r_f[:, 1], color=film.color_hint, lw=1.6, alpha=0.92)
    if layout.display_corners_xyz is not None:
        dc = layout.display_corners_xyz
        disp_poly = Poly3DCollection(
            [[(p[2], p[0], p[1]) for p in dc]],
            facecolors="#6366f1",
            edgecolors="#a5b4fc",
            alpha=0.55,
            lw=1.5,
        )
        ax3d.add_collection3d(disp_poly)

    # Stop ring & IR CMOS sensor
    sr = layout.stop_ring_xyz
    ax3d.plot(sr[:, 2], sr[:, 0], sr[:, 1], color="#f43f5e", lw=2.0, label="IR Stop")
    sc = layout.sensor_corners_xyz
    poly = Poly3DCollection(
        [[(p[2], p[0], p[1]) for p in sc]], facecolors="#10b981", edgecolors="#34d399", alpha=0.75, lw=1.5
    )
    ax3d.add_collection3d(poly)

    # Optical axes
    pa = layout.pancake_axis_xyz
    ia = layout.ir_cam_axis_xyz
    ax3d.plot(pa[:, 2], pa[:, 0], pa[:, 1], "--", color="#94a3b8", lw=1.0, label="Pancake Axis (+Z)")
    ax3d.plot(ia[:, 2], ia[:, 0], ia[:, 1], "-.", color="#f59e0b", lw=1.2, label="Oblique IR Axis")

    # IR LEDs
    if layout.led_positions_xyz:
        lp = np.array(layout.led_positions_xyz)
        ax3d.scatter(lp[:, 2], lp[:, 0], lp[:, 1], c="#ef4444", s=26, marker="^", label="IR LEDs (850nm)")

    # 3D Ray paths (IR skew rays + Glints + 3-pass folded visible rays)
    for rp in layout.ray_paths:
        pts = rp.points_xyz
        if rp.group == "vis_folded":
            ax3d.plot(pts[:, 2], pts[:, 0], pts[:, 1], color=rp.color_hint, lw=1.35, ls="-", alpha=0.9)
        else:
            lw = 1.2 if rp.group == "glint" else (0.95 if rp.group == "chief" else 0.45)
            ls = ":" if rp.group == "glint" else "-"
            ax3d.plot(pts[:, 2], pts[:, 0], pts[:, 1], color=rp.color_hint, lw=lw, ls=ls, alpha=0.82)

    ax3d.set_xlabel("Z (Optical Axis, mm)", color="#cbd5e1", fontsize=8)
    ax3d.set_ylabel("X (Horizontal, mm)", color="#cbd5e1", fontsize=8)
    ax3d.set_zlabel("Y (Vertical, mm)", color="#cbd5e1", fontsize=8)
    if target_xyz is not None:
        tx, ty, tz = target_xyz
        ax3d.set_xlim(tz - span_mm, tz + span_mm)
        ax3d.set_ylim(tx - span_mm, tx + span_mm)
        ax3d.set_zlim(ty - span_mm, ty + span_mm)
    else:
        ax3d.set_xlim(-22, 48)
        ax3d.set_ylim(-32, 32)
        ax3d.set_zlim(-32, 32)
    ax3d.view_init(elev=elev, azim=azim)
    ax3d.tick_params(colors="#94a3b8", labelsize=7)

    # Helper for 2D orthographic engineering projections
    def _draw_ortho(ax, title: str, xi: int, yi: int, xlabel: str, ylabel: str, xlim, ylim, annotate_films: bool = False):
        from matplotlib.collections import LineCollection

        ax.set_facecolor("#0f172a")
        ax.set_title(title, color="#e2e8f0", fontsize=10)
        ax.grid(True, color="#1e293b", lw=0.6, ls="--")
        ax.axhline(0, color="#334155", lw=0.7)
        ax.axvline(0, color="#334155", lw=0.7)

        # Imported CAD STEP mechanical housing edges in 2D orthographic view
        for sm_i, sm in enumerate(layout.step_models):
            segs = [np.column_stack([e[:, xi], e[:, yi]]) for e in sm.edges_xyz if len(e) >= 2]
            if segs:
                lc = LineCollection(segs, colors=sm.color_hint, linewidths=0.85, alpha=0.78, zorder=2)
                ax.add_collection(lc)
                if sm_i == 0:
                    ax.plot([], [], color=sm.color_hint, lw=1.2, label="STEP CAD")

        # Eye & cornea circles
        th = np.linspace(0, 2 * np.pi, 72)
        ec = layout.eye_center_xyz
        cc = layout.cornea_center_xyz
        ax.plot(ec[xi] + layout.eye_radius_mm * np.cos(th), ec[yi] + layout.eye_radius_mm * np.sin(th), color="#94a3b8", lw=1.1, label="Eyeball")
        ax.plot(cc[xi] + layout.cornea_radius_mm * np.cos(th), cc[yi] + layout.cornea_radius_mm * np.sin(th), color="#38bdf8", lw=1.0, ls="--", label="Cornea")

        # Optical elements
        for el in layout.elements:
            col = "#38bdf8" if el.category == "pancake" else "#fbbf24"
            if (xi, yi) == (2, 1):
                prof = el.yz_outline_xyz
                ax.fill(prof[:, xi], prof[:, yi], color=col, alpha=0.18, edgecolor=col, lw=1.0)
            elif (xi, yi) == (2, 0):
                prof = el.xz_outline_xyz
                ax.fill(prof[:, xi], prof[:, yi], color=col, alpha=0.18, edgecolor=col, lw=1.0)
            else:
                r_c = np.vstack([el.front_rim_xyz, el.front_rim_xyz[0:1]])
                ax.plot(r_c[:, xi], r_c[:, yi], color=col, lw=1.2, alpha=0.85)

        # Polarization films (POL+HC, 3M RP, QWP2, HM 50/50, POL+QWP1)
        seen_tags: set[str] = set()
        unique_films = []
        for film in layout.optical_films:
            if (xi, yi) == (2, 1):
                ax.plot(film.yz_curve_xyz[:, xi], film.yz_curve_xyz[:, yi], color=film.color_hint, lw=2.0, alpha=0.95)
                if annotate_films and film.short_tag not in seen_tags:
                    seen_tags.add(film.short_tag)
                    unique_films.append(film)
            elif (xi, yi) == (2, 0):
                ax.plot(film.xz_curve_xyz[:, xi], film.xz_curve_xyz[:, yi], color=film.color_hint, lw=1.8, alpha=0.92)
            else:
                r_f = np.vstack([film.rim_xyz, film.rim_xyz[0:1]])
                ax.plot(r_f[:, xi], r_f[:, yi], color=film.color_hint, lw=1.2, ls="--", alpha=0.8)

        if (xi, yi) == (2, 1) and unique_films:
            n_uf = len(unique_films)
            label_zs = np.linspace(3.0, 38.0, n_uf) if n_uf > 1 else [unique_films[0].z_mm]
            for f_i, (film, z_lbl) in enumerate(zip(unique_films, label_zs)):
                y_lbl = 30.8 if (f_i % 2 == 0) else 26.8
                top_pt = film.yz_curve_xyz[np.argmax(film.yz_curve_xyz[:, 1])]
                ax.annotate(
                    film.short_tag,
                    xy=(top_pt[2], top_pt[1]),
                    xytext=(float(z_lbl), y_lbl),
                    color=film.color_hint,
                    fontsize=6.8,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    bbox=dict(boxstyle="round,pad=0.16", fc="#0f172a", ec=film.color_hint, lw=0.7, alpha=0.92),
                    arrowprops=dict(arrowstyle="-", color=film.color_hint, lw=0.7, alpha=0.75),
                )

        # OLEDoS microdisplay panel
        if layout.display_corners_xyz is not None:
            dc_c = np.vstack([layout.display_corners_xyz, layout.display_corners_xyz[0:1]])
            if (xi, yi) in ((2, 1), (2, 0)):
                ax.plot(dc_c[:, xi], dc_c[:, yi], color="#818cf8", lw=3.0, label="OLEDoS Panel")
            else:
                ax.fill(dc_c[:, xi], dc_c[:, yi], color="#6366f1", alpha=0.22, edgecolor="#818cf8", lw=1.4, label="OLEDoS Panel")

        # Stop & sensor
        ax.plot(sr[:, xi], sr[:, yi], color="#f43f5e", lw=2.0)
        sc_c = np.vstack([sc, sc[0:1]])
        ax.fill(sc_c[:, xi], sc_c[:, yi], color="#10b981", alpha=0.85, edgecolor="#34d399", lw=1.4, label="IR Sensor")

        # Axes
        ax.plot(pa[:, xi], pa[:, yi], "--", color="#64748b", lw=0.9)
        ax.plot(ia[:, xi], ia[:, yi], "-.", color="#f59e0b", lw=1.1)

        # IR LEDs
        if layout.led_positions_xyz:
            lp = np.array(layout.led_positions_xyz)
            ax.scatter(lp[:, xi], lp[:, yi], c="#ef4444", s=28, marker="^", zorder=6, label="IR LEDs")

        # Real 3D traced rays (IR + Glint + 3-Pass Visible Folded)
        vis_labeled = False
        for rp in layout.ray_paths:
            pts = rp.points_xyz
            if rp.group == "vis_folded":
                lbl = "VIS 3-Pass Folded" if not vis_labeled else None
                vis_labeled = True
                ax.plot(pts[:, xi], pts[:, yi], color=rp.color_hint, lw=1.4, ls="-", alpha=0.92, label=lbl)
            else:
                lw = 1.25 if rp.group == "glint" else (1.0 if rp.group == "chief" else 0.5)
                ls = ":" if rp.group == "glint" else "-"
                ax.plot(pts[:, xi], pts[:, yi], color=rp.color_hint, lw=lw, ls=ls, alpha=0.85)

        ax.set_xlabel(xlabel, color="#cbd5e1", fontsize=8)
        ax.set_ylabel(ylabel, color="#cbd5e1", fontsize=8)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(colors="#94a3b8", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    # 2) Side Elevation (Z-Y) — shows folded polarization stack, 3-pass VIS bounce & oblique IR axis!
    ax_yz = fig.add_subplot(2, 2, 2)
    _draw_ortho(
        ax_yz,
        "2. Side Elevation (Y-Z, mm) — Folded Polarized Pancake (POL/3M RP/QWP/HM) & Oblique IR Cam",
        2,
        1,
        "Z (mm)",
        "Y (mm)",
        (-26, 48),
        (-33, 34),
        annotate_films=True,
    )
    ax_yz.legend(loc="lower left", fontsize=6.8, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", ncol=2)

    # 3) Top Plan (Z-X) — shows horizontal nasal/temporal X=+4.2mm & 6.5 deg tilt!
    ax_xz = fig.add_subplot(2, 2, 3)
    _draw_ortho(ax_xz, "3. Top Plan View (X-Z Plane, mm) — Horizontal Offset & Folded Cavity", 2, 0, "Z (mm)", "X (mm)", (-26, 48), (-33, 33))

    # 4) Front Aperture View (X-Y) — shows where IR rays pass through Pancake clear aperture!
    ax_xy = fig.add_subplot(2, 2, 4)
    _draw_ortho(ax_xy, "4. Front Aperture View (X-Y Plane, mm) — Shared Pancake Clear Aperture", 0, 1, "X (mm)", "Y (mm)", (-33, 33), (-33, 33))

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
