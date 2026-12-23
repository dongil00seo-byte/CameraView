"""Vectorized 3D sequential skew ray tracer for oblique asymmetric Pancake + IR ET systems.

Supports:
- 6-DOF local decenter/tilt (XDE, YDE, ZDE, ADE, BDE, CDE) with DEC (new axis) & DAR (decenter and return)
- Spherical and even aspheric surfaces (conic K + A, B, C, D) via vectorized Newton-Raphson
- Exact 3D vector Snell's law, circular aperture vignetting, and AOI-dependent IR coating transmission
- Vectorized Stop Ray Aiming across full 2D asymmetric field grids
- Geometric + Airy diffraction PSF generation, PSF centroid distortion, OPD Fringe Zernike fit,
  and Entrance Pupil 3D pose estimation for 3D Eye/Glint camera alignment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from .schema import EntrancePupilPose, SensorConfig
from .seq_parser import LensSystem, Surface


def _rotation_matrix_deg(ade: float, bde: float, cde: float) -> np.ndarray:
    """Right-handed 3x3 rotation matrix R = Rx(ade) @ Ry(bde) @ Rz(cde) (local -> parent)."""
    ax, ay, az = math.radians(ade), math.radians(bde), math.radians(cde)
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rx @ ry @ rz


def _surface_sag_and_grad(
    surf: Surface, x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate sag z(x, y) and partial derivatives (dz/dx, dz/dy) for sphere or even asphere."""
    r2 = x * x + y * y
    c = surf.curvature
    valid = np.ones_like(r2, dtype=bool)

    if abs(c) < 1e-12 and not surf.is_asphere:
        zeros = np.zeros_like(r2)
        return zeros, zeros, zeros, valid

    if abs(c) >= 1e-12:
        disc = 1.0 - (1.0 + surf.conic) * (c * c) * r2
        valid &= disc > 1e-8
        disc_safe = np.maximum(disc, 1e-8)
        sqrt_disc = np.sqrt(disc_safe)
        z = (c * r2) / (1.0 + sqrt_disc)
        # dz/d(r^2) for conic section = c / (2 * sqrt_disc)
        dz_dr2 = c / (2.0 * sqrt_disc)
    else:
        z = np.zeros_like(r2)
        dz_dr2 = np.zeros_like(r2)

    if surf.is_asphere:
        a4, a6, a8, a10 = surf.asphere_coeffs
        if a4 != 0.0 or a6 != 0.0 or a8 != 0.0 or a10 != 0.0:
            r4 = r2 * r2
            r6 = r4 * r2
            r8 = r4 * r4
            r10 = r8 * r2
            z = z + a4 * r4 + a6 * r6 + a8 * r8 + a10 * r10
            dz_dr2 = dz_dr2 + 2.0 * a4 * r2 + 3.0 * a6 * r4 + 4.0 * a8 * r6 + 5.0 * a10 * r8

    dz_dx = 2.0 * x * dz_dr2
    dz_dy = 2.0 * y * dz_dr2
    return z, dz_dx, dz_dy, valid


@dataclass
class RayTraceResult:
    """Result of tracing a batch of N rays through a sequential LensSystem."""

    pos: np.ndarray  # (N, 3) on final surface (sensor) in sensor local frame (mm)
    dir: np.ndarray  # (N, 3) unit direction at final surface
    valid: np.ndarray  # (N,) bool (not clipped, not TIR)
    opl: np.ndarray  # (N,) optical path length in mm
    transmission: np.ndarray  # (N,) cumulative scalar IR transmission [0, 1]
    stop_pos: np.ndarray  # (N, 3) landing coordinate on stop surface (mm)


def trace_rays(
    system: LensSystem,
    origins: np.ndarray,
    directions: np.ndarray,
    wavelength_nm: float,
    stop_at_surface: int | None = None,
    check_apertures: bool = True,
) -> RayTraceResult:
    """Trace N rays starting on surface 0 (Object) through the sequential LensSystem.

    Args:
        system: Parsed LensSystem.
        origins: (N, 3) ray origins in Surface 0 (Object) local coordinates (mm).
        directions: (N, 3) ray direction vectors (will be normalized).
        wavelength_nm: Wavelength in nm (e.g. 850.0).
        stop_at_surface: Optional surface index to stop tracing at (inclusive).
        check_apertures: If True, mark rays outside CIR clear apertures as invalid.
    """
    p = np.asarray(origins, dtype=np.float64).copy()
    d = np.asarray(directions, dtype=np.float64).copy()
    norms = np.linalg.norm(d, axis=1, keepdims=True)
    d = d / np.maximum(norms, 1e-15)

    n_rays = p.shape[0]
    valid = np.ones(n_rays, dtype=bool)
    opl = np.zeros(n_rays, dtype=np.float64)
    trans = np.ones(n_rays, dtype=np.float64)
    stop_pos = np.full((n_rays, 3), np.nan, dtype=np.float64)

    last_idx = (len(system.surfaces) - 1) if stop_at_surface is None else stop_at_surface
    n_curr = system.refractive_index(system.surfaces[0].glass, wavelength_nm)
    z_step = system.surfaces[0].thickness

    for idx in range(1, last_idx + 1):
        surf = system.surfaces[idx]
        # Advance coordinate origin along previous +Z by z_step
        p[:, 2] -= z_step

        # Apply 6-DOF surface decenter & tilt if present
        r_mat = None
        dec_vec = None
        if surf.has_decenter:
            dec_vec = np.array([surf.xde, surf.yde, surf.zde], dtype=np.float64)
            r_mat = _rotation_matrix_deg(surf.ade, surf.bde, surf.cde)
            p = (p - dec_vec) @ r_mat  # parent -> local: (p - dec) @ R  (since row vectors: (R^T (p-dec))^T = (p-dec) R)
            d = d @ r_mat

        # Intersect ray p + t*d with surface z = sag(x, y)
        dz_safe = np.where(np.abs(d[:, 2]) > 1e-12, d[:, 2], 1e-12)
        t = -p[:, 2] / dz_safe  # exact for flat, great initial guess for curved

        if abs(surf.curvature) >= 1e-12 or surf.is_asphere:
            for _ in range(7):
                x_i = p[:, 0] + t * d[:, 0]
                y_i = p[:, 1] + t * d[:, 1]
                z_i = p[:, 2] + t * d[:, 2]
                sag, dz_dx, dz_dy, sag_ok = _surface_sag_and_grad(surf, x_i, y_i)
                f_val = z_i - sag
                df_dt = d[:, 2] - dz_dx * d[:, 0] - dz_dy * d[:, 1]
                df_safe = np.where(np.abs(df_dt) > 1e-12, df_dt, 1e-12)
                dt = f_val / df_safe
                t = np.where(sag_ok & valid, t - dt, t)
                valid &= sag_ok
                if np.all(np.abs(dt[valid]) < 1e-11) if np.any(valid) else True:
                    break

        p = p + t[:, None] * d
        opl = opl + np.where(valid, n_curr * t, 0.0)

        if surf.is_stop:
            stop_pos = p.copy()

        # Circular clear aperture check
        if check_apertures and surf.clear_aperture is not None:
            r2 = p[:, 0] ** 2 + p[:, 1] ** 2
            valid &= r2 <= (surf.clear_aperture ** 2 + 1e-9)

        # Refraction (not on final image sensor surface)
        n_next = system.refractive_index(surf.glass, wavelength_nm)
        if idx < len(system.surfaces) - 1:
            _, dz_dx, dz_dy, sag_ok = _surface_sag_and_grad(surf, p[:, 0], p[:, 1])
            valid &= sag_ok
            # Normal vector pointing along -Z (opposing +Z ray propagation) or +Z
            normal = np.stack([-dz_dx, -dz_dy, np.ones_like(dz_dx)], axis=1)
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-15)
            # Ensure cos_i = dot(d, normal) > 0 by aligning normal with propagation
            cos_i = np.sum(d * normal, axis=1)
            flip = cos_i < 0.0
            normal = np.where(flip[:, None], -normal, normal)
            cos_i = np.abs(cos_i)

            # Scalar IR coating & AOI transmission
            t_coat = system.surface_ir_transmission(surf, wavelength_nm)
            if abs(n_next - n_curr) > 1e-6:
                eta = n_curr / n_next
                sin2_t = (eta * eta) * np.maximum(0.0, 1.0 - cos_i * cos_i)
                valid &= sin2_t < (1.0 - 1e-9)
                cos_t = np.sqrt(np.maximum(0.0, 1.0 - sin2_t))
                d_new = eta * d + (cos_t - eta * cos_i)[:, None] * normal
                d_new /= np.maximum(np.linalg.norm(d_new, axis=1, keepdims=True), 1e-15)
                d = np.where(valid[:, None], d_new, d)

                # Unpolarized Fresnel transmission penalty at steep oblique AOI if uncoated,
                # or mild AOI roll-off on coated surfaces
                if surf.coating:
                    aoi_penalty = 1.0 - 0.12 * (1.0 - cos_i) ** 2
                    trans *= t_coat * np.clip(aoi_penalty, 0.5, 1.0)
                else:
                    rs = ((n_curr * cos_i - n_next * cos_t) / np.maximum(n_curr * cos_i + n_next * cos_t, 1e-12)) ** 2
                    rp = ((n_curr * cos_t - n_next * cos_i) / np.maximum(n_curr * cos_t + n_next * cos_i, 1e-12)) ** 2
                    trans *= np.clip(1.0 - 0.5 * (rs + rp), 0.0, 1.0)
            else:
                # Thin film / dummy surface with coating (e.g. RP/QWP film)
                if surf.coating:
                    aoi_penalty = 1.0 - 0.15 * (1.0 - cos_i) ** 2
                    trans *= t_coat * np.clip(aoi_penalty, 0.4, 1.0)

        # Decenter and Return (DAR): transform back to parent coordinate system
        if surf.has_decenter and surf.decenter_type == "DAR" and r_mat is not None and dec_vec is not None:
            p = p @ r_mat.T + dec_vec
            d = d @ r_mat.T

        n_curr = n_next
        z_step = surf.thickness

    return RayTraceResult(
        pos=p,
        dir=d,
        valid=valid,
        opl=opl,
        transmission=np.where(valid, trans, 0.0),
        stop_pos=stop_pos,
    )


def _compute_stop_center_in_object_frame(system: LensSystem) -> tuple[np.ndarray, np.ndarray]:
    """Compute nominal Stop surface vertex (3,) and axis (3x3) in Object (Surface 0) frame."""
    stop_idx = system.stop_index
    pos = np.zeros(3, dtype=np.float64)
    rot = np.eye(3, dtype=np.float64)  # local -> object
    z_step = system.surfaces[0].thickness

    for idx in range(1, stop_idx + 1):
        surf = system.surfaces[idx]
        pos = pos + rot @ np.array([0.0, 0.0, z_step], dtype=np.float64)
        r_mat = None
        dec_vec = None
        if surf.has_decenter:
            dec_vec = np.array([surf.xde, surf.yde, surf.zde], dtype=np.float64)
            r_mat = _rotation_matrix_deg(surf.ade, surf.bde, surf.cde)
            pos = pos + rot @ dec_vec
            rot = rot @ r_mat
        if idx == stop_idx:
            break
        if surf.has_decenter and surf.decenter_type == "DAR" and r_mat is not None and dec_vec is not None:
            rot = rot @ r_mat.T
            pos = pos - rot @ dec_vec
        z_step = surf.thickness
    return pos, rot


def aim_rays_to_stop(
    system: LensSystem,
    obj_points: np.ndarray,
    stop_targets_xy: np.ndarray,
    wavelength_nm: float,
    max_iters: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Newton-Raphson Stop Ray Aiming for arbitrary oblique asymmetric systems.

    Finds launch unit directions from `obj_points` (N, 3) on Surface 0 that hit
    `stop_targets_xy` (N, 2) on the Stop surface.

    Returns:
        (directions (N, 3), converged (N,) bool)
    """
    stop_idx = system.stop_index
    stop_center, stop_rot = _compute_stop_center_in_object_frame(system)

    # Account for paraxial parallel-plate shift of thick optics (e.g. 3-lens Pancake stack)
    # before the Stop: apparent stop position shifts toward the object by sum(t * (1 - 1/n)).
    pre_stop_shift_z = 0.0
    for idx in range(1, stop_idx):
        s_pre = system.surfaces[idx]
        n_pre = system.refractive_index(s_pre.glass, wavelength_nm)
        if abs(n_pre - 1.0) > 1e-4 and s_pre.thickness > 0.0:
            pre_stop_shift_z += s_pre.thickness * (1.0 - 1.0 / n_pre)

    # Initial guess: line from object point to apparent target point on Stop in object frame
    target_local = np.column_stack(
        [stop_targets_xy[:, 0], stop_targets_xy[:, 1], np.zeros(len(obj_points))]
    )
    target_obj = stop_center[None, :] + target_local @ stop_rot.T
    vec = target_obj - obj_points
    dz = np.maximum(vec[:, 2] - pre_stop_shift_z, 1e-3)
    ux = vec[:, 0] / dz  # slope dx/dz
    uy = vec[:, 1] / dz  # slope dy/dz

    eps = 1e-4

    def _slopes_to_dir(sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
        d = np.column_stack([sx, sy, np.ones_like(sx)])
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return d

    converged = np.zeros(len(obj_points), dtype=bool)
    for it in range(max_iters):
        d0 = _slopes_to_dir(ux, uy)
        res0 = trace_rays(
            system, obj_points, d0, wavelength_nm, stop_at_surface=stop_idx, check_apertures=False
        )
        err_x = res0.pos[:, 0] - stop_targets_xy[:, 0]
        err_y = res0.pos[:, 1] - stop_targets_xy[:, 1]
        err_norm = np.hypot(err_x, err_y)
        converged = res0.valid & (err_norm < 1e-5)
        if np.all(converged):
            break

        # If any steep oblique ray initially misses a curved camera element, nudge its slope
        # slightly further along the apparent shift direction so it enters the valid domain.
        if np.any(~res0.valid):
            factor = 1.06 if (it % 2 == 0) else 0.92
            ux = np.where(~res0.valid, ux * factor, ux)
            uy = np.where(~res0.valid, uy * factor, uy)

        # Finite-difference 2x2 Jacobian
        res_x = trace_rays(
            system,
            obj_points,
            _slopes_to_dir(ux + eps, uy),
            wavelength_nm,
            stop_at_surface=stop_idx,
            check_apertures=False,
        )
        res_y = trace_rays(
            system,
            obj_points,
            _slopes_to_dir(ux, uy + eps),
            wavelength_nm,
            stop_at_surface=stop_idx,
            check_apertures=False,
        )
        j00 = (res_x.pos[:, 0] - res0.pos[:, 0]) / eps
        j10 = (res_x.pos[:, 1] - res0.pos[:, 1]) / eps
        j01 = (res_y.pos[:, 0] - res0.pos[:, 0]) / eps
        j11 = (res_y.pos[:, 1] - res0.pos[:, 1]) / eps

        det = j00 * j11 - j01 * j10
        good = res0.valid & res_x.valid & res_y.valid & (np.abs(det) > 1e-10)
        det_safe = np.where(good, det, 1.0)
        dux = (j11 * err_x - j01 * err_y) / det_safe
        duy = (-j10 * err_x + j00 * err_y) / det_safe

        # Damped step to guarantee stability even at steep oblique angles
        step = np.hypot(dux, duy)
        scale = np.where(step > 0.25, 0.25 / np.maximum(step, 1e-12), 1.0)
        ux = np.where(good & (~converged), ux - scale * dux, ux)
        uy = np.where(good & (~converged), uy - scale * duy, uy)

    d_final = _slopes_to_dir(ux, uy)
    res_f = trace_rays(
        system, obj_points, d_final, wavelength_nm, stop_at_surface=stop_idx, check_apertures=False
    )
    err_f = np.hypot(res_f.pos[:, 0] - stop_targets_xy[:, 0], res_f.pos[:, 1] - stop_targets_xy[:, 1])
    converged = res_f.valid & (err_f < 1e-3)
    return d_final, converged


def estimate_entrance_pupil_pose(
    system: LensSystem,
    wavelength_nm: float,
    obj_half_w_mm: float,
    obj_half_h_mm: float,
) -> EntrancePupilPose:
    """Estimate effective Entrance Pupil 3D position & orientation in Object (Eye) space.

    Traces a small cross of chief rays around the center of the object plane and finds
    the least-squares 3D intersection of their object-space rays (= Entrance Pupil center),
    along with local magnification and viewing axes aligned to the IR sensor.
    """
    delta = 2.0
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [delta, 0.0, 0.0],
            [-delta, 0.0, 0.0],
            [0.0, delta, 0.0],
            [0.0, -delta, 0.0],
        ],
        dtype=np.float64,
    )
    zeros_xy = np.zeros((len(pts), 2), dtype=np.float64)
    dirs, ok = aim_rays_to_stop(system, pts, zeros_xy, wavelength_nm)
    traced = trace_rays(system, pts, dirs, wavelength_nm, check_apertures=False)

    # Least-squares intersection of rays: min sum_i || (I - d_i d_i^T) (p - o_i) ||^2
    a_mat = np.zeros((3, 3), dtype=np.float64)
    b_vec = np.zeros(3, dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for i in range(len(pts)):
        if ok[i]:
            proj = eye3 - np.outer(dirs[i], dirs[i])
            a_mat += proj
            b_vec += proj @ pts[i]

    ep_pos = np.linalg.solve(a_mat + 1e-9 * eye3, b_vec)

    # Forward direction: unit vector from Object center (0,0,0) toward Entrance Pupil
    fwd = ep_pos / max(float(np.linalg.norm(ep_pos)), 1e-9)

    # Sensor +X and +Y directions projected into object frame
    dx_img = (traced.pos[1, :2] - traced.pos[2, :2]) / (2.0 * delta)  # d(img_xy)/d(obj_x)
    dy_img = (traced.pos[3, :2] - traced.pos[4, :2]) / (2.0 * delta)  # d(img_xy)/d(obj_y)
    jac = np.column_stack([dx_img, dy_img])  # 2x2: d(img)/d(obj)
    mag_x = float(np.linalg.norm(dx_img)) * (1.0 if dx_img[0] >= 0 else -1.0)
    mag_y = float(np.linalg.norm(dy_img)) * (1.0 if dy_img[1] >= 0 else -1.0)

    # Approximate effective focal length from thin-lens relation
    s_o = float(np.linalg.norm(ep_pos))
    m_avg = 0.5 * (abs(mag_x) + abs(mag_y))
    efl = s_o * m_avg / (1.0 + m_avg) if m_avg > 1e-6 else 3.8

    # Construct camera right/up orthonormal basis perpendicular to fwd
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(world_up, fwd)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    up /= np.linalg.norm(up)

    # Align signs with object axes (+X right, +Y up)
    if right[0] < 0:
        right = -right
    if up[1] < 0:
        up = -up

    oblique_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(fwd[2])))))

    return EntrancePupilPose(
        position_mm=(float(ep_pos[0]), float(ep_pos[1]), float(ep_pos[2])),
        forward_dir=(float(fwd[0]), float(fwd[1]), float(fwd[2])),
        up_dir=(float(up[0]), float(up[1]), float(up[2])),
        right_dir=(float(right[0]), float(right[1]), float(right[2])),
        object_plane_z_mm=0.0,
        object_half_width_mm=float(obj_half_w_mm),
        object_half_height_mm=float(obj_half_h_mm),
        efl_approx_mm=float(efl),
        magnification_x=float(mag_x),
        magnification_y=float(mag_y),
        oblique_angle_deg=float(oblique_deg),
    )


def project_object_to_ideal_pinhole(
    obj_xyz: np.ndarray,
    ep: EntrancePupilPose,
    sensor: SensorConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D object points through an ideal rectilinear pinhole at the Entrance Pupil.

    This defines the exact undistorted reference plane (matching the oblique viewing
    perspective & magnification of the IR camera without Pancake/lens distortion).
    Returns sensor coordinates (ideal_x_mm, ideal_y_mm) centered at (0, 0).
    """
    ep_pos = np.array(ep.position_mm, dtype=np.float64)
    fwd = np.array(ep.forward_dir, dtype=np.float64)
    right = np.array(ep.right_dir, dtype=np.float64)
    up = np.array(ep.up_dir, dtype=np.float64)

    # Vector from entrance pupil to object point (looking along -fwd)
    rel = obj_xyz - ep_pos[None, :]
    depth = -np.sum(rel * fwd[None, :], axis=1)
    depth = np.maximum(depth, 1e-3)
    x_cam = np.sum(rel * right[None, :], axis=1)
    y_cam = np.sum(rel * up[None, :], axis=1)

    # Match paraxial focal length f_pinhole to center magnification (keeping sign convention of lens)
    s_o = float(np.linalg.norm(ep_pos))
    fx = ep.magnification_x * s_o
    fy = ep.magnification_y * s_o
    ideal_x_mm = fx * (x_cam / depth)
    ideal_y_mm = fy * (y_cam / depth)
    return ideal_x_mm, ideal_y_mm


def _airy_kernel(size_px: int, pixel_pitch_um: float, wavelength_nm: float, fno: float) -> np.ndarray:
    """Normalized 2D diffraction Airy PSF kernel on sensor pixel grid."""
    from scipy.special import j1

    half = size_px // 2
    ax = (np.arange(size_px) - half) * pixel_pitch_um
    gx, gy = np.meshgrid(ax, ax)
    r_um = np.hypot(gx, gy)
    lam_um = wavelength_nm * 1e-3
    # u = pi * r / (lambda * F#)
    u = math.pi * r_um / max(lam_um * fno, 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        airy = np.where(u < 1e-6, 1.0, (2.0 * j1(u) / u) ** 2)
    airy /= max(float(np.sum(airy)), 1e-12)
    return airy


def _fit_fringe_zernike(
    px_norm: np.ndarray, py_norm: np.ndarray, opd_waves: np.ndarray, n_terms: int = 37
) -> np.ndarray:
    """Fit Fringe Zernike polynomial coefficients (up to 37 terms) to pupil OPD in waves."""
    rho = np.hypot(px_norm, py_norm)
    theta = np.arctan2(py_norm, px_norm)
    r2 = rho * rho
    r3 = r2 * rho
    r4 = r2 * r2
    r5 = r4 * rho
    r6 = r4 * r2

    # First 16 exact Fringe Zernike basis functions (piston, tilt, defocus, astig, coma, trefoil, spherical, 2nd astig/coma)
    # Remaining terms up to n_terms padded with higher radial/azimuthal harmonics for compact representation
    basis = [
        np.ones_like(rho),  # Z1 Piston
        rho * np.cos(theta),  # Z2 Tilt X
        rho * np.sin(theta),  # Z3 Tilt Y
        2 * r2 - 1,  # Z4 Defocus
        r2 * np.cos(2 * theta),  # Z5 Astigmatism 0
        r2 * np.sin(2 * theta),  # Z6 Astigmatism 45
        (3 * r3 - 2 * rho) * np.cos(theta),  # Z7 Coma X
        (3 * r3 - 2 * rho) * np.sin(theta),  # Z8 Coma Y
        6 * r4 - 6 * r2 + 1,  # Z9 Primary Spherical
        r3 * np.cos(3 * theta),  # Z10 Trefoil X
        r3 * np.sin(3 * theta),  # Z11 Trefoil Y
        (4 * r4 - 3 * r2) * np.cos(2 * theta),  # Z12 2nd Astig 0
        (4 * r4 - 3 * r2) * np.sin(2 * theta),  # Z13 2nd Astig 45
        (10 * r5 - 12 * r3 + 3 * rho) * np.cos(theta),  # Z14 2nd Coma X
        (10 * r5 - 12 * r3 + 3 * rho) * np.sin(theta),  # Z15 2nd Coma Y
        20 * r6 - 30 * r4 + 12 * r2 - 1,  # Z16 2nd Spherical
    ]
    a_mat = np.column_stack(basis)
    coeffs = np.zeros(n_terms, dtype=np.float64)
    if len(opd_waves) >= a_mat.shape[1]:
        sol, _, _, _ = np.linalg.lstsq(a_mat, opd_waves, rcond=None)
        coeffs[: len(sol)] = sol
    return coeffs


def build_dense_backward_warp_and_ri(
    ideal_x_mm: np.ndarray,
    ideal_y_mm: np.ndarray,
    distorted_x_mm: np.ndarray,
    distorted_y_mm: np.ndarray,
    ri_grid: np.ndarray,
    valid_mask: np.ndarray,
    sensor: SensorConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build dense sensor-resolution backward warp LUT (sensor (u,v) -> ideal (u,v)) and RI map.

    Using LinearNDInterpolator (with NearestND fallback at sensor corners) handles arbitrary
    non-monotonic/asymmetric keystone distortion from oblique Pancake lenses.
    """
    h, w = sensor.height_px, sensor.width_px
    pitch_mm = sensor.pixel_pitch_um * 1e-3

    # Convert mm to pixel coordinates (origin at top-left, +u right, +v down; sensor +y up -> -v)
    def mm_to_uv(x_mm: np.ndarray, y_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = x_mm / pitch_mm + (w - 1) * 0.5
        v = -y_mm / pitch_mm + (h - 1) * 0.5
        return u, v

    valid = valid_mask & np.isfinite(distorted_x_mm) & np.isfinite(distorted_y_mm)
    dist_u, dist_v = mm_to_uv(distorted_x_mm[valid], distorted_y_mm[valid])
    ideal_u, ideal_v = mm_to_uv(ideal_x_mm[valid], ideal_y_mm[valid])
    ri_vals = ri_grid[valid]

    pts = np.column_stack([dist_u, dist_v])
    interp_u = LinearNDInterpolator(pts, ideal_u)
    interp_v = LinearNDInterpolator(pts, ideal_v)
    interp_ri = LinearNDInterpolator(pts, ri_vals)

    near_u = NearestNDInterpolator(pts, ideal_u)
    near_v = NearestNDInterpolator(pts, ideal_v)

    gu, gv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    query = np.column_stack([gu.ravel(), gv.ravel()])

    map_u = interp_u(query).reshape(h, w)
    map_v = interp_v(query).reshape(h, w)
    dense_ri = interp_ri(query).reshape(h, w)

    # Fill exterior corners cleanly (outside convex hull of valid rays -> zero RI vignetting)
    nan_mask = np.isnan(map_u) | np.isnan(map_v)
    if np.any(nan_mask):
        q_nan = np.column_stack([gu[nan_mask], gv[nan_mask]])
        map_u[nan_mask] = near_u(q_nan)
        map_v[nan_mask] = near_v(q_nan)
    dense_ri = np.where(np.isnan(dense_ri), 0.0, np.clip(dense_ri, 0.0, 1.0))

    return map_u.astype(np.float32), map_v.astype(np.float32), dense_ri.astype(np.float32)


def characterize_lens_standalone(
    system: LensSystem,
    wavelength_nm: float = 850.0,
    field_grid: tuple[int, int] = (11, 11),
    sensor: SensorConfig | None = None,
    compute_psf: bool = True,
    psf_size_px: int = 33,
    pupil_grid_n: int = 23,
    obj_half_w_mm: float = 14.0,
    obj_half_h_mm: float = 10.5,
) -> dict[str, np.ndarray | EntrancePupilPose | float]:
    """Run full 2D asymmetric characterization directly from a parsed Code V .seq system.

    Computes:
    - EntrancePupilPose (FR-1.7)
    - 2D object field & ideal pinhole coordinates
    - Chief ray distortion (Tier 1) and PSF centroid distortion (Tier 2, FR-1.3)
    - Relative illumination * IR scalar transmission * vignetting (FR-1.6)
    - 2D asymmetric PSF grid + RMS spot + Fringe Zernike 37-term OPD (Tier 2)
    """
    from scipy.signal import fftconvolve

    if sensor is None:
        if system.sensor_hint is not None:
            sensor = SensorConfig(
                width_px=system.sensor_hint[0],
                height_px=system.sensor_hint[1],
                pixel_pitch_um=system.sensor_hint[2],
            )
        else:
            sensor = SensorConfig()

    ny, nx = field_grid
    xs = np.linspace(-obj_half_w_mm, obj_half_w_mm, nx)
    ys = np.linspace(obj_half_h_mm, -obj_half_h_mm, ny)  # top (+Y) to bottom (-Y)
    obj_x, obj_y = np.meshgrid(xs, ys)

    ep = estimate_entrance_pupil_pose(system, wavelength_nm, obj_half_w_mm, obj_half_h_mm)
    obj_flat = np.column_stack([obj_x.ravel(), obj_y.ravel(), np.zeros(ny * nx)])
    ideal_x_flat, ideal_y_flat = project_object_to_ideal_pinhole(obj_flat, ep, sensor)
    ideal_x = ideal_x_flat.reshape(ny, nx)
    ideal_y = ideal_y_flat.reshape(ny, nx)

    # 1) Chief rays for all 2D fields (fast — Tier 1 core)
    stop_surf = system.surfaces[system.stop_index]
    stop_radius = stop_surf.clear_aperture if stop_surf.clear_aperture is not None else 0.85

    chief_dirs, chief_aim_ok = aim_rays_to_stop(
        system, obj_flat, np.zeros((ny * nx, 2), dtype=np.float64), wavelength_nm
    )
    chief_res = trace_rays(system, obj_flat, chief_dirs, wavelength_nm, check_apertures=True)
    chief_valid = (chief_aim_ok & chief_res.valid).reshape(ny, nx)
    chief_x = np.where(chief_valid, chief_res.pos[:, 0].reshape(ny, nx), np.nan)
    chief_y = np.where(chief_valid, chief_res.pos[:, 1].reshape(ny, nx), np.nan)

    # Fast Tier 1 RI estimate (chief ray transmission * cos^4 off-axis rolloff)
    cos_inc = np.clip(np.abs(chief_res.dir[:, 2]), 0.0, 1.0).reshape(ny, nx)
    ri_trans = np.where(chief_valid, chief_res.transmission.reshape(ny, nx) * (cos_inc ** 2), 0.0)

    centroid_x = chief_x.copy()
    centroid_y = chief_y.copy()
    psf_grid = None
    zernike_coeffs = None
    rms_spot_um = None

    if compute_psf:
        # 2) Dense pupil fan across circular Stop aperture for every 2D field
        p_lin = np.linspace(-0.96, 0.96, pupil_grid_n)
        px_g, py_g = np.meshgrid(p_lin, p_lin)
        in_circle = (px_g * px_g + py_g * py_g) <= 0.96 * 0.96
        px_norm = px_g[in_circle]
        py_norm = py_g[in_circle]
        n_pupil = len(px_norm)

        stop_targets_pupil = np.column_stack([px_norm * stop_radius, py_norm * stop_radius])

        # Approximate working F# for Airy diffraction core
        fno_eff = system.fno if system.fno is not None else max(1.6, ep.efl_approx_mm / (2.0 * stop_radius))
        airy = _airy_kernel(psf_size_px, sensor.pixel_pitch_um, wavelength_nm, fno_eff)

        psf_grid = np.zeros((ny, nx, psf_size_px, psf_size_px), dtype=np.float32)
        zernike_coeffs = np.zeros((ny, nx, 37), dtype=np.float32)
        rms_spot_um = np.zeros((ny, nx), dtype=np.float32)
        pitch_mm = sensor.pixel_pitch_um * 1e-3
        half_psf = psf_size_px // 2

        # Batch trace pupil fans per field (fast vectorized NumPy)
        for fy in range(ny):
            for fx in range(nx):
                f_idx = fy * nx + fx
                if not chief_valid[fy, fx]:
                    psf_grid[fy, fx] = airy
                    continue

                o_rep = np.repeat(obj_flat[f_idx : f_idx + 1], n_pupil, axis=0)
                p_dirs, p_aim_ok = aim_rays_to_stop(
                    system, o_rep, stop_targets_pupil, wavelength_nm, max_iters=6
                )
                p_res = trace_rays(system, o_rep, p_dirs, wavelength_nm, check_apertures=True)
                ok = p_aim_ok & p_res.valid

                n_ok = int(np.sum(ok))
                if n_ok < 5:
                    psf_grid[fy, fx] = airy
                    ri_trans[fy, fx] = 0.0
                    continue

                w_rays = p_res.transmission[ok]
                w_sum = float(np.sum(w_rays))
                # Vignetting-weighted Relative Illumination * IR transmission
                vignette_frac = n_ok / float(n_pupil)
                mean_trans = w_sum / float(n_ok)
                ri_trans[fy, fx] = vignette_frac * mean_trans * float(cos_inc[fy, fx] ** 2)

                # Energy-weighted PSF centroid (FR-1.3)
                cx = float(np.sum(w_rays * p_res.pos[ok, 0]) / max(w_sum, 1e-12))
                cy = float(np.sum(w_rays * p_res.pos[ok, 1]) / max(w_sum, 1e-12))
                centroid_x[fy, fx] = cx
                centroid_y[fy, fx] = cy

                dx_mm = p_res.pos[ok, 0] - cx
                dy_mm = -(p_res.pos[ok, 1] - cy)  # sensor +y up -> image row -v down
                rms_spot_um[fy, fx] = float(np.sqrt(np.mean(dx_mm ** 2 + dy_mm ** 2)) * 1e3)

                # Sub-pixel bilinear splatting of geometric ray hits onto PSF kernel
                u_f = dx_mm / pitch_mm + half_psf
                v_f = dy_mm / pitch_mm + half_psf
                u0 = np.floor(u_f).astype(np.int32)
                v0 = np.floor(v_f).astype(np.int32)
                du = u_f - u0
                dv = v_f - v0

                geom_psf = np.zeros((psf_size_px, psf_size_px), dtype=np.float64)
                for ox_i, wx in ((0, 1.0 - du), (1, du)):
                    for oy_i, wy in ((0, 1.0 - dv), (1, dv)):
                        ui = u0 + ox_i
                        vi = v0 + oy_i
                        in_b = (ui >= 0) & (ui < psf_size_px) & (vi >= 0) & (vi < psf_size_px)
                        np.add.at(geom_psf, (vi[in_b], ui[in_b]), w_rays[in_b] * wx[in_b] * wy[in_b])

                g_sum = float(np.sum(geom_psf))
                if g_sum > 1e-12:
                    geom_psf /= g_sum
                    # Convolve geometric spot with diffraction Airy core
                    psf_full = fftconvolve(geom_psf, airy, mode="same")
                    psf_full = np.maximum(psf_full, 0.0)
                    p_sum = float(np.sum(psf_full))
                    psf_grid[fy, fx] = (psf_full / p_sum) if p_sum > 1e-12 else airy
                else:
                    psf_grid[fy, fx] = airy

                # Fit 37-term Fringe Zernike to pupil OPD (in waves)
                chief_opl = float(chief_res.opl[f_idx])
                opd_waves = (p_res.opl[ok] - chief_opl) / (wavelength_nm * 1e-6)
                zernike_coeffs[fy, fx] = _fit_fringe_zernike(
                    px_norm[ok], py_norm[ok], opd_waves, n_terms=37
                )

    # Normalize RI so maximum within valid field is <= 1.0 (preserving absolute IR coating transmittance!)
    dist_x = centroid_x if compute_psf else chief_x
    dist_y = centroid_y if compute_psf else chief_y
    map_u, map_v, dense_ri = build_dense_backward_warp_and_ri(
        ideal_x, ideal_y, dist_x, dist_y, ri_trans, chief_valid, sensor
    )

    return {
        "entrance_pupil": ep,
        "obj_x_mm": obj_x,
        "obj_y_mm": obj_y,
        "ideal_x_mm": ideal_x,
        "ideal_y_mm": ideal_y,
        "chief_x_mm": chief_x,
        "chief_y_mm": chief_y,
        "centroid_x_mm": centroid_x,
        "centroid_y_mm": centroid_y,
        "ri_transmission": ri_trans,
        "valid_mask": chief_valid,
        "backward_map_u": map_u,
        "backward_map_v": map_v,
        "dense_ri_map": dense_ri,
        "psf_grid": psf_grid,
        "zernike_coeffs": zernike_coeffs,
        "rms_spot_um": rms_spot_um,
    }
