"""Stage 2A: Real-time parametric 3D Eye + 3D IR LED Corneal Glint renderer (PRD v3.0 FR-2).

Renders an anatomically grounded 3D human eye (eyeball, aspheric/spherical cornea, textured iris,
variable pupil, sclera, upper/lower eyelids, periocular skin) illuminated by a configurable 3D
IR LED array, aligned precisely to the characterized optical Entrance Pupil pose (FR-2.5).

Outputs:
- Ideal (undistorted) oblique-view IR luminance image (H, W) float32
- Depth map (H, W) float32 in mm (ready for Phase 2 multi-depth Scheimpflug defocus)
- Ground-truth 3D & 2D Purkinje P1 corneal Glint coordinates and visibility per LED
- Ground-truth pupil center and contour points
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .schema import EntrancePupilPose, SensorConfig


@dataclass
class IrLed:
    """Single 3D IR illumination LED."""

    led_id: int
    position_mm: tuple[float, float, float]  # (x, y, z) in Eye coordinates
    direction: tuple[float, float, float] = (0.0, 0.0, -1.0)  # unit aiming direction
    intensity: float = 1.0
    fwhm_deg: float = 90.0
    enabled: bool = True


@dataclass
class EyeParams:
    """Parametric 3D human eye state (PRD v3.0 FR-2.1, FR-2.2)."""

    gaze_yaw_deg: float = 0.0  # + right (temporal/nasal), - left
    gaze_pitch_deg: float = 0.0  # + up, - down
    eyebox_x_mm: float = 0.0
    eyebox_y_mm: float = 0.0
    eyebox_z_mm: float = 0.0  # + closer to Pancake, - further
    pupil_diameter_mm: float = 3.8  # 2.0 - 7.0 mm
    eyelid_openness: float = 0.85  # 0.0 (closed) .. 1.0 (wide open)
    eyeball_radius_mm: float = 12.0
    cornea_radius_mm: float = 7.8
    cornea_center_offset_mm: float = 5.4  # anterior shift of cornea center from eyeball center
    limbus_radius_mm: float = 5.7
    ambient_ir: float = 0.14


@dataclass
class GlintRecord:
    """Ground-truth and distorted tracking record for a single IR LED Purkinje P1 Glint."""

    led_id: int
    enabled: bool
    visible_on_cornea: bool
    cornea_point_3d_mm: tuple[float, float, float] | None
    ideal_uv: tuple[float, float] | None
    distorted_uv: tuple[float, float] | None = None
    shift_px: float | None = None
    ri_at_glint: float = 0.0
    lost_in_optics: bool = False


@dataclass
class RenderedEyeScene:
    """Output bundle from Stage 2A real-time 3D Eye/Glint renderer."""

    ir_image: np.ndarray  # (H, W) float32 ideal IR view from Entrance Pupil
    depth_map_mm: np.ndarray  # (H, W) float32 distance from Entrance Pupil
    glints: list[GlintRecord]
    pupil_center_ideal_uv: tuple[float, float] | None
    pupil_contour_ideal_uv: np.ndarray  # (M, 2) float32
    cornea_apex_3d_mm: tuple[float, float, float]


def default_ir_led_ring(
    n_leds: int = 8,
    ring_radius_mm: float = 17.5,
    z_mm: float = 14.5,
    start_angle_deg: float = 22.5,
) -> list[IrLed]:
    """Create a realistic XR HMD circular ring of 850nm IR LEDs around the Pancake eye rim."""
    leds: list[IrLed] = []
    for i in range(n_leds):
        ang = math.radians(start_angle_deg + i * (360.0 / n_leds))
        x = ring_radius_mm * math.cos(ang)
        y = ring_radius_mm * math.sin(ang)
        # Aim inward toward eye center (0, 0, -4)
        aim = np.array([-x, -y, -z_mm - 4.0], dtype=np.float64)
        aim /= np.linalg.norm(aim)
        leds.append(
            IrLed(
                led_id=i,
                position_mm=(float(x), float(y), float(z_mm)),
                direction=(float(aim[0]), float(aim[1]), float(aim[2])),
                intensity=1.0,
                fwhm_deg=100.0,
                enabled=True,
            )
        )
    return leds


def _gaze_direction(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Unit gaze optical axis in Eye world frame (+Z looks toward Pancake)."""
    y = math.radians(yaw_deg)
    p = math.radians(pitch_deg)
    dx = math.cos(p) * math.sin(y)
    dy = math.sin(p)
    dz = math.cos(p) * math.cos(y)
    v = np.array([dx, dy, dz], dtype=np.float64)
    return v / np.linalg.norm(v)


def _eyelid_bounds_y(x_rel: np.ndarray | float, openness: float) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Parabolic upper and lower eyelid aperture edges relative to eyeball center Y (in mm)."""
    op = max(0.05, min(1.0, openness))
    # Horizontal eye fissure half-width ~ 13.5 mm
    arch = np.maximum(0.0, 1.0 - (x_rel / 14.0) ** 2)
    y_upper = (1.2 + 5.6 * op) * arch - 0.5 * (1.0 - arch)
    y_lower = -(0.8 + 4.4 * op) * arch - 0.5 * (1.0 - arch)
    return y_upper, y_lower


def solve_corneal_p1_glint(
    led_pos: np.ndarray,
    cam_pos: np.ndarray,
    cornea_center: np.ndarray,
    cornea_radius: float,
    gaze_axis: np.ndarray,
    limbus_radius: float,
    eye_center: np.ndarray,
    eyelid_openness: float,
) -> tuple[bool, np.ndarray | None]:
    """Solve exact 3D Purkinje P1 specular reflection point on the spherical cornea.

    Finds P on sphere ||P - C|| = R such that normal (P - C)/R bisects unit vectors
    toward LED (L - P) and Entrance Pupil (E - P).
    """
    # Initial guess: midpoint direction from cornea center toward LED and Camera
    v_l = led_pos - cornea_center
    v_c = cam_pos - cornea_center
    v_l /= max(float(np.linalg.norm(v_l)), 1e-9)
    v_c /= max(float(np.linalg.norm(v_c)), 1e-9)
    n = v_l + v_c
    n_norm = float(np.linalg.norm(n))
    if n_norm < 1e-9:
        return False, None
    n /= n_norm

    # Fixed-point bisector iteration on corneal sphere (converges to < 1e-9 mm in ~12 steps)
    p = cornea_center + cornea_radius * n
    for _ in range(16):
        to_l = led_pos - p
        to_c = cam_pos - p
        dl = float(np.linalg.norm(to_l))
        dc = float(np.linalg.norm(to_c))
        if dl < 1e-6 or dc < 1e-6:
            return False, None
        bis = to_l / dl + to_c / dc
        bn = float(np.linalg.norm(bis))
        if bn < 1e-9:
            return False, None
        n_new = bis / bn
        p_new = cornea_center + cornea_radius * n_new
        if float(np.linalg.norm(p_new - p)) < 1e-9:
            p = p_new
            n = n_new
            break
        p = p_new
        n = n_new

    # Validate front-facing to both LED and camera
    if float(np.dot(n, (led_pos - p))) <= 0.0 or float(np.dot(n, (cam_pos - p))) <= 0.0:
        return False, None

    # Validate reflection point lies inside the corneal limbus cap
    rel_c = p - cornea_center
    axial = float(np.dot(rel_c, gaze_axis))
    lateral = float(np.linalg.norm(rel_c - axial * gaze_axis))
    if axial <= 0.0 or lateral > limbus_radius * 0.99:
        return False, None

    # Validate not occluded by upper/lower eyelids
    x_rel = float(p[0] - eye_center[0])
    y_rel = float(p[1] - eye_center[1])
    y_up, y_lo = _eyelid_bounds_y(x_rel, eyelid_openness)
    if y_rel > float(y_up) or y_rel < float(y_lo):
        return False, None

    return True, p


class RealTimeEyeRenderer:
    """Fast vectorized 3D Eye + IR LED Glint renderer aligned to EntrancePupilPose.

    Precomputes camera ray grids once for a given `(EntrancePupilPose, SensorConfig)`
    so per-frame gaze/eyebox/LED updates execute at interactive real-time speeds even on CPU.
    """

    def __init__(self, entrance_pupil: EntrancePupilPose, sensor: SensorConfig) -> None:
        self.ep = entrance_pupil
        self.sensor = sensor
        self.h = sensor.height_px
        self.w = sensor.width_px
        self.pitch_mm = sensor.pixel_pitch_um * 1e-3

        self.ep_pos = np.array(ep_pos := entrance_pupil.position_mm, dtype=np.float64)
        self.fwd = np.array(entrance_pupil.forward_dir, dtype=np.float64)
        self.right = np.array(entrance_pupil.right_dir, dtype=np.float64)
        self.up = np.array(entrance_pupil.up_dir, dtype=np.float64)

        s_o = float(np.linalg.norm(self.ep_pos))
        self.fx = entrance_pupil.magnification_x * s_o
        self.fy = entrance_pupil.magnification_y * s_o

        # Precompute unit ray direction for every ideal sensor pixel (H, W, 3)
        u = np.arange(self.w, dtype=np.float64)
        v = np.arange(self.h, dtype=np.float64)
        gu, gv = np.meshgrid(u, v)
        sx_mm = (gu - (self.w - 1) * 0.5) * self.pitch_mm
        sy_mm = -(gv - (self.h - 1) * 0.5) * self.pitch_mm

        # Inverse of ideal pinhole projection: x_cam / depth = sx_mm / fx
        tan_x = sx_mm / self.fx
        tan_y = sy_mm / self.fy
        # Camera looks along -fwd toward Eye
        dirs = (
            -self.fwd[None, None, :]
            + tan_x[:, :, None] * self.right[None, None, :]
            + tan_y[:, :, None] * self.up[None, None, :]
        )
        norms = np.linalg.norm(dirs, axis=2, keepdims=True)
        self.ray_dirs = (dirs / np.maximum(norms, 1e-12)).astype(np.float32)

    def project_3d_to_ideal_uv(self, pts_3d: np.ndarray) -> np.ndarray:
        """Project (N, 3) 3D world points into ideal sensor pixel coordinates (N, 2)."""
        rel = np.asarray(pts_3d, dtype=np.float64) - self.ep_pos[None, :]
        depth = -np.sum(rel * self.fwd[None, :], axis=1)
        depth = np.maximum(depth, 1e-3)
        x_cam = np.sum(rel * self.right[None, :], axis=1)
        y_cam = np.sum(rel * self.up[None, :], axis=1)
        sx_mm = self.fx * (x_cam / depth)
        sy_mm = self.fy * (y_cam / depth)
        u = sx_mm / self.pitch_mm + (self.w - 1) * 0.5
        v = -sy_mm / self.pitch_mm + (self.h - 1) * 0.5
        return np.column_stack([u, v])

    def render(
        self,
        eye: EyeParams,
        leds: list[IrLed],
        glint_sigma_px: float = 1.15,
    ) -> RenderedEyeScene:
        """Render 3D eye + corneal P1 glints from the Entrance Pupil viewpoint."""
        gaze = _gaze_direction(eye.gaze_yaw_deg, eye.gaze_pitch_deg)
        # Position eyeball center so cornea apex sits at (eyebox_x, eyebox_y, eyebox_z) at neutral gaze
        apex_dist = eye.cornea_center_offset_mm + eye.cornea_radius_mm  # ~13.2 mm
        eye_center = np.array(
            [eye.eyebox_x_mm, eye.eyebox_y_mm, eye.eyebox_z_mm - apex_dist], dtype=np.float64
        )
        cornea_center = eye_center + eye.cornea_center_offset_mm * gaze
        cornea_apex = cornea_center + eye.cornea_radius_mm * gaze

        # Build local orthonormal frame on gaze axis (for iris/pupil radial pattern)
        ref_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        g_right = np.cross(ref_up, gaze)
        if np.linalg.norm(g_right) < 1e-6:
            g_right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        g_right /= np.linalg.norm(g_right)
        g_up = np.cross(gaze, g_right)

        d = self.ray_dirs  # (H, W, 3) float32
        ro = self.ep_pos.astype(np.float32)

        def _intersect_sphere(center: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
            oc = (ro - center.astype(np.float32))
            b = np.tensordot(d, oc, axes=([2], [0]))  # (H, W)
            c_val = float(np.dot(oc, oc) - radius * radius)
            disc = b * b - c_val
            hit = disc > 0.0
            t = np.where(hit, -b - np.sqrt(np.maximum(disc, 0.0)), np.float32(1e6))
            hit &= t > 0.0
            return hit, t

        # 1) Intersect rays with eyeball sphere and anterior corneal sphere
        hit_ball, t_ball = _intersect_sphere(eye_center, eye.eyeball_radius_mm)
        hit_corn, t_corn = _intersect_sphere(cornea_center, eye.cornea_radius_mm)

        # Restrict corneal surface hit to the anterior corneal cap (within limbus)
        p_corn = ro[None, None, :] + t_corn[:, :, None] * d
        rel_corn = p_corn - cornea_center.astype(np.float32)[None, None, :]
        axial_c = np.tensordot(rel_corn, gaze.astype(np.float32), axes=([2], [0]))
        lat_vec = rel_corn - axial_c[:, :, None] * gaze.astype(np.float32)[None, None, :]
        lat_r_c = np.linalg.norm(lat_vec, axis=2)
        in_cornea_cap = hit_corn & (axial_c > 0.0) & (lat_r_c <= eye.limbus_radius_mm)

        # Combined eye surface: use cornea cap when closer, else eyeball sclera
        use_cornea = in_cornea_cap & (t_corn <= t_ball + 0.5)
        hit_eye = hit_ball | use_cornea
        t_eye = np.where(use_cornea, t_corn, t_ball)

        # 2) Background periocular skin/socket plane slightly behind cornea apex
        skin_z = float(eye.eyebox_z_mm - 2.2)
        dz_safe = np.where(np.abs(d[:, :, 2]) > 1e-5, d[:, :, 2], np.float32(-1e-5))
        t_skin = (skin_z - ro[2]) / dz_safe
        t_skin = np.where(t_skin > 0.0, t_skin, np.float32(50.0))
        p_skin = ro[None, None, :] + t_skin[:, :, None] * d

        p_eye = ro[None, None, :] + t_eye[:, :, None] * d

        # 3) Eyelid aperture mask in eye-socket coordinates
        x_for_lid = np.where(hit_eye, p_eye[:, :, 0], p_skin[:, :, 0]) - float(eye_center[0])
        y_for_lid = np.where(hit_eye, p_eye[:, :, 1], p_skin[:, :, 1]) - float(eye_center[1])
        y_up, y_lo = _eyelid_bounds_y(x_for_lid, eye.eyelid_openness)
        inside_fissure = (y_for_lid <= y_up) & (y_for_lid >= y_lo) & (np.abs(x_for_lid) <= 14.0)
        is_eye_visible = hit_eye & inside_fissure

        # 4) Compute surface positions, normals, and IR albedo
        surf_p = np.where(is_eye_visible[:, :, None], p_eye, p_skin)
        depth_map = np.where(is_eye_visible, t_eye, t_skin).astype(np.float32)

        # Surface normals
        n_ball = (p_eye - eye_center.astype(np.float32)[None, None, :]) / np.float32(eye.eyeball_radius_mm)
        n_corn = (p_eye - cornea_center.astype(np.float32)[None, None, :]) / np.float32(eye.cornea_radius_mm)
        n_eye = np.where(use_cornea[:, :, None], n_corn, n_ball)
        # Mildly curved periocular skin normal (curved around eye socket)
        n_skin_x = np.clip((p_skin[:, :, 0] - float(eye_center[0])) * 0.015, -0.35, 0.35)
        n_skin_y = np.clip((p_skin[:, :, 1] - float(eye_center[1])) * 0.02, -0.35, 0.35)
        n_skin = np.stack([n_skin_x, n_skin_y, np.ones_like(n_skin_x)], axis=2)
        n_skin /= np.maximum(np.linalg.norm(n_skin, axis=2, keepdims=True), 1e-6)
        surf_n = np.where(is_eye_visible[:, :, None], n_eye, n_skin)

        # Iris / Pupil / Sclera IR albedo (850nm characteristic reflectances)
        pupil_r = eye.pupil_diameter_mm * 0.5
        # Project cornea/iris point onto iris plane perpendicular to gaze
        rel_g = p_eye - cornea_center.astype(np.float32)[None, None, :]
        ix = np.tensordot(rel_g, g_right.astype(np.float32), axes=([2], [0]))
        iy = np.tensordot(rel_g, g_up.astype(np.float32), axes=([2], [0]))
        r_iris = np.hypot(ix, iy)
        ang_iris = np.arctan2(iy, ix)

        # Smooth anti-aliased pupil edge & limbus transition
        pupil_alpha = np.clip((r_iris - pupil_r) / 0.18 + 0.5, 0.0, 1.0)
        limbus_alpha = np.clip((r_iris - eye.limbus_radius_mm) / 0.35 + 0.5, 0.0, 1.0)

        # Procedural radial iris fibers (high contrast in NIR)
        iris_tex = (
            0.33
            + 0.055 * np.sin(24.0 * ang_iris + 0.8 * r_iris)
            + 0.035 * np.cos(41.0 * ang_iris - 1.2 * r_iris)
            - 0.06 * np.clip((r_iris - pupil_r) / max(eye.limbus_radius_mm - pupil_r, 0.5), 0.0, 1.0)
        )
        # Dark pupil (~0.035), textured iris (~0.32), bright IR sclera (~0.72)
        eye_albedo = 0.035 * (1.0 - pupil_alpha) + iris_tex * pupil_alpha
        eye_albedo = eye_albedo * (1.0 - limbus_alpha) + 0.72 * limbus_alpha

        # Subtle eyelid crease & skin shading
        lid_dist = np.minimum(np.abs(y_for_lid - y_up), np.abs(y_for_lid - y_lo))
        eyelash_shadow = 1.0 - 0.55 * np.exp(-((lid_dist / 0.65) ** 2))
        skin_albedo = 0.54 * np.where(inside_fissure, 1.0, eyelash_shadow)
        albedo = np.where(is_eye_visible, eye_albedo, skin_albedo)

        # 5) Diffuse IR LED illumination (low-frequency Lambertian irradiance on 4x strided grid -> fast real-time)
        active_leds = [led for led in leds if led.enabled]
        if active_leds:
            stride = 4 if (self.h >= 128 and self.w >= 128) else 1
            sp_sub = surf_p[::stride, ::stride]
            sn_sub = surf_n[::stride, ::stride]
            irrad_sub = np.full(sp_sub.shape[:2], eye.ambient_ir, dtype=np.float32)
            led_scale = np.float32(0.85 / max(len(active_leds), 1))
            for led in active_leds:
                l_pos = np.array(led.position_mm, dtype=np.float32)
                to_l = l_pos[None, None, :] - sp_sub
                dist2 = np.sum(to_l * to_l, axis=2) + np.float32(1e-4)
                inv_dist = 1.0 / np.sqrt(dist2)
                ndotl = np.maximum(
                    np.float32(0.0),
                    (sn_sub[:, :, 0] * to_l[:, :, 0]
                     + sn_sub[:, :, 1] * to_l[:, :, 1]
                     + sn_sub[:, :, 2] * to_l[:, :, 2]) * inv_dist,
                )
                atten = np.minimum(np.float32(484.0) / dist2, np.float32(2.2))
                irrad_sub += (led_scale * np.float32(led.intensity)) * ndotl * atten

            if stride > 1:
                from scipy.ndimage import zoom

                irrad = zoom(
                    irrad_sub,
                    (self.h / irrad_sub.shape[0], self.w / irrad_sub.shape[1]),
                    order=1,
                ).astype(np.float32)
                # Ensure exact shape match
                irrad = irrad[: self.h, : self.w]
            else:
                irrad = irrad_sub
            ir_img = albedo * irrad
        else:
            ir_img = np.float32(eye.ambient_ir) * albedo

        # Darken upper eyelid cast shadow slightly on eyeball near top lid
        top_shadow = np.where(
            is_eye_visible,
            1.0 - 0.25 * np.exp(-np.maximum(0.0, y_up - y_for_lid) / 1.2),
            1.0,
        )
        ir_img = np.clip(ir_img * top_shadow, 0.0, 1.0)

        # 6) Exact analytical 3D Purkinje P1 Corneal Glint rendering & GT extraction (FR-2.4, FR-2.6)
        glint_records: list[GlintRecord] = []
        gu = np.arange(self.w, dtype=np.float32)[None, :]
        gv = np.arange(self.h, dtype=np.float32)[:, None]

        for led in leds:
            if not led.enabled:
                glint_records.append(GlintRecord(led.led_id, False, False, None, None))
                continue

            l_pos_64 = np.array(led.position_mm, dtype=np.float64)
            vis, p_glint = solve_corneal_p1_glint(
                led_pos=l_pos_64,
                cam_pos=self.ep_pos,
                cornea_center=cornea_center,
                cornea_radius=eye.cornea_radius_mm,
                gaze_axis=gaze,
                limbus_radius=eye.limbus_radius_mm,
                eye_center=eye_center,
                eyelid_openness=eye.eyelid_openness,
            )
            if not vis or p_glint is None:
                glint_records.append(GlintRecord(led.led_id, True, False, None, None))
                continue

            # Check LED emission cone
            led_aim = np.array(led.direction, dtype=np.float64)
            led_aim /= max(float(np.linalg.norm(led_aim)), 1e-9)
            to_p = p_glint - l_pos_64
            to_p /= max(float(np.linalg.norm(to_p)), 1e-9)
            cos_emit = float(np.dot(led_aim, to_p))
            if cos_emit < math.cos(math.radians(min(89.0, led.fwhm_deg))):
                glint_records.append(GlintRecord(led.led_id, True, False, None, None))
                continue

            uv = self.project_3d_to_ideal_uv(p_glint[None, :])[0]
            u_g, v_g = float(uv[0]), float(uv[1])
            glint_records.append(
                GlintRecord(
                    led_id=led.led_id,
                    enabled=True,
                    visible_on_cornea=True,
                    cornea_point_3d_mm=(float(p_glint[0]), float(p_glint[1]), float(p_glint[2])),
                    ideal_uv=(u_g, v_g),
                )
            )

            # Splat bright specular P1 Glint (finite LED angular footprint) onto ideal IR image
            if -10.0 <= u_g < self.w + 10.0 and -10.0 <= v_g < self.h + 10.0:
                rad = int(math.ceil(4.0 * glint_sigma_px)) + 1
                x0, x1 = max(0, int(u_g) - rad), min(self.w, int(u_g) + rad + 1)
                y0, y1 = max(0, int(v_g) - rad), min(self.h, int(v_g) + rad + 1)
                if x1 > x0 and y1 > y0:
                    dx = gu[:, x0:x1] - np.float32(u_g)
                    dy = gv[y0:y1, :] - np.float32(v_g)
                    # High dynamic range specular glint (clamped cleanly after optics/sensor)
                    spot = np.float32(1.65 * led.intensity) * np.exp(
                        -(dx * dx + dy * dy) / np.float32(2.0 * glint_sigma_px * glint_sigma_px)
                    )
                    ir_img[y0:y1, x0:x1] = np.minimum(ir_img[y0:y1, x0:x1] + spot, np.float32(2.2))

        # 7) Ground-truth pupil center & 3D contour projection
        iris_plane_center = cornea_center + math.sqrt(
            max(0.1, eye.cornea_radius_mm ** 2 - eye.limbus_radius_mm ** 2)
        ) * gaze
        pupil_center_uv_arr = self.project_3d_to_ideal_uv(iris_plane_center[None, :])[0]
        pupil_center_uv = (float(pupil_center_uv_arr[0]), float(pupil_center_uv_arr[1]))

        thetas = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
        contour_3d = (
            iris_plane_center[None, :]
            + (pupil_r * np.cos(thetas))[:, None] * g_right[None, :]
            + (pupil_r * np.sin(thetas))[:, None] * g_up[None, :]
        )
        pupil_contour_uv = self.project_3d_to_ideal_uv(contour_3d).astype(np.float32)

        return RenderedEyeScene(
            ir_image=ir_img.astype(np.float32),
            depth_map_mm=depth_map,
            glints=glint_records,
            pupil_center_ideal_uv=pupil_center_uv,
            pupil_contour_ideal_uv=pupil_contour_uv,
            cornea_apex_3d_mm=(float(cornea_apex[0]), float(cornea_apex[1]), float(cornea_apex[2])),
        )

    def render_chessboard_target(
        self,
        squares: int = 10,
        board_size_mm: float = 42.0,
        offset_xyz_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
        tilt_yaw_deg: float = 0.0,
        tilt_pitch_deg: float = 0.0,
        show_numbers: bool = True,
    ) -> "ChessboardScene":
        """Render a physical 3D NxN chessboard target placed at the Eye position (default 10x10, 42mm > IR FOV).

        Includes crisp high-contrast numbers 1..N^2 (1..100) rendered directly in physical 3D
        object space so digits undergo authentic oblique perspective, Pancake nonlinear
        distortion, asymmetric SVD PSF blur, and relative illumination vignetting.
        """
        ox, oy, oz = offset_xyz_mm
        center = np.array([ox, oy, oz], dtype=np.float64)
        normal = _gaze_direction(tilt_yaw_deg, tilt_pitch_deg)
        ref_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        b_right = np.cross(ref_up, normal)
        if np.linalg.norm(b_right) < 1e-6:
            b_right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        b_right /= np.linalg.norm(b_right)
        b_up = np.cross(normal, b_right)

        d = self.ray_dirs.astype(np.float64)
        ro = self.ep_pos
        denom = np.tensordot(d, normal, axes=([2], [0]))
        denom_safe = np.where(np.abs(denom) > 1e-6, denom, -1e-6)
        t = float(np.dot(center - ro, normal)) / denom_safe
        hit = t > 0.0
        p = ro[None, None, :] + np.where(hit, t, 50.0)[:, :, None] * d
        rel = p - center[None, None, :]
        bx = np.tensordot(rel, b_right, axes=([2], [0]))
        by = np.tensordot(rel, b_up, axes=([2], [0]))

        half = board_size_mm * 0.5
        cell = board_size_mm / float(squares)
        in_board = hit & (np.abs(bx) <= half) & (np.abs(by) <= half)
        in_border = hit & (np.abs(bx) <= half + cell * 0.45) & (np.abs(by) <= half + cell * 0.45)

        # Sample cached high-resolution numbered physical chessboard texture (1..squares^2).
        # Align digit orientation to read upright & left-to-right in the camera image
        # (compensating for refractive lens 180-deg image inversion when fx < 0 or fy < 0).
        tex = _build_numbered_chessboard_texture(squares, show_numbers=show_numbers)
        tex_h, tex_w = tex.shape
        if self.fx < 0.0:
            u_tex = ((half - bx) / board_size_mm) * (tex_w - 1)
        else:
            u_tex = ((bx + half) / board_size_mm) * (tex_w - 1)
        if self.fy < 0.0:
            v_tex = ((by + half) / board_size_mm) * (tex_h - 1)
        else:
            v_tex = ((half - by) / board_size_mm) * (tex_h - 1)

        u_c = np.clip(u_tex, 0.0, tex_w - 1.001)
        v_c = np.clip(v_tex, 0.0, tex_h - 1.001)
        u0 = u_c.astype(np.int32)
        v0 = v_c.astype(np.int32)
        du = (u_c - u0).astype(np.float32)
        dv = (v_c - v0).astype(np.float32)
        sampled = (
            tex[v0, u0] * (1.0 - du) * (1.0 - dv)
            + tex[v0, u0 + 1] * du * (1.0 - dv)
            + tex[v0 + 1, u0] * (1.0 - du) * dv
            + tex[v0 + 1, u0 + 1] * du * dv
        )

        ir_img = np.full((self.h, self.w), 0.14, dtype=np.float32)
        ir_img = np.where(in_border, np.float32(0.86), ir_img)
        ir_img = np.where(in_board, sampled, ir_img)

        # Subtle center crosshair fiducial at (0, 0) on the chessboard
        near_cross = in_board & (
            ((np.abs(bx) < cell * 0.04) & (np.abs(by) < cell * 0.30))
            | ((np.abs(by) < cell * 0.04) & (np.abs(bx) < cell * 0.30))
        )
        ir_img = np.where(near_cross, np.float32(0.55), ir_img)

        # Compute exact 3D and ideal 2D pixel coordinates of all (squares-1)x(squares-1) internal corners
        n_int = squares - 1
        coords_1d = np.linspace(-half + cell, half - cell, n_int)
        gx, gy = np.meshgrid(coords_1d, coords_1d[::-1])  # top (+Y) to bottom (-Y)
        corners_3d = (
            center[None, None, :]
            + gx[:, :, None] * b_right[None, None, :]
            + gy[:, :, None] * b_up[None, None, :]
        )
        corners_uv = self.project_3d_to_ideal_uv(corners_3d.reshape(-1, 3)).reshape(n_int, n_int, 2)
        fov_cov = float(np.mean(in_board))

        return ChessboardScene(
            ir_image=ir_img,
            depth_map_mm=np.where(hit, t, 50.0).astype(np.float32),
            corners_ideal_uv=corners_uv.astype(np.float32),
            corners_3d_mm=corners_3d.astype(np.float32),
            squares=squares,
            board_size_mm=board_size_mm,
            show_numbers=show_numbers,
            fov_coverage_ratio=fov_cov,
        )


def _load_bold_font(size_px: int):
    """Load a crisp bold TrueType font for physical chessboard numbering (1..100)."""
    from PIL import ImageFont

    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    )
    for fp in candidates:
        try:
            return ImageFont.truetype(fp, size=size_px)
        except OSError:
            continue
    return ImageFont.load_default(size=size_px)


_CHESS_TEXTURE_CACHE: dict[tuple[int, bool, int], np.ndarray] = {}


def _build_numbered_chessboard_texture(
    squares: int = 10,
    show_numbers: bool = True,
    cell_px: int = 128,
) -> np.ndarray:
    """Build and cache a crisp high-resolution NxN chessboard texture with numbers 1..N^2."""
    key = (squares, show_numbers, cell_px)
    cached = _CHESS_TEXTURE_CACHE.get(key)
    if cached is not None:
        return cached

    from PIL import Image, ImageDraw

    size = squares * cell_px
    img = Image.new("L", (size, size), color=20)
    draw = ImageDraw.Draw(img)

    font_2d = _load_bold_font(int(cell_px * 0.44))
    font_3d = _load_bold_font(int(cell_px * 0.36))

    for row in range(squares):
        for col in range(squares):
            is_white = ((row + col) % 2) == 0
            bg = 236 if is_white else 20
            fg = 18 if is_white else 242
            x0, y0 = col * cell_px, row * cell_px
            x1, y1 = x0 + cell_px, y0 + cell_px
            draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=bg)
            if show_numbers:
                num = row * squares + col + 1
                txt = str(num)
                fnt = font_3d if num >= 100 else font_2d
                cx, cy = x0 + cell_px * 0.5, y0 + cell_px * 0.5
                draw.text((cx, cy), txt, fill=fg, font=fnt, anchor="mm")

    arr = (np.asarray(img, dtype=np.float32) / 255.0).copy()
    _CHESS_TEXTURE_CACHE[key] = arr
    return arr


@dataclass
class ChessboardScene:
    """Output bundle for a physical 3D NxN chessboard calibration target placed at the Eye plane."""

    ir_image: np.ndarray  # (H, W) float32 ideal pre-optics view
    depth_map_mm: np.ndarray  # (H, W) float32
    corners_ideal_uv: np.ndarray  # (N-1, N-1, 2) float32
    corners_3d_mm: np.ndarray  # (N-1, N-1, 3) float32
    squares: int = 10
    board_size_mm: float = 38.0
    show_numbers: bool = True
    fov_coverage_ratio: float = 1.0

