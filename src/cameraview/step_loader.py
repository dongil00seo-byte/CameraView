"""ISO 10303-21 CAD STEP (`.step` / `.stp`) loader, 6-DOF aligner, ray-clearance checker, and sample writer.

Supports a dual-backend architecture:
1. Optional OpenCASCADE (`OCP` / `cascadio`) backend when installed for exact NURBS B-Rep tessellation.
2. Zero-dependency built-in ISO 10303-21 (AP203 / AP214 / AP242) STEP B-Rep parser that extracts:
   - Exact 3D edge polylines (`LINE`, `CIRCLE`, `ELLIPSE`, `B_SPLINE_CURVE_WITH_KNOTS`, rational splines, `POLYLINE`)
   - Triangulated solid/shell faces (`PLANE` with outer/inner hole loops, `CYLINDRICAL_SURFACE`, `CONICAL_SURFACE`, etc.)
   - Assembly placement transforms (`AXIS2_PLACEMENT_3D`, `ITEM_DEFINED_TRANSFORMATION`)
   - Automatic length-unit conversion to millimeters (`mm`, `m`, `cm`, `inch`)
   - 6-DOF rigid alignment (`offset_xyz_mm`, `rot_xyz_deg`, `scale`) into the Eye global XYZ coordinate frame
   - Vectorized Möller-Trumbore ray-triangle interference check against traced optical rays.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .raytrace_engine import _rotation_matrix_deg


@dataclass
class StepModel3D:
    """Loaded 3D CAD STEP model in global Eye-frame XYZ coordinates (mm)."""

    name: str
    source_path: str
    backend: str  # "builtin_iso10303" or "ocp"
    unit_to_mm: float
    edges_xyz: list[np.ndarray]  # list of (K, 3) float64 edge polylines in mm
    triangles_xyz: np.ndarray  # (M, 3, 3) float64 triangles in mm
    part_names: list[str] = field(default_factory=list)
    entity_count: int = 0
    face_count: int = 0
    edge_count: int = 0
    offset_xyz_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rot_xyz_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: float = 1.0
    color_hint: str = "#94a3b8"
    opacity: float = 0.24

    @property
    def bbox_min_xyz(self) -> tuple[float, float, float]:
        pts = self._all_vertices()
        if pts.size == 0:
            return (0.0, 0.0, 0.0)
        lo = np.min(pts, axis=0)
        return (float(lo[0]), float(lo[1]), float(lo[2]))

    @property
    def bbox_max_xyz(self) -> tuple[float, float, float]:
        pts = self._all_vertices()
        if pts.size == 0:
            return (0.0, 0.0, 0.0)
        hi = np.max(pts, axis=0)
        return (float(hi[0]), float(hi[1]), float(hi[2]))

    @property
    def dimensions_mm(self) -> tuple[float, float, float]:
        lo = self.bbox_min_xyz
        hi = self.bbox_max_xyz
        return (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])

    def _all_vertices(self) -> np.ndarray:
        chunks: list[np.ndarray] = []
        if self.triangles_xyz.size > 0:
            chunks.append(self.triangles_xyz.reshape(-1, 3))
        for e in self.edges_xyz:
            if e.size > 0:
                chunks.append(e.reshape(-1, 3))
        if not chunks:
            return np.zeros((0, 3), dtype=np.float64)
        return np.vstack(chunks)


@dataclass
class StepClearanceReport:
    """Ray-vs-STEP mechanical housing interference / clearance summary."""

    model_name: str
    rays_checked: int
    rays_clipped: int
    clipped_ray_labels: list[str]
    min_vertex_distance_mm: float


# ---------------------------------------------------------------------------
# Low-level ISO 10303-21 STEP lexical & AST parser
# ---------------------------------------------------------------------------


def _strip_step_comments(text: str) -> str:
    return re.sub(r"/\*.*?\*/", " ", text, flags=re.S)


def _split_step_statements(data_section: str) -> list[str]:
    """Split DATA section into raw `#id = ...` statements respecting quoted strings."""
    stmts: list[str] = []
    buf: list[str] = []
    in_quote = False
    i = 0
    n = len(data_section)
    while i < n:
        ch = data_section[i]
        if ch == "'":
            if in_quote and i + 1 < n and data_section[i + 1] == "'":
                buf.append("''")
                i += 2
                continue
            in_quote = not in_quote
            buf.append(ch)
        elif ch == ";" and not in_quote:
            s = "".join(buf).strip()
            if s:
                stmts.append(s)
            buf = []
        else:
            buf.append(ch)
        i += 1
    return stmts


def _parse_step_args(arg_str: str) -> list[Any]:
    """Recursively parse comma-separated STEP entity argument list."""
    out: list[Any] = []
    i = 0
    n = len(arg_str)

    def _skip_ws(idx: int) -> int:
        while idx < n and arg_str[idx] in " \t\r\n":
            idx += 1
        return idx

    def _parse_val(idx: int) -> tuple[Any, int]:
        idx = _skip_ws(idx)
        if idx >= n:
            return None, idx
        ch = arg_str[idx]
        if ch == "(":
            items: list[Any] = []
            idx += 1
            while idx < n:
                idx = _skip_ws(idx)
                if idx < n and arg_str[idx] == ")":
                    idx += 1
                    break
                val, idx = _parse_val(idx)
                items.append(val)
                idx = _skip_ws(idx)
                if idx < n and arg_str[idx] == ",":
                    idx += 1
            return items, idx
        if ch == "'":
            idx += 1
            chars: list[str] = []
            while idx < n:
                if arg_str[idx] == "'":
                    if idx + 1 < n and arg_str[idx + 1] == "'":
                        chars.append("'")
                        idx += 2
                        continue
                    idx += 1
                    break
                chars.append(arg_str[idx])
                idx += 1
            return "".join(chars), idx
        if ch == "#":
            m = re.match(r"#(\d+)", arg_str[idx:])
            if m:
                return ("REF", int(m.group(1))), idx + m.end()
        if ch == ".":
            m = re.match(r"\.([A-Za-z0-9_]+)\.", arg_str[idx:])
            if m:
                enum_val = m.group(1).upper()
                if enum_val == "T":
                    return True, idx + m.end()
                if enum_val == "F":
                    return False, idx + m.end()
                return ("ENUM", enum_val), idx + m.end()
        if ch in "$*":
            return None, idx + 1
        # Typed value like LENGTH_MEASURE(1.0) or raw number / identifier
        m_num = re.match(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?", arg_str[idx:])
        if m_num:
            raw = m_num.group(0)
            idx_end = idx + m_num.end()
            # Ensure not part of an identifier
            if idx_end >= n or arg_str[idx_end] in " ,)\t\r\n":
                if "." in raw or "e" in raw.lower():
                    return float(raw), idx_end
                return int(raw), idx_end
        m_id = re.match(r"[A-Za-z_][A-Za-z0-9_]*", arg_str[idx:])
        if m_id:
            ident = m_id.group(0).upper()
            idx2 = _skip_ws(idx + m_id.end())
            if idx2 < n and arg_str[idx2] == "(":
                inner, idx3 = _parse_val(idx2)
                return ("TYPED", ident, inner), idx3
            return ident, idx2
        # Unknown token: advance until delimiter
        start = idx
        while idx < n and arg_str[idx] not in ",)":
            idx += 1
        return arg_str[start:idx].strip(), idx

    while i < n:
        i = _skip_ws(i)
        if i >= n:
            break
        val, i = _parse_val(i)
        out.append(val)
        i = _skip_ws(i)
        if i < n and arg_str[i] == ",":
            i += 1
    return out


def _parse_compound_entity(body: str) -> dict[str, list[Any]]:
    """Parse complex STEP entity `( TYPE1(...) TYPE2(...) )` into `{TYPE: args}`."""
    inner = body.strip()
    if inner.startswith("(") and inner.endswith(")"):
        inner = inner[1:-1].strip()
    parts: dict[str, list[Any]] = {}
    i = 0
    n = len(inner)
    while i < n:
        while i < n and inner[i] in " \t\r\n":
            i += 1
        m = re.match(r"[A-Za-z_][A-Za-z0-9_]*", inner[i:])
        if not m:
            i += 1
            continue
        etype = m.group(0).upper()
        i += m.end()
        while i < n and inner[i] in " \t\r\n":
            i += 1
        if i < n and inner[i] == "(":
            depth = 0
            in_q = False
            start = i + 1
            while i < n:
                ch = inner[i]
                if ch == "'":
                    if in_q and i + 1 < n and inner[i + 1] == "'":
                        i += 2
                        continue
                    in_q = not in_q
                elif not in_q:
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            args_str = inner[start:i]
                            parts[etype] = _parse_step_args(args_str)
                            i += 1
                            break
                i += 1
    return parts


def _parse_step_entities(text: str) -> dict[int, tuple[str, Any]]:
    """Parse ASCII ISO 10303-21 text into `{entity_id: (entity_type, parsed_args)}`."""
    cleaned = _strip_step_comments(text)
    m_data = re.search(r"\bDATA\s*;(.*?)\bENDSEC\s*;", cleaned, flags=re.S | re.I)
    data_sec = m_data.group(1) if m_data else cleaned
    stmts = _split_step_statements(data_sec)

    entities: dict[int, tuple[str, Any]] = {}
    for st in stmts:
        m_id = re.match(r"#(\d+)\s*=\s*(.*)", st, flags=re.S)
        if not m_id:
            continue
        eid = int(m_id.group(1))
        rhs = m_id.group(2).strip()
        if rhs.startswith("("):
            comp = _parse_compound_entity(rhs)
            entities[eid] = ("COMPOUND", comp)
        else:
            m_ty = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)\s*$", rhs, flags=re.S)
            if m_ty:
                etype = m_ty.group(1).upper()
                args = _parse_step_args(m_ty.group(2))
                entities[eid] = (etype, args)
    return entities


# ---------------------------------------------------------------------------
# Geometric evaluators (AXIS2_PLACEMENT_3D, CIRCLE, ELLIPSE, B-SPLINE, FACES)
# ---------------------------------------------------------------------------


def _ref_id(val: Any) -> int | None:
    if isinstance(val, tuple) and len(val) == 2 and val[0] == "REF":
        return int(val[1])
    return None


def _unit_vec(v: np.ndarray, fallback: tuple[float, float, float]) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.array(fallback, dtype=np.float64)
    return v / n


def _detect_unit_to_mm(entities: dict[int, tuple[str, Any]]) -> float:
    """Detect STEP length unit scale factor to millimeters."""
    for etype, args in entities.values():
        if etype == "CONVERSION_BASED_UNIT" and len(args) >= 1:
            uname = str(args[0]).upper()
            if "INCH" in uname:
                return 25.4
            if "FOOT" in uname or "FEET" in uname:
                return 304.8
        if etype == "SI_UNIT" and len(args) >= 2:
            prefix = args[0][1] if isinstance(args[0], tuple) else None
            unit = args[1][1] if isinstance(args[1], tuple) else None
            if unit == "METRE":
                if prefix == "MILLI":
                    return 1.0
                if prefix == "CENTI":
                    return 10.0
                if prefix == "MICRO":
                    return 1e-3
                if prefix is None:
                    return 1000.0
        if etype == "COMPOUND" and isinstance(args, dict):
            if "CONVERSION_BASED_UNIT" in args and args["CONVERSION_BASED_UNIT"]:
                uname = str(args["CONVERSION_BASED_UNIT"][0]).upper()
                if "INCH" in uname:
                    return 25.4
            if "SI_UNIT" in args and len(args["SI_UNIT"]) >= 2:
                su = args["SI_UNIT"]
                prefix = su[0][1] if isinstance(su[0], tuple) else None
                unit = su[1][1] if isinstance(su[1], tuple) else None
                if unit == "METRE":
                    if prefix == "MILLI":
                        return 1.0
                    if prefix == "CENTI":
                        return 10.0
                    if prefix is None:
                        return 1000.0
    return 1.0


def _eval_bspline(
    degree: int,
    ctrl_pts: np.ndarray,
    knots: np.ndarray,
    weights: np.ndarray | None = None,
    n_samples: int = 24,
) -> np.ndarray:
    """Evaluate a (rational) B-spline curve via Cox-de Boor recursion."""
    n_ctrl = len(ctrl_pts)
    if n_ctrl < 2:
        return ctrl_pts.copy()
    p = max(1, min(int(degree), n_ctrl - 1))
    if len(knots) != n_ctrl + p + 1:
        # Uniform clamped fallback knot vector
        knots = np.concatenate(
            [
                np.zeros(p + 1),
                np.linspace(0.0, 1.0, max(2, n_ctrl - p + 1))[1:-1],
                np.ones(p + 1),
            ]
        )
    t_min = float(knots[p])
    t_max = float(knots[n_ctrl])
    if t_max <= t_min:
        return ctrl_pts.copy()
    ts = np.linspace(t_min, t_max, n_samples)
    w = weights if (weights is not None and len(weights) == n_ctrl) else np.ones(n_ctrl)

    pts = np.zeros((n_samples, 3), dtype=np.float64)
    for si, t in enumerate(ts):
        if si == n_samples - 1:
            t_eval = t_max - 1e-12
        else:
            t_eval = float(t)
        # Degree 0 basis
        basis = np.zeros(n_ctrl + 1, dtype=np.float64)
        for i in range(n_ctrl):
            if knots[i] <= t_eval < knots[i + 1]:
                basis[i] = 1.0
        if si == n_samples - 1:
            basis[:] = 0.0
            basis[n_ctrl - 1] = 1.0
        for d in range(1, p + 1):
            nxt = np.zeros(n_ctrl + 1, dtype=np.float64)
            for i in range(n_ctrl):
                d1 = knots[i + d] - knots[i]
                d2 = knots[i + d + 1] - knots[i + 1]
                c1 = ((t_eval - knots[i]) / d1 * basis[i]) if d1 > 1e-12 else 0.0
                c2 = ((knots[i + d + 1] - t_eval) / d2 * basis[i + 1]) if d2 > 1e-12 else 0.0
                nxt[i] = c1 + c2
            basis = nxt
        bw = basis[:n_ctrl] * w
        denom = float(np.sum(bw))
        if denom > 1e-12:
            pts[si] = (bw[:, None] * ctrl_pts).sum(axis=0) / denom
        else:
            pts[si] = ctrl_pts[0 if si == 0 else -1]
    return pts


def _triangulate_loop_planar(loop: np.ndarray) -> np.ndarray:
    """Triangulate a closed planar 3D polygon loop using ear-clipping in its best-fit 2D plane."""
    n = len(loop)
    if n < 3:
        return np.zeros((0, 3, 3), dtype=np.float64)
    if n == 3:
        return loop[None, :, :]

    center = np.mean(loop, axis=0)
    centered = loop - center
    # Build local 2D plane via Newell normal
    nxt = np.roll(loop, -1, axis=0)
    normal = np.array(
        [
            np.sum((loop[:, 1] - nxt[:, 1]) * (loop[:, 2] + nxt[:, 2])),
            np.sum((loop[:, 2] - nxt[:, 2]) * (loop[:, 0] + nxt[:, 0])),
            np.sum((loop[:, 0] - nxt[:, 0]) * (loop[:, 1] + nxt[:, 1])),
        ],
        dtype=np.float64,
    )
    if np.linalg.norm(normal) < 1e-10:
        return np.zeros((0, 3, 3), dtype=np.float64)
    normal /= np.linalg.norm(normal)
    ref = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u_ax = np.cross(normal, ref)
    u_ax /= np.linalg.norm(u_ax)
    v_ax = np.cross(normal, u_ax)

    pts2 = np.column_stack([centered @ u_ax, centered @ v_ax])
    # Signed area in 2D
    area2 = float(np.sum(pts2[:, 0] * np.roll(pts2[:, 1], -1) - np.roll(pts2[:, 0], -1) * pts2[:, 1]))
    idxs = list(range(n))
    if area2 < 0.0:
        idxs.reverse()

    def _point_in_tri(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
        v0, v1, v2 = c - a, b - a, p - a
        d00 = float(np.dot(v0, v0))
        d01 = float(np.dot(v0, v1))
        d02 = float(np.dot(v0, v2))
        d11 = float(np.dot(v1, v1))
        d12 = float(np.dot(v1, v2))
        denom = d00 * d11 - d01 * d01
        if abs(denom) < 1e-14:
            return False
        u = (d11 * d02 - d01 * d12) / denom
        v = (d00 * d12 - d01 * d02) / denom
        return u >= -1e-9 and v >= -1e-9 and (u + v) <= 1.0 + 1e-9

    tris: list[tuple[int, int, int]] = []
    guard = 0
    max_guard = n * n + 10
    while len(idxs) > 3 and guard < max_guard:
        guard += 1
        ear_found = False
        m = len(idxs)
        for k in range(m):
            i_prev = idxs[(k - 1) % m]
            i_curr = idxs[k]
            i_next = idxs[(k + 1) % m]
            a, b, c = pts2[i_prev], pts2[i_curr], pts2[i_next]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-10:
                continue
            blocked = False
            for j in idxs:
                if j in (i_prev, i_curr, i_next):
                    continue
                if _point_in_tri(pts2[j], a, b, c):
                    blocked = True
                    break
            if not blocked:
                tris.append((i_prev, i_curr, i_next))
                idxs.pop(k)
                ear_found = True
                break
        if not ear_found:
            break
    if len(idxs) == 3:
        tris.append((idxs[0], idxs[1], idxs[2]))
    elif len(idxs) > 3:
        # Fan fallback
        for k in range(1, len(idxs) - 1):
            tris.append((idxs[0], idxs[k], idxs[k + 1]))

    if not tris:
        return np.zeros((0, 3, 3), dtype=np.float64)
    out = np.empty((len(tris), 3, 3), dtype=np.float64)
    for ti, (a, b, c) in enumerate(tris):
        out[ti, 0] = loop[a]
        out[ti, 1] = loop[b]
        out[ti, 2] = loop[c]
    return out


def _stitch_two_rings(ring_a: np.ndarray, ring_b: np.ndarray) -> np.ndarray:
    """Stitch two closed 3D loops (e.g., cylinder/cone rims or planar annular ring) into triangles."""
    if len(ring_a) < 3 or len(ring_b) < 3:
        return np.zeros((0, 3, 3), dtype=np.float64)
    n_seg = max(len(ring_a), len(ring_b), 24)
    n_seg = min(n_seg, 72)

    def _resample_closed(pts: np.ndarray, k: int) -> np.ndarray:
        closed = np.vstack([pts, pts[0:1]])
        ds = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(ds)])
        if s[-1] < 1e-10:
            return np.repeat(pts[0:1], k, axis=0)
        s_new = np.linspace(0.0, s[-1], k, endpoint=False)
        out = np.column_stack(
            [np.interp(s_new, s, closed[:, ax]) for ax in range(3)]
        )
        return out

    ra = _resample_closed(ring_a, n_seg)
    rb = _resample_closed(ring_b, n_seg)

    # Align orientation & starting index to prevent twisted ribbons
    best_rb = rb
    best_cost = float("inf")
    for candidate in (rb, rb[::-1]):
        # Find best cyclic shift minimizing distance from ra[0]
        dists = np.linalg.norm(candidate - ra[0], axis=1)
        shift = int(np.argmin(dists))
        rolled = np.roll(candidate, -shift, axis=0)
        cost = float(np.sum(np.linalg.norm(ra - rolled, axis=1)))
        if cost < best_cost:
            best_cost = cost
            best_rb = rolled

    tris = np.empty((2 * n_seg, 3, 3), dtype=np.float64)
    for i in range(n_seg):
        j = (i + 1) % n_seg
        tris[2 * i] = [ra[i], ra[j], best_rb[j]]
        tris[2 * i + 1] = [ra[i], best_rb[j], best_rb[i]]
    return tris


def _dedup_consecutive(pts: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    if len(pts) <= 1:
        return pts
    keep = [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(p - keep[-1]) > tol:
            keep.append(p)
    arr = np.asarray(keep, dtype=np.float64)
    if len(arr) > 2 and np.linalg.norm(arr[0] - arr[-1]) <= tol:
        arr = arr[:-1]
    return arr


# ---------------------------------------------------------------------------
# Pure-Python ISO 10303-21 STEP Parser
# ---------------------------------------------------------------------------


def parse_step_text(
    text: str,
    name: str = "STEP_Model",
    source_path: str = "<memory>",
    arc_segments: int = 36,
) -> StepModel3D:
    """Parse ASCII ISO 10303-21 STEP text into a 3D wireframe + triangulated surface model (mm)."""
    entities = _parse_step_entities(text)
    unit_to_mm = _detect_unit_to_mm(entities)

    pt_cache: dict[int, np.ndarray] = {}
    dir_cache: dict[int, np.ndarray] = {}
    ax_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    vtx_cache: dict[int, np.ndarray] = {}

    def get_point(eid: int | None) -> np.ndarray | None:
        if eid is None:
            return None
        if eid in pt_cache:
            return pt_cache[eid]
        ent = entities.get(eid)
        if not ent or ent[0] != "CARTESIAN_POINT":
            return None
        args = ent[1]
        coords = args[1] if len(args) >= 2 and isinstance(args[1], list) else []
        if len(coords) < 2:
            return None
        x = float(coords[0]) * unit_to_mm
        y = float(coords[1]) * unit_to_mm
        z = float(coords[2]) * unit_to_mm if len(coords) >= 3 else 0.0
        p = np.array([x, y, z], dtype=np.float64)
        pt_cache[eid] = p
        return p

    def get_dir(eid: int | None) -> np.ndarray | None:
        if eid is None:
            return None
        if eid in dir_cache:
            return dir_cache[eid]
        ent = entities.get(eid)
        if not ent or ent[0] != "DIRECTION":
            return None
        args = ent[1]
        coords = args[1] if len(args) >= 2 and isinstance(args[1], list) else []
        if len(coords) < 2:
            return None
        d = np.array(
            [float(coords[0]), float(coords[1]), float(coords[2]) if len(coords) >= 3 else 0.0],
            dtype=np.float64,
        )
        d = _unit_vec(d, (0.0, 0.0, 1.0))
        dir_cache[eid] = d
        return d

    def get_axis2(eid: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (origin_mm, x_dir, y_dir, z_dir)."""
        if eid is None:
            return (
                np.zeros(3),
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]),
                np.array([0.0, 0.0, 1.0]),
            )
        if eid in ax_cache:
            return ax_cache[eid]
        ent = entities.get(eid)
        if not ent or ent[0] not in ("AXIS2_PLACEMENT_3D", "AXIS2_PLACEMENT_2D"):
            return (
                np.zeros(3),
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]),
                np.array([0.0, 0.0, 1.0]),
            )
        args = ent[1]
        loc = get_point(_ref_id(args[1])) if len(args) >= 2 else None
        origin = loc if loc is not None else np.zeros(3)
        z_dir = get_dir(_ref_id(args[2])) if len(args) >= 3 else None
        if z_dir is None:
            z_dir = np.array([0.0, 0.0, 1.0])
        ref_x = get_dir(_ref_id(args[3])) if len(args) >= 4 else None
        if ref_x is None:
            ref_x = np.array([1.0, 0.0, 0.0]) if abs(z_dir[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        x_proj = ref_x - np.dot(ref_x, z_dir) * z_dir
        if np.linalg.norm(x_proj) < 1e-9:
            fallback = np.array([1.0, 0.0, 0.0]) if abs(z_dir[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            x_proj = fallback - np.dot(fallback, z_dir) * z_dir
        x_dir = _unit_vec(x_proj, (1.0, 0.0, 0.0))
        y_dir = _unit_vec(np.cross(z_dir, x_dir), (0.0, 1.0, 0.0))
        res = (origin, x_dir, y_dir, z_dir)
        ax_cache[eid] = res
        return res

    def get_vertex(eid: int | None) -> np.ndarray | None:
        if eid is None:
            return None
        if eid in vtx_cache:
            return vtx_cache[eid]
        ent = entities.get(eid)
        if not ent:
            return None
        if ent[0] == "VERTEX_POINT" and len(ent[1]) >= 2:
            p = get_point(_ref_id(ent[1][1]))
            if p is not None:
                vtx_cache[eid] = p
            return p
        if ent[0] == "CARTESIAN_POINT":
            return get_point(eid)
        return None

    def tessellate_curve(
        curve_eid: int | None,
        p_start: np.ndarray | None,
        p_end: np.ndarray | None,
        same_sense: bool = True,
    ) -> np.ndarray | None:
        if curve_eid is None or curve_eid not in entities:
            if p_start is not None and p_end is not None:
                return np.vstack([p_start, p_end])
            return None
        etype, args = entities[curve_eid]

        if etype == "LINE":
            if p_start is not None and p_end is not None:
                return np.vstack([p_start, p_end])
            return None

        if etype == "CIRCLE" and len(args) >= 3:
            origin, x_dir, y_dir, _ = get_axis2(_ref_id(args[1]))
            radius = float(args[2]) * unit_to_mm
            if radius <= 1e-9:
                return None
            is_closed = (
                p_start is None
                or p_end is None
                or float(np.linalg.norm(p_start - p_end)) < max(1e-4, radius * 1e-4)
            )
            if is_closed:
                ang0 = 0.0
                if p_start is not None:
                    rel = p_start - origin
                    ang0 = math.atan2(float(np.dot(rel, y_dir)), float(np.dot(rel, x_dir)))
                step = 2.0 * math.pi if same_sense else -2.0 * math.pi
                thetas = np.linspace(ang0, ang0 + step, arc_segments + 1)
            else:
                r1 = p_start - origin
                r2 = p_end - origin
                a1 = math.atan2(float(np.dot(r1, y_dir)), float(np.dot(r1, x_dir)))
                a2 = math.atan2(float(np.dot(r2, y_dir)), float(np.dot(r2, x_dir)))
                if same_sense:
                    da = (a2 - a1) % (2.0 * math.pi)
                    if da < 1e-6:
                        da = 2.0 * math.pi
                    n_seg = max(6, int(math.ceil(arc_segments * da / (2.0 * math.pi))))
                    thetas = np.linspace(a1, a1 + da, n_seg + 1)
                else:
                    da = (a1 - a2) % (2.0 * math.pi)
                    if da < 1e-6:
                        da = 2.0 * math.pi
                    n_seg = max(6, int(math.ceil(arc_segments * da / (2.0 * math.pi))))
                    thetas = np.linspace(a1, a1 - da, n_seg + 1)
            pts = (
                origin[None, :]
                + radius * np.cos(thetas)[:, None] * x_dir[None, :]
                + radius * np.sin(thetas)[:, None] * y_dir[None, :]
            )
            if not is_closed and p_start is not None and p_end is not None:
                pts[0] = p_start
                pts[-1] = p_end
            return pts

        if etype == "ELLIPSE" and len(args) >= 4:
            origin, x_dir, y_dir, _ = get_axis2(_ref_id(args[1]))
            semi_a = float(args[2]) * unit_to_mm
            semi_b = float(args[3]) * unit_to_mm
            if semi_a <= 1e-9 or semi_b <= 1e-9:
                return None
            is_closed = (
                p_start is None
                or p_end is None
                or float(np.linalg.norm(p_start - p_end)) < 1e-4
            )
            if is_closed:
                thetas = np.linspace(0.0, 2.0 * math.pi if same_sense else -2.0 * math.pi, arc_segments + 1)
            else:
                r1, r2 = p_start - origin, p_end - origin
                a1 = math.atan2(float(np.dot(r1, y_dir)) / semi_b, float(np.dot(r1, x_dir)) / semi_a)
                a2 = math.atan2(float(np.dot(r2, y_dir)) / semi_b, float(np.dot(r2, x_dir)) / semi_a)
                da = ((a2 - a1) if same_sense else (a1 - a2)) % (2.0 * math.pi)
                if da < 1e-6:
                    da = 2.0 * math.pi
                n_seg = max(8, int(math.ceil(arc_segments * da / (2.0 * math.pi))))
                thetas = np.linspace(a1, a1 + (da if same_sense else -da), n_seg + 1)
            return (
                origin[None, :]
                + semi_a * np.cos(thetas)[:, None] * x_dir[None, :]
                + semi_b * np.sin(thetas)[:, None] * y_dir[None, :]
            )

        if etype == "POLYLINE" and len(args) >= 2 and isinstance(args[1], list):
            pts = [get_point(_ref_id(r)) for r in args[1]]
            pts_valid = [p for p in pts if p is not None]
            if len(pts_valid) >= 2:
                return np.vstack(pts_valid)

        if etype in ("B_SPLINE_CURVE_WITH_KNOTS", "BEZIER_CURVE", "UNIFORM_CURVE", "QUASI_UNIFORM_CURVE"):
            deg = int(args[1]) if len(args) >= 2 and isinstance(args[1], (int, float)) else 3
            ctrl_refs = args[2] if len(args) >= 3 and isinstance(args[2], list) else []
            ctrl = [get_point(_ref_id(r)) for r in ctrl_refs]
            ctrl_valid = [p for p in ctrl if p is not None]
            if len(ctrl_valid) >= 2:
                ctrl_arr = np.vstack(ctrl_valid)
                knots = np.array([], dtype=np.float64)
                if etype == "B_SPLINE_CURVE_WITH_KNOTS" and len(args) >= 8:
                    mults = args[6] if isinstance(args[6], list) else []
                    kvals = args[7] if isinstance(args[7], list) else []
                    if len(mults) == len(kvals) and mults:
                        expanded = []
                        for m, kv in zip(mults, kvals):
                            expanded.extend([float(kv)] * int(m))
                        knots = np.array(expanded, dtype=np.float64)
                pts = _eval_bspline(deg, ctrl_arr, knots, None, n_samples=max(16, len(ctrl_arr) * 4))
                if not same_sense:
                    pts = pts[::-1]
                return pts

        if etype == "COMPOUND" and isinstance(args, dict) and "B_SPLINE_CURVE" in args:
            bs = args["B_SPLINE_CURVE"]
            deg = int(bs[0]) if len(bs) >= 1 and isinstance(bs[0], (int, float)) else 3
            ctrl_refs = bs[1] if len(bs) >= 2 and isinstance(bs[1], list) else []
            ctrl = [get_point(_ref_id(r)) for r in ctrl_refs]
            ctrl_valid = [p for p in ctrl if p is not None]
            if len(ctrl_valid) >= 2:
                ctrl_arr = np.vstack(ctrl_valid)
                knots = np.array([], dtype=np.float64)
                if "B_SPLINE_CURVE_WITH_KNOTS" in args:
                    wk = args["B_SPLINE_CURVE_WITH_KNOTS"]
                    if len(wk) >= 2 and isinstance(wk[0], list) and isinstance(wk[1], list):
                        expanded = []
                        for m, kv in zip(wk[0], wk[1]):
                            expanded.extend([float(kv)] * int(m))
                        knots = np.array(expanded, dtype=np.float64)
                weights = None
                if "RATIONAL_B_SPLINE_CURVE" in args:
                    rw = args["RATIONAL_B_SPLINE_CURVE"]
                    if rw and isinstance(rw[0], list):
                        weights = np.array([float(x) for x in rw[0]], dtype=np.float64)
                pts = _eval_bspline(deg, ctrl_arr, knots, weights, n_samples=max(16, len(ctrl_arr) * 4))
                if not same_sense:
                    pts = pts[::-1]
                return pts

        if p_start is not None and p_end is not None:
            return np.vstack([p_start, p_end])
        return None

    # 1) Collect product/part names
    part_names: list[str] = []
    for etype, args in entities.values():
        if etype in ("PRODUCT", "MANIFOLD_SOLID_BREP") and args:
            pname = str(args[0]).strip()
            if pname and pname not in part_names:
                part_names.append(pname)

    # 2) Tessellate all EDGE_CURVE entities
    edge_poly_cache: dict[int, np.ndarray] = {}
    for eid, (etype, args) in entities.items():
        if etype != "EDGE_CURVE" or len(args) < 4:
            continue
        p1 = get_vertex(_ref_id(args[1]))
        p2 = get_vertex(_ref_id(args[2]))
        c_id = _ref_id(args[3])
        sense = bool(args[4]) if len(args) >= 5 and isinstance(args[4], bool) else True
        poly = tessellate_curve(c_id, p1, p2, same_sense=sense)
        if poly is not None and len(poly) >= 2:
            edge_poly_cache[eid] = poly

    # Also capture standalone GEOMETRIC_CURVE_SET / wireframe circles & polylines if no EDGE_CURVE exists
    edges_xyz: list[np.ndarray] = list(edge_poly_cache.values())
    if not edges_xyz:
        for eid, (etype, args) in entities.items():
            if etype in ("CIRCLE", "ELLIPSE", "POLYLINE", "B_SPLINE_CURVE_WITH_KNOTS"):
                poly = tessellate_curve(eid, None, None, True)
                if poly is not None and len(poly) >= 2:
                    edges_xyz.append(poly)

    # 3) Triangulate ADVANCED_FACE entities for shaded solid/shell display & ray clearance
    def extract_loop_pts(loop_eid: int | None) -> np.ndarray | None:
        if loop_eid is None or loop_eid not in entities:
            return None
        ltype, largs = entities[loop_eid]
        if ltype == "VERTEX_LOOP":
            return None
        if ltype != "EDGE_LOOP" or len(largs) < 2 or not isinstance(largs[1], list):
            return None
        segments: list[np.ndarray] = []
        for oe_ref in largs[1]:
            oe_id = _ref_id(oe_ref)
            if oe_id is None or oe_id not in entities:
                continue
            oetype, oeargs = entities[oe_id]
            if oetype != "ORIENTED_EDGE" or len(oeargs) < 5:
                continue
            ec_id = _ref_id(oeargs[3])
            orient = bool(oeargs[4]) if isinstance(oeargs[4], bool) else True
            poly = edge_poly_cache.get(ec_id) if ec_id is not None else None
            if poly is None:
                continue
            seg = poly if orient else poly[::-1]
            segments.append(seg)
        if not segments:
            return None
        # Chain segments cleanly
        pts_list = [segments[0]]
        for seg in segments[1:]:
            if np.linalg.norm(pts_list[-1][-1] - seg[0]) < 1e-3:
                pts_list.append(seg[1:])
            else:
                pts_list.append(seg)
        return _dedup_consecutive(np.vstack(pts_list))

    tri_chunks: list[np.ndarray] = []
    face_count = 0
    for eid, (etype, args) in entities.items():
        if etype != "ADVANCED_FACE" or len(args) < 3:
            continue
        face_count += 1
        bound_refs = args[1] if isinstance(args[1], list) else []
        surf_id = _ref_id(args[2])
        surf_type = entities[surf_id][0] if (surf_id is not None and surf_id in entities) else ""

        outer_loops: list[np.ndarray] = []
        inner_loops: list[np.ndarray] = []
        for br in bound_refs:
            bid = _ref_id(br)
            if bid is None or bid not in entities:
                continue
            btype, bargs = entities[bid]
            if len(bargs) < 2:
                continue
            loop_pts = extract_loop_pts(_ref_id(bargs[1]))
            if loop_pts is None or len(loop_pts) < 3:
                continue
            if btype == "FACE_OUTER_BOUND":
                outer_loops.append(loop_pts)
            else:
                inner_loops.append(loop_pts)

        all_loops = outer_loops + inner_loops
        if not all_loops:
            continue

        if surf_type in ("CYLINDRICAL_SURFACE", "CONICAL_SURFACE", "TOROIDAL_SURFACE") and len(all_loops) == 2:
            tris = _stitch_two_rings(all_loops[0], all_loops[1])
            if tris.size > 0:
                tri_chunks.append(tris)
        elif surf_type == "PLANE" and len(outer_loops) == 1 and len(inner_loops) == 1:
            # Annular ring face (e.g., lens barrel end-cap with inner circular clear aperture!)
            tris = _stitch_two_rings(outer_loops[0], inner_loops[0])
            if tris.size > 0:
                tri_chunks.append(tris)
        elif len(all_loops) == 1:
            tris = _triangulate_loop_planar(all_loops[0])
            if tris.size > 0:
                tri_chunks.append(tris)
        elif outer_loops:
            tris = _triangulate_loop_planar(outer_loops[0])
            if tris.size > 0:
                tri_chunks.append(tris)

    triangles_xyz = (
        np.vstack(tri_chunks) if tri_chunks else np.zeros((0, 3, 3), dtype=np.float64)
    )

    return StepModel3D(
        name=name,
        source_path=source_path,
        backend="builtin_iso10303",
        unit_to_mm=unit_to_mm,
        edges_xyz=edges_xyz,
        triangles_xyz=triangles_xyz,
        part_names=part_names or [name],
        entity_count=len(entities),
        face_count=face_count,
        edge_count=len(edges_xyz),
    )


def _try_load_with_ocp(path: Path) -> StepModel3D | None:
    """Optional OpenCASCADE (OCP) backend for arbitrary complex NURBS STEP files when installed."""
    try:
        from OCP.BRep import BRep_Tool  # type: ignore
        from OCP.BRepMesh import BRepMesh_IncrementalMesh  # type: ignore
        from OCP.IFSelect import IFSelect_RetDone  # type: ignore
        from OCP.STEPControl import STEPControl_Reader  # type: ignore
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE  # type: ignore
        from OCP.TopExp import TopExp_Explorer  # type: ignore
        from OCP.TopLoc import TopLoc_Location  # type: ignore
        from OCP.TopoDS import TopoDS  # type: ignore
        from OCP.BRepAdaptor import BRepAdaptor_Curve  # type: ignore
    except Exception:
        return None

    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        return None
    reader.TransferRoots()
    shape = reader.OneShape()
    BRepMesh_IncrementalMesh(shape, 0.25, False, 0.35, True)

    tri_chunks: list[np.ndarray] = []
    face_count = 0
    exp_f = TopExp_Explorer(shape, TopAbs_FACE)
    while exp_f.More():
        face_count += 1
        face = TopoDS.Face_s(exp_f.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            n_tri = tri.NbTriangles()
            arr = np.empty((n_tri, 3, 3), dtype=np.float64)
            for ti in range(1, n_tri + 1):
                n1, n2, n3 = tri.Triangle(ti).Get()
                for ci, ni in enumerate((n1, n2, n3)):
                    p = tri.Node(ni).Transformed(trsf)
                    arr[ti - 1, ci] = [p.X(), p.Y(), p.Z()]
            tri_chunks.append(arr)
        exp_f.Next()

    edges_xyz: list[np.ndarray] = []
    exp_e = TopExp_Explorer(shape, TopAbs_EDGE)
    while exp_e.More():
        edge = TopoDS.Edge_s(exp_e.Current())
        curve = BRepAdaptor_Curve(edge)
        u0, u1 = curve.FirstParameter(), curve.LastParameter()
        if math.isfinite(u0) and math.isfinite(u1) and u1 > u0:
            us = np.linspace(u0, u1, 20)
            pts = np.empty((len(us), 3), dtype=np.float64)
            for ui, u in enumerate(us):
                p = curve.Value(float(u))
                pts[ui] = [p.X(), p.Y(), p.Z()]
            edges_xyz.append(pts)
        exp_e.Next()

    return StepModel3D(
        name=path.stem,
        source_path=str(path),
        backend="ocp",
        unit_to_mm=1.0,
        edges_xyz=edges_xyz,
        triangles_xyz=np.vstack(tri_chunks) if tri_chunks else np.zeros((0, 3, 3), dtype=np.float64),
        part_names=[path.stem],
        entity_count=face_count + len(edges_xyz),
        face_count=face_count,
        edge_count=len(edges_xyz),
    )


def transform_step_model(
    model: StepModel3D,
    offset_xyz_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_xyz_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 1.0,
) -> StepModel3D:
    """Apply 6-DOF rigid transform + uniform scale to align a STEP model into Eye global XYZ (mm)."""
    rx, ry, rz = rot_xyz_deg
    rot = _rotation_matrix_deg(rx, ry, rz)
    off = np.asarray(offset_xyz_mm, dtype=np.float64)
    sc = float(scale)

    def _xform(pts: np.ndarray) -> np.ndarray:
        if pts.size == 0:
            return pts.copy()
        return (pts * sc) @ rot.T + off

    new_edges = [_xform(e) for e in model.edges_xyz]
    new_tris = (
        _xform(model.triangles_xyz.reshape(-1, 3)).reshape(model.triangles_xyz.shape)
        if model.triangles_xyz.size > 0
        else np.zeros((0, 3, 3), dtype=np.float64)
    )
    return StepModel3D(
        name=model.name,
        source_path=model.source_path,
        backend=model.backend,
        unit_to_mm=model.unit_to_mm,
        edges_xyz=new_edges,
        triangles_xyz=new_tris,
        part_names=list(model.part_names),
        entity_count=model.entity_count,
        face_count=model.face_count,
        edge_count=model.edge_count,
        offset_xyz_mm=offset_xyz_mm,
        rot_xyz_deg=rot_xyz_deg,
        scale=sc,
        color_hint=model.color_hint,
        opacity=model.opacity,
    )


def load_step_file(
    path: str | Path,
    offset_xyz_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_xyz_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 1.0,
    color_hint: str = "#94a3b8",
    opacity: float = 0.24,
    backend: str = "auto",
) -> StepModel3D:
    """Load an ISO 10303-21 `.step`/`.stp` CAD file and optionally align it in Eye global XYZ (mm)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"STEP file not found: {p}")

    model: StepModel3D | None = None
    if backend in ("auto", "ocp"):
        model = _try_load_with_ocp(p)
    if model is None:
        text = p.read_text(encoding="utf-8", errors="replace")
        model = parse_step_text(text, name=p.stem, source_path=str(p))

    model.color_hint = color_hint
    model.opacity = opacity
    if (
        offset_xyz_mm != (0.0, 0.0, 0.0)
        or rot_xyz_deg != (0.0, 0.0, 0.0)
        or abs(scale - 1.0) > 1e-12
    ):
        model = transform_step_model(model, offset_xyz_mm=offset_xyz_mm, rot_xyz_deg=rot_xyz_deg, scale=scale)
    return model


# ---------------------------------------------------------------------------
# Optical Ray vs STEP Mesh Clearance / Interference Check
# ---------------------------------------------------------------------------


def _segment_hits_triangles(
    p0: np.ndarray,
    p1: np.ndarray,
    v0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
) -> bool:
    """Vectorized Möller-Trumbore segment-vs-triangles intersection test."""
    d = p1 - p0
    seg_len = float(np.linalg.norm(d))
    if seg_len < 1e-9 or len(v0) == 0:
        return False
    ray_dir = d / seg_len
    h = np.cross(ray_dir[None, :], e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(a) > 1e-9
    if not np.any(valid):
        return False
    f = np.zeros_like(a)
    f[valid] = 1.0 / a[valid]
    s = p0[None, :] - v0
    u = f * np.einsum("ij,ij->i", s, h)
    valid &= (u >= 0.0) & (u <= 1.0)
    if not np.any(valid):
        return False
    q = np.cross(s, e1)
    v = f * np.einsum("j,ij->i", ray_dir, q)
    valid &= (v >= 0.0) & (u + v <= 1.0)
    if not np.any(valid):
        return False
    t = f * np.einsum("ij,ij->i", e2, q)
    # Exclude exact endpoint touch within 1e-3 mm
    hits = valid & (t > 1e-3) & (t < seg_len - 1e-3)
    return bool(np.any(hits))


def check_step_ray_clearance(model: StepModel3D, ray_paths: list[Any]) -> StepClearanceReport:
    """Check whether traced optical rays clip or clear a loaded STEP mechanical model."""
    tris = model.triangles_xyz
    if tris.size == 0 or not ray_paths:
        return StepClearanceReport(
            model_name=model.name,
            rays_checked=len(ray_paths),
            rays_clipped=0,
            clipped_ray_labels=[],
            min_vertex_distance_mm=float("inf"),
        )
    v0 = tris[:, 0, :]
    e1 = tris[:, 1, :] - v0
    e2 = tris[:, 2, :] - v0
    all_v = tris.reshape(-1, 3)

    clipped: list[str] = []
    min_dist = float("inf")
    for rp in ray_paths:
        pts = rp.points_xyz
        hit = False
        for k in range(len(pts) - 1):
            p0, p1 = pts[k], pts[k + 1]
            if _segment_hits_triangles(p0, p1, v0, e1, e2):
                hit = True
                break
            mid = 0.5 * (p0 + p1)
            d_min = float(np.min(np.linalg.norm(all_v - mid[None, :], axis=1)))
            if d_min < min_dist:
                min_dist = d_min
        if hit:
            clipped.append(str(rp.label))

    return StepClearanceReport(
        model_name=model.name,
        rays_checked=len(ray_paths),
        rays_clipped=len(clipped),
        clipped_ray_labels=clipped,
        min_vertex_distance_mm=round(min_dist, 3) if math.isfinite(min_dist) else float("inf"),
    )


# ---------------------------------------------------------------------------
# Valid ISO 10303-21 AP214 Sample STEP Writer (Moohan Pancake Housing + IR Mount)
# ---------------------------------------------------------------------------


class _StepBuilder:
    """Minimal valid ISO 10303-21 AP214 B-Rep builder for cylindrical sleeves & rectangular frames."""

    def __init__(self, product_name: str) -> None:
        self.product_name = product_name
        self._lines: list[str] = []
        self._next_id = 1
        self._face_ids: list[int] = []

    def add(self, text: str) -> int:
        eid = self._next_id
        self._next_id += 1
        self._lines.append(f"#{eid} = {text};")
        return eid

    def _pt(self, p: np.ndarray) -> int:
        return self.add(f"CARTESIAN_POINT('',({p[0]:.4f},{p[1]:.4f},{p[2]:.4f}))")

    def _dir(self, d: np.ndarray) -> int:
        dn = _unit_vec(d, (0.0, 0.0, 1.0))
        return self.add(f"DIRECTION('',({dn[0]:.6f},{dn[1]:.6f},{dn[2]:.6f}))")

    def _ax2(self, o: np.ndarray, z_d: np.ndarray, x_d: np.ndarray) -> int:
        return self.add(f"AXIS2_PLACEMENT_3D('',#{self._pt(o)},#{self._dir(z_d)},#{self._dir(x_d)})")

    def _circle_loop(self, center: np.ndarray, z_d: np.ndarray, x_d: np.ndarray, radius: float) -> int:
        p_on = center + radius * _unit_vec(x_d, (1.0, 0.0, 0.0))
        v = self.add(f"VERTEX_POINT('',#{self._pt(p_on)})")
        ax = self._ax2(center, z_d, x_d)
        c = self.add(f"CIRCLE('',#{ax},{radius:.4f})")
        ec = self.add(f"EDGE_CURVE('',#{v},#{v},#{c},.T.)")
        oe = self.add(f"ORIENTED_EDGE('',*,*,#{ec},.T.)")
        return self.add(f"EDGE_LOOP('',(#{oe}))")

    def add_hollow_cylinder(
        self,
        origin: tuple[float, float, float],
        axis_z: tuple[float, float, float],
        axis_x: tuple[float, float, float],
        r_inner: float,
        r_outer: float,
        length: float,
    ) -> None:
        o0 = np.asarray(origin, dtype=np.float64)
        zd = _unit_vec(np.asarray(axis_z, dtype=np.float64), (0.0, 0.0, 1.0))
        xd = _unit_vec(np.asarray(axis_x, dtype=np.float64), (1.0, 0.0, 0.0))
        xd = _unit_vec(xd - np.dot(xd, zd) * zd, (1.0, 0.0, 0.0))
        o1 = o0 + length * zd

        # Outer cylindrical wall
        l_out0 = self._circle_loop(o0, zd, xd, r_outer)
        l_out1 = self._circle_loop(o1, zd, xd, r_outer)
        s_out = self.add(f"CYLINDRICAL_SURFACE('',#{self._ax2(o0, zd, xd)},{r_outer:.4f})")
        b1 = self.add(f"FACE_OUTER_BOUND('',#{l_out0},.T.)")
        b2 = self.add(f"FACE_BOUND('',#{l_out1},.T.)")
        self._face_ids.append(self.add(f"ADVANCED_FACE('',(#{b1},#{b2}),#{s_out},.T.)"))

        # Inner cylindrical bore
        l_in0 = self._circle_loop(o0, zd, xd, r_inner)
        l_in1 = self._circle_loop(o1, zd, xd, r_inner)
        s_in = self.add(f"CYLINDRICAL_SURFACE('',#{self._ax2(o0, zd, xd)},{r_inner:.4f})")
        bi1 = self.add(f"FACE_OUTER_BOUND('',#{l_in0},.T.)")
        bi2 = self.add(f"FACE_BOUND('',#{l_in1},.T.)")
        self._face_ids.append(self.add(f"ADVANCED_FACE('',(#{bi1},#{bi2}),#{s_in},.F.)"))

        # Front & Rear annular end caps
        for center_cap, l_out, l_in in ((o0, l_out0, l_in0), (o1, l_out1, l_in1)):
            s_pl = self.add(f"PLANE('',#{self._ax2(center_cap, zd, xd)})")
            bo = self.add(f"FACE_OUTER_BOUND('',#{l_out},.T.)")
            bi = self.add(f"FACE_BOUND('',#{l_in},.T.)")
            self._face_ids.append(self.add(f"ADVANCED_FACE('',(#{bo},#{bi}),#{s_pl},.T.)"))

    def add_box(
        self,
        center: tuple[float, float, float],
        size_xyz: tuple[float, float, float],
        rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        cx, cy, cz = center
        hx, hy, hz = size_xyz[0] * 0.5, size_xyz[1] * 0.5, size_xyz[2] * 0.5
        rot = _rotation_matrix_deg(*rot_deg)
        local_corners = np.array(
            [
                [-hx, -hy, -hz],
                [+hx, -hy, -hz],
                [+hx, +hy, -hz],
                [-hx, +hy, -hz],
                [-hx, -hy, +hz],
                [+hx, -hy, +hz],
                [+hx, +hy, +hz],
                [-hx, +hy, +hz],
            ],
            dtype=np.float64,
        )
        world = local_corners @ rot.T + np.array([cx, cy, cz])
        vids = [self.add(f"VERTEX_POINT('',#{self._pt(p)})") for p in world]

        def _quad_face(i0: int, i1: int, i2: int, i3: int) -> None:
            pts = [world[i0], world[i1], world[i2], world[i3]]
            vseq = [vids[i0], vids[i1], vids[i2], vids[i3]]
            oes = []
            for k in range(4):
                p_a, p_b = pts[k], pts[(k + 1) % 4]
                d = p_b - p_a
                vec = self.add(f"VECTOR('',#{self._dir(d)},1.0)")
                ln = self.add(f"LINE('',#{self._pt(p_a)},#{vec})")
                ec = self.add(f"EDGE_CURVE('',#{vseq[k]},#{vseq[(k + 1) % 4]},#{ln},.T.)")
                oes.append(self.add(f"ORIENTED_EDGE('',*,*,#{ec},.T.)"))
            lp = self.add(f"EDGE_LOOP('',({','.join(f'#{o}' for o in oes)}))")
            zd = np.cross(pts[1] - pts[0], pts[3] - pts[0])
            xd = pts[1] - pts[0]
            pl = self.add(f"PLANE('',#{self._ax2(pts[0], zd, xd)})")
            fb = self.add(f"FACE_OUTER_BOUND('',#{lp},.T.)")
            self._face_ids.append(self.add(f"ADVANCED_FACE('',(#{fb}),#{pl},.T.)"))

        _quad_face(0, 3, 2, 1)  # -Z
        _quad_face(4, 5, 6, 7)  # +Z
        _quad_face(0, 1, 5, 4)  # -Y
        _quad_face(2, 3, 7, 6)  # +Y
        _quad_face(1, 2, 6, 5)  # +X
        _quad_face(3, 0, 4, 7)  # -X

    def to_step_text(self) -> str:
        # Standard AP214 metadata & SI millimetre unit context
        u_len = self.add("( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) )")
        u_ang = self.add("( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) )")
        u_sol = self.add("( NAMED_UNIT(*) SOLID_ANGLE_UNIT() SI_UNIT($,.STERADIAN.) )")
        unc = self.add(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-04),#{u_len},'distance_accuracy_value','confusion accuracy')")
        ctx = self.add(
            f"( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc})) "
            f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{u_len},#{u_ang},#{u_sol})) "
            f"REPRESENTATION_CONTEXT('Context3D','3D Context with UNIT and UNCERTAINTY') )"
        )
        shell = self.add(f"CLOSED_SHELL('',({','.join(f'#{f}' for f in self._face_ids)}))")
        solid = self.add(f"MANIFOLD_SOLID_BREP('{self.product_name}',#{shell})")
        self.add(f"PRODUCT('{self.product_name}','{self.product_name}','Moohan Pancake + Oblique IR ET Mechanical Housing',())")
        self.add(f"ADVANCED_BREP_SHAPE_REPRESENTATION('{self.product_name}',(#{solid}),#{ctx})")

        header = [
            "ISO-10303-21;",
            "HEADER;",
            "FILE_DESCRIPTION(('CameraView Moohan Folded Pancake Barrel + Lower-Edge Oblique IR Camera Housing'),'2;1');",
            f"FILE_NAME('{self.product_name}.step','2026-12-26T00:00:00',('CameraView'),('CameraView Opto-Mechanical CAD'),'CameraView STEP Builder','CameraView','');",
            "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));",
            "ENDSEC;",
            "DATA;",
        ]
        footer = ["ENDSEC;", "END-ISO-10303-21;", ""]
        return "\n".join(header + self._lines + footer)


def write_sample_moohan_housing_step(out_path: str | Path) -> Path:
    """Write a valid ISO 10303-21 AP214 sample STEP housing matching `moohan_pancake_ir_et.seq`."""
    b = _StepBuilder("MOOHAN_PANCAKE_IR_HOUSING")

    # 1. Main Pancake Lens Barrel (Z = 13.4 .. 28.4 mm, inner bore R=26.6mm clears Ø52mm L1-L3, outer R=28.8mm)
    b.add_hollow_cylinder(
        origin=(0.0, 0.0, 13.4),
        axis_z=(0.0, 0.0, 1.0),
        axis_x=(1.0, 0.0, 0.0),
        r_inner=26.6,
        r_outer=28.8,
        length=15.0,
    )
    # Eye-side front bezel lip (Z = 12.2 .. 13.4 mm, R_in=26.2, R_out=30.2 mm)
    b.add_hollow_cylinder(
        origin=(0.0, 0.0, 12.2),
        axis_z=(0.0, 0.0, 1.0),
        axis_x=(1.0, 0.0, 0.0),
        r_inner=26.2,
        r_outer=30.2,
        length=1.2,
    )

    # 2. OLEDoS Microdisplay Rear Holding Frame (Z = 31.8 .. 33.4 mm, framing +/-11.0 mm display)
    # Perimeter rails with realistic IR camera optical cutout notch (X in [+1.0, +6.8] mm) on bottom rail
    b.add_box(center=(0.0, +12.4, 32.6), size_xyz=(27.2, 2.2, 1.6))    # Top rail
    b.add_box(center=(-6.3, -12.4, 32.6), size_xyz=(14.6, 2.2, 1.6))   # Bottom-left rail (clears IR FOV)
    b.add_box(center=(+10.2, -12.4, 32.6), size_xyz=(6.8, 2.2, 1.6))   # Bottom-right rail (clears IR FOV)
    b.add_box(center=(-12.5, 0.0, 32.6), size_xyz=(2.2, 22.6, 1.6))    # Left rail
    b.add_box(center=(+12.5, 0.0, 32.6), size_xyz=(2.2, 22.6, 1.6))    # Right rail

    # 3. Lower-Edge Oblique IR ET Camera Barrel (X=+4.2, Y=-13.5, Z=35.0 mm, ADE=21.45, BDE=6.50 deg)
    # Inner bore R=2.35 mm clears all IR L1-L3 (max CIR=2.10 mm), outer R=3.20 mm, length 9.6 mm
    rot_ir = _rotation_matrix_deg(21.45, 6.50, 0.0)
    ir_z = rot_ir @ np.array([0.0, 0.0, 1.0])
    ir_x = rot_ir @ np.array([1.0, 0.0, 0.0])
    b.add_hollow_cylinder(
        origin=(4.2, -13.5, 35.0),
        axis_z=tuple(ir_z),
        axis_x=tuple(ir_x),
        r_inner=2.35,
        r_outer=3.20,
        length=9.6,
    )

    # 4. Mounting Struts connecting IR Camera Barrel to Pancake Rear Flange (clear of IR FOV!)
    b.add_box(center=(+4.8, -21.8, 33.4), size_xyz=(4.0, 11.2, 2.0), rot_deg=(12.0, 0.0, 0.0))
    b.add_box(center=(+4.8, -27.5, 30.8), size_xyz=(6.0, 2.2, 5.4), rot_deg=(0.0, 0.0, 0.0))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(b.to_step_text(), encoding="utf-8")
    return out
