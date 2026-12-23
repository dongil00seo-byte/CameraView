"""Code V .seq optical prescription parser supporting oblique/tilted/decentered aspheric systems.

Supports standard Code V sequence commands for sequential IR ET + Pancake models:
- Global: TITLE, DIM, WL, EPD, FNO, XOB, YOB, XAN, YAN
- Surfaces: SO (Object), S (Standard), SI (Image), STO (Aperture Stop)
- Geometry: RDY (or INF), THI, GLA (catalog glass, direct index, or 6-digit Code V glass), CIR
- Aspheres: ASP, K (conic), A, B, C, D (even asphere r^4..r^10)
- Coordinate transforms: XDE, YDE, ZDE, ADE, BDE, CDE, DAR (Decenter and Return), BEN, REV
- Coatings & labels: SLB, CUM / COATING (.mul scalar IR transmission hints)
- Optional metadata comments: !SENSOR W H PITCH_UM, !COAT_T <name> <T_850> <T_940>
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path


# Common optical polymers & glasses with approximate Sellmeier/Cauchy n(lambda_nm) in NIR (700-1050nm).
# Used by the standalone raytracer when a .seq references named catalog glasses.
NIR_GLASS_CATALOG: dict[str, tuple[float, float]] = {
    # name: (n_850nm, dn_per_100nm)
    "AIR": (1.0000, 0.0),
    "VACUUM": (1.0000, 0.0),
    "PMMA": (1.4838, -0.0018),
    "PMMA_IR": (1.4838, -0.0018),
    "POLYCARB": (1.5695, -0.0038),
    "PC": (1.5695, -0.0038),
    "COP": (1.5245, -0.0020),
    "ZEONEX": (1.5245, -0.0020),
    "E48R": (1.5245, -0.0020),
    "OKP4": (1.5940, -0.0042),
    "OKP4HT": (1.6150, -0.0046),
    "EP5000": (1.6150, -0.0046),
    "NBK7": (1.5098, -0.0016),
    "N-BK7": (1.5098, -0.0016),
    "BK7": (1.5098, -0.0016),
    "F_SILICA": (1.4525, -0.0014),
    "SILICA": (1.4525, -0.0014),
    "NSF11": (1.7620, -0.0055),
    "N-SF11": (1.7620, -0.0055),
    "SF11": (1.7620, -0.0055),
    "NLAF2": (1.7305, -0.0035),
    "N-LAF2": (1.7305, -0.0035),
    "NLAK9": (1.6810, -0.0024),
    "N-LAK9": (1.6810, -0.0024),
    "NBALF4": (1.5715, -0.0021),
    "N-SF6": (1.7805, -0.0060),
    "N-LASF44": (1.7920, -0.0034),
}

# Default scalar IR transmission for common Pancake coating tags (.mul) at 850nm / 940nm
DEFAULT_COATING_IR_TRANSMISSION: dict[str, tuple[float, float]] = {
    "AR_VIS_IR.MUL": (0.985, 0.985),
    "HARD_AR_IR98.MUL": (0.982, 0.982),
    "POL_CLEANUP_IR94.MUL": (0.940, 0.945),
    "HM_5050_IR88.MUL": (0.88, 0.90),
    "QWP_IR92.MUL": (0.92, 0.93),
    "RP_VIS_IR85.MUL": (0.85, 0.88),
    "3M_RP_APF_IR86.MUL": (0.86, 0.89),
    "IR_AR.MUL": (0.992, 0.992),
    "IR_BP850.MUL": (0.95, 0.05),
}


@dataclass
class Surface:
    """Single optical surface in a Code V sequential prescription."""

    index: int
    kind: str = "S"  # "SO", "S", "SI"
    label: str = ""
    radius: float = math.inf  # RDY in mm (inf = flat)
    thickness: float = 0.0  # THI in mm
    glass: str = "AIR"  # GLA name or numeric index string
    is_stop: bool = False
    clear_aperture: float | None = None  # CIR semi-diameter in mm
    is_asphere: bool = False
    conic: float = 0.0  # K
    asphere_coeffs: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # (A, B, C, D) -> r^4, r^6, r^8, r^10
    # 6-DOF local decenter/tilt (Code V convention: decenter mm, tilt deg)
    xde: float = 0.0
    yde: float = 0.0
    zde: float = 0.0
    ade: float = 0.0  # rotation about X (deg)
    bde: float = 0.0  # rotation about Y (deg)
    cde: float = 0.0  # rotation about Z (deg)
    decenter_type: str = "DEC"  # "DEC" (new axis), "DAR" (decenter and return), "BEN" (bend)
    coating: str = ""  # .mul coating filename/tag
    ir_transmission_override: float | None = None

    @property
    def has_decenter(self) -> bool:
        return any(
            abs(v) > 1e-12
            for v in (self.xde, self.yde, self.zde, self.ade, self.bde, self.cde)
        )

    @property
    def curvature(self) -> float:
        if math.isinf(self.radius) or abs(self.radius) > 1e12:
            return 0.0
        return 1.0 / self.radius


@dataclass
class LensSystem:
    """Parsed Code V sequential optical system."""

    title: str = "Untitled Lens"
    source_path: str = ""
    dim: str = "M"  # mm
    wavelengths_nm: list[float] = field(default_factory=lambda: [850.0])
    epd_mm: float | None = None
    fno: float | None = None
    object_fields_x_mm: list[float] = field(default_factory=list)
    object_fields_y_mm: list[float] = field(default_factory=list)
    surfaces: list[Surface] = field(default_factory=list)
    coating_table: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_COATING_IR_TRANSMISSION)
    )
    sensor_hint: tuple[int, int, float] | None = None  # (width_px, height_px, pitch_um)

    @property
    def stop_index(self) -> int:
        for s in self.surfaces:
            if s.is_stop:
                return s.index
        raise ValueError("No aperture stop (STO) defined in lens system.")

    def refractive_index(self, glass: str, wavelength_nm: float) -> float:
        """Resolve refractive index at the requested IR wavelength."""
        g = glass.strip().upper().strip("'\"")
        if not g or g in ("AIR", "VACUUM"):
            return 1.0
        # Direct numeric refractive index (e.g. "1.4865")
        try:
            val = float(g)
            if 1.0 <= val <= 4.5:
                return val
            # Code V 6-digit glass code e.g. 516641.64 -> n_d = 1.516641
            if val >= 100000.0:
                nd = 1.0 + int(val) / 1_000_000.0
                return nd - 0.008  # mild NIR dispersion shift from d-line
        except ValueError:
            pass

        # Code V glass_catalog suffix (e.g., N-BK7_SCHOTT)
        base = g.split("_")[0]
        if g in NIR_GLASS_CATALOG:
            n850, dn100 = NIR_GLASS_CATALOG[g]
            return n850 + dn100 * ((wavelength_nm - 850.0) / 100.0)
        if base in NIR_GLASS_CATALOG:
            n850, dn100 = NIR_GLASS_CATALOG[base]
            return n850 + dn100 * ((wavelength_nm - 850.0) / 100.0)

        # Fallback: parse `N1.535` style custom tags
        m = re.match(r"^N(\d+\.\d+)$", g)
        if m:
            return float(m.group(1))

        raise KeyError(f"Unknown glass '{glass}' in .seq file. Add index or catalog entry.")

    def surface_ir_transmission(self, surf: Surface, wavelength_nm: float) -> float:
        """Scalar normal-incidence IR transmission for a surface coating (.mul)."""
        if surf.ir_transmission_override is not None:
            return surf.ir_transmission_override
        if not surf.coating:
            return 1.0
        key = surf.coating.strip().upper().strip("'\"")
        if key in self.coating_table:
            t850, t940 = self.coating_table[key]
            alpha = (wavelength_nm - 850.0) / 90.0
            return float(max(0.0, min(1.0, t850 + (t940 - t850) * alpha)))
        return 0.985


def _parse_float(token: str) -> float:
    t = token.strip().upper()
    if t in ("INF", "INFINITY", "1E18"):
        return math.inf
    return float(t)


def parse_seq_text(text: str, source_path: str = "") -> LensSystem:
    """Parse Code V `.seq` text into a `LensSystem`."""
    system = LensSystem(source_path=source_path)
    current_surface: Surface | None = None
    wavelengths: list[float] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # Special metadata comments supported by CameraView (ignored by Code V)
        if line.startswith("!"):
            upper_c = line[1:].strip()
            if upper_c.upper().startswith("SENSOR "):
                parts = upper_c.split()
                if len(parts) >= 4:
                    system.sensor_hint = (int(parts[1]), int(parts[2]), float(parts[3]))
            elif upper_c.upper().startswith("COAT_T "):
                parts = upper_c.split()
                if len(parts) >= 4:
                    system.coating_table[parts[1].upper()] = (float(parts[2]), float(parts[3]))
            continue

        # Strip inline Code V comments starting with '!'
        if "!" in line:
            line = line.split("!", 1)[0].strip()
        if not line:
            continue

        # Handle semicolon-separated commands on a single Code V line
        for stmt in line.split(";"):
            stmt = stmt.strip()
            if not stmt:
                continue
            tokens = stmt.split()
            cmd = tokens[0].upper()

            if cmd in ("RDM", "LEN", "GO", "END"):
                continue
            elif cmd == "TITLE":
                system.title = stmt[len(tokens[0]) :].strip().strip("'\"")
            elif cmd == "DIM":
                if len(tokens) >= 2:
                    system.dim = tokens[1].upper()
            elif cmd == "WL":
                wavelengths = [float(tok) for tok in tokens[1:]]
                system.wavelengths_nm = wavelengths
            elif cmd == "EPD":
                system.epd_mm = float(tokens[1])
            elif cmd == "FNO":
                system.fno = float(tokens[1])
            elif cmd == "XOB":
                system.object_fields_x_mm = [float(tok) for tok in tokens[1:]]
            elif cmd == "YOB":
                system.object_fields_y_mm = [float(tok) for tok in tokens[1:]]
            elif cmd in ("SO", "S", "SI"):
                idx = len(system.surfaces)
                rdy = _parse_float(tokens[1]) if len(tokens) >= 2 else math.inf
                thi = _parse_float(tokens[2]) if len(tokens) >= 3 else 0.0
                gla = tokens[3] if len(tokens) >= 4 else "AIR"
                current_surface = Surface(
                    index=idx,
                    kind=cmd,
                    radius=rdy,
                    thickness=0.0 if math.isinf(thi) else thi,
                    glass=gla,
                )
                system.surfaces.append(current_surface)
            elif current_surface is not None:
                if cmd == "STO":
                    current_surface.is_stop = True
                elif cmd == "SLB":
                    current_surface.label = stmt[len(tokens[0]) :].strip().strip("'\"")
                elif cmd == "CIR":
                    # CIR <semi-diameter> [optional EDG/etc]
                    current_surface.clear_aperture = float(tokens[1])
                elif cmd == "ASP":
                    current_surface.is_asphere = True
                elif cmd == "K":
                    current_surface.is_asphere = True
                    current_surface.conic = float(tokens[1])
                elif cmd in ("A", "B", "C", "D"):
                    current_surface.is_asphere = True
                    coeffs = list(current_surface.asphere_coeffs)
                    coeffs[{"A": 0, "B": 1, "C": 2, "D": 3}[cmd]] = float(tokens[1])
                    current_surface.asphere_coeffs = tuple(coeffs)  # type: ignore[assignment]
                elif cmd == "XDE":
                    current_surface.xde = float(tokens[1])
                elif cmd == "YDE":
                    current_surface.yde = float(tokens[1])
                elif cmd == "ZDE":
                    current_surface.zde = float(tokens[1])
                elif cmd == "ADE":
                    current_surface.ade = float(tokens[1])
                elif cmd == "BDE":
                    current_surface.bde = float(tokens[1])
                elif cmd == "CDE":
                    current_surface.cde = float(tokens[1])
                elif cmd in ("DAR", "DEC", "BEN"):
                    current_surface.decenter_type = cmd
                elif cmd in ("CUM", "COATING", "COA"):
                    if len(tokens) >= 2:
                        current_surface.coating = tokens[1].strip("'\"")
                elif cmd == "RDY":
                    current_surface.radius = _parse_float(tokens[1])
                elif cmd == "THI":
                    current_surface.thickness = _parse_float(tokens[1])
                elif cmd == "GLA":
                    current_surface.glass = tokens[1]

    if not system.surfaces:
        raise ValueError("No optical surfaces found in .seq content.")
    return system


def parse_seq_file(path: str | Path) -> LensSystem:
    """Read and parse a Code V `.seq` file from disk."""
    p = Path(path)
    if p.suffix.lower() == ".len":
        raise ValueError(
            "Binary Code V .len files require the Windows Code V COM API backend "
            "(codev_extractor.CodeVComBackend) to load or export to .seq."
        )
    text = p.read_text(encoding="utf-8")
    return parse_seq_text(text, source_path=str(p.resolve()))
