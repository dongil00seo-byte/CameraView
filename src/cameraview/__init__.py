"""CameraView: Real-time IR Eye-Tracking camera view simulator through oblique Pancake lenses."""

from .cad_layout import MechanicalLayout3D, extract_3d_mechanical_layout, save_cad_multiview_figure
from .schema import (
    CharacterizationArchive,
    CharacterizationMetadata,
    EntrancePupilPose,
    ExtractionTier,
    SensorConfig,
)
from .seq_parser import LensSystem, Surface, parse_seq_file, parse_seq_text

__all__ = [
    "CharacterizationArchive",
    "CharacterizationMetadata",
    "EntrancePupilPose",
    "ExtractionTier",
    "LensSystem",
    "MechanicalLayout3D",
    "SensorConfig",
    "Surface",
    "extract_3d_mechanical_layout",
    "parse_seq_file",
    "parse_seq_text",
    "save_cad_multiview_figure",
]
