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
from .step_loader import (
    StepClearanceReport,
    StepModel3D,
    check_step_ray_clearance,
    load_step_file,
    parse_step_text,
    transform_step_model,
    write_sample_moohan_housing_step,
)

__all__ = [
    "CharacterizationArchive",
    "CharacterizationMetadata",
    "EntrancePupilPose",
    "ExtractionTier",
    "LensSystem",
    "MechanicalLayout3D",
    "SensorConfig",
    "StepClearanceReport",
    "StepModel3D",
    "Surface",
    "check_step_ray_clearance",
    "extract_3d_mechanical_layout",
    "load_step_file",
    "parse_seq_file",
    "parse_seq_text",
    "parse_step_text",
    "save_cad_multiview_figure",
    "transform_step_model",
    "write_sample_moohan_housing_step",
]
