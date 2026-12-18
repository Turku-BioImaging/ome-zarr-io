"""Write, read and validate OME-Zarr 0.5 images and high-content-screening plates."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ome-zarr-io")
except PackageNotFoundError:  # not installed, e.g. running from a source checkout
    __version__ = "0.0.0+unknown"
__author__ = "Junel Solis, Turku BioImaging"
__email__ = "junel.solis@abo.fi"

from .writer import Writer
from .plate import PlateWriter
from .validator import OMEZarrValidator
from .reader import Reader, PhysicalSize, LevelTransform
from .report import FilesetReport, ValidationIssue, validate
from .channels import random_colors
from .schema_models import Axis

__all__ = [
    "Writer",
    "PlateWriter",
    "OMEZarrValidator",
    "Reader",
    "PhysicalSize",
    "LevelTransform",
    "validate",
    "FilesetReport",
    "ValidationIssue",
    "Axis",
    "random_colors",
]
