"""Write, read and validate OME-Zarr 0.5 images and high-content-screening plates."""

import warnings
from importlib.metadata import PackageNotFoundError, version
from typing import Any

try:
    __version__ = version("ome-zarr-io")
except PackageNotFoundError:  # not installed, e.g. running from a source checkout
    __version__ = "0.0.0+unknown"
__author__ = "Junel Solis, Turku BioImaging"
__email__ = "junel.solis@abo.fi"

from .writer import Writer
from .plate import PlateWriter
from .reader import Reader, PhysicalSize, LevelTransform
from .report import FilesetReport, ValidationIssue, validate
from .channels import random_colors
from .schema_models import Axis

__all__ = [
    "Writer",
    "PlateWriter",
    "Reader",
    "PhysicalSize",
    "LevelTransform",
    "validate",
    "FilesetReport",
    "ValidationIssue",
    "Axis",
    "random_colors",
]


def __getattr__(name: str) -> Any:
    # Deprecated in 0.15.0: the schema validator is internal; use validate().
    if name == "OMEZarrValidator":
        warnings.warn(
            "ome_zarr_io.OMEZarrValidator is deprecated and will be removed; use "
            "ome_zarr_io.validate(path), or Reader(path).validate(), instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        from ._validator import OMEZarrValidator

        return OMEZarrValidator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
