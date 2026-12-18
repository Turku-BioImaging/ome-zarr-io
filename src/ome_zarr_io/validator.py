"""Deprecated module: the schema validator is internal since 0.15.0.

Use `ome_zarr_io.validate(path)`, or `Reader(path).validate()`, instead.
"""

import warnings

from ._validator import OMEZarrValidator

warnings.warn(
    "ome_zarr_io.validator is deprecated and will be removed; use "
    "ome_zarr_io.validate(path), or Reader(path).validate(), instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["OMEZarrValidator"]
