"""Build `Axis` lists for tests."""

from ome_zarr_io.schema_models import Axis

_TYPES = {"t": "time", "c": "channel", "z": "space", "y": "space", "x": "space"}


def make_axes(
    dims: str, unit: str = "micrometer", time_unit: str | None = None
) -> list[Axis]:
    """Axes for `dims` (e.g. "tczyx"): space axes get `unit`, `t` gets `time_unit`."""
    units = {"time": time_unit, "channel": None, "space": unit}
    return [Axis(name=d, type=_TYPES[d], unit=units[_TYPES[d]]) for d in dims]
