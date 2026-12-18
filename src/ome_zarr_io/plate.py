"""High-content-screening (plate) writer for OME-Zarr 0.5."""

import re
import shutil
from pathlib import Path
from types import TracebackType
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, Union

import dask.array as da
import numpy as np
import zarr

from jsonschema.exceptions import ValidationError

from ._zarr_typing import attrs_of, group_at
from .validator import OMEZarrValidator
from .writer import Writer

_NAME_PATTERN = re.compile(r"[A-Za-z0-9]+")


def _is_index(value: Any) -> bool:
    """True for a non-negative integer (bool is not accepted)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


class PlateWriter:
    """Write an OME-Zarr plate: a tree of ``plate/<row>/<column>/<field>`` images.

    Rows and columns are declared up front because their order defines each
    well's ``rowIndex`` and ``columnIndex``. Every field is written with
    :class:`Writer`, and the well and plate metadata are rewritten after each
    ``add_field`` call, so an interrupted acquisition leaves a valid partial plate.

    The plate metadata is only written once the first field exists, since the
    schema requires at least one well.

    Example:
        >>> with PlateWriter("screen.ome.zarr", rows=["A", "B"], columns=["1", "2"]) as plate:
        ...     plate.add_field("A", "1", image, dims=["c", "y", "x"], axis_units=units)
    """

    def __init__(
        self,
        path: Union[str, Path],
        rows: Sequence[str],
        columns: Sequence[str],
        name: Optional[str] = None,
        acquisitions: Optional[List[Dict[str, Any]]] = None,
        overwrite: bool = False,
        check_consistency: bool = True,
    ):
        """Create the plate's root group.

        Args:
            path: Where the plate will be written.
            rows: Row names in order, e.g. ``["A", "B"]``. Alphanumeric and unique.
            columns: Column names in order, e.g. ``["1", "2", "3"]``. Alphanumeric
                and unique.
            name: Optional plate name.
            acquisitions: Optional list of acquisition dicts as defined by the spec
                (``id`` required, a unique non-negative integer; ``name``,
                ``description``, ``maximumfieldcount``, ``starttime``, ``endtime``
                optional). They are validated here, before anything is written.
                ``add_field(acquisition=...)`` must refer to one of these ids.
            overwrite: Whether to replace an existing plate at ``path``.
            check_consistency: Require every field to match the first one in dims,
                axes and channels (count and labels). The spec allows mixed fields,
                but that is almost always a mistake; pass ``False`` to allow it.
        """
        self.check_consistency = check_consistency
        self._reference: Optional[Tuple[Tuple[str, ...], list, list]] = None
        self.path = Path(path)
        self.rows = self._check_names(rows, "row")
        self.columns = self._check_names(columns, "column")
        self.name = name
        self.acquisitions = self._check_acquisitions(acquisitions)
        self.overwrite = overwrite

        if self.overwrite and self.path.exists():
            if self.path.is_dir():
                shutil.rmtree(self.path)
            else:
                self.path.unlink()

        self._root = zarr.create_group(
            str(self.path), overwrite=self.overwrite, zarr_format=3
        )
        # (row, column) -> list of {"path": ..., "acquisition": ...} in insertion order
        self._wells: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

    @staticmethod
    def _check_names(names: Sequence[str], kind: str) -> List[str]:
        names = list(names)
        if not names:
            raise ValueError(f"at least one {kind} is required")
        for n in names:
            if not isinstance(n, str) or not _NAME_PATTERN.fullmatch(n):
                raise ValueError(f"invalid {kind} name {n!r}: must match [A-Za-z0-9]+")
        if len(set(names)) != len(names):
            raise ValueError(f"{kind} names must be unique: {names}")
        return names

    @staticmethod
    def _check_acquisitions(
        acquisitions: Optional[List[Dict[str, Any]]],
    ) -> Optional[List[Dict[str, Any]]]:
        if acquisitions is None:
            return None
        ids = []
        for acq in acquisitions:
            if not isinstance(acq, dict):
                raise ValueError(f"acquisition must be a dict, got {acq!r}")
            if "id" not in acq:
                raise ValueError(f"acquisition {acq!r} is missing the required 'id'")
            if not _is_index(acq["id"]):
                raise ValueError(
                    f"acquisition id must be a non-negative integer, got {acq['id']!r}"
                )
            ids.append(acq["id"])
        if len(set(ids)) != len(ids):
            raise ValueError(f"acquisition ids must be unique: {ids}")
        acquisitions = [dict(a) for a in acquisitions]

        # Check the remaining keys (maximumfieldcount, starttime, ...) against the
        # schema now, so invalid plate metadata is never written to disk.
        probe = {
            "ome": {
                "version": "0.5",
                "plate": {
                    "rows": [{"name": "A"}],
                    "columns": [{"name": "1"}],
                    "wells": [{"path": "A/1", "rowIndex": 0, "columnIndex": 0}],
                    "acquisitions": acquisitions,
                },
            }
        }
        if acquisitions:
            try:
                OMEZarrValidator().validate_plate_metadata(probe)
            except ValidationError as e:
                raise ValueError(f"invalid acquisitions: {e.message}") from e
        return acquisitions

    def add_field(
        self,
        row: str,
        column: str,
        image: Union[da.Array, np.ndarray],
        dims: List[str],
        axis_units: Any,
        *,
        field: Optional[int] = None,
        acquisition: Optional[int] = None,
        **writer_kwargs: Any,
    ) -> Writer:
        """Write one field of view into a well and update the plate metadata.

        Args:
            row: Row name; must have been declared in ``rows``.
            column: Column name; must have been declared in ``columns``.
            image: Dask or NumPy array for this field.
            dims: Dimension names, as for :class:`Writer`.
            axis_units: Axis units, as for :class:`Writer`.
            field: Field index within the well. Defaults to the next free index.
            acquisition: Acquisition id, which must be one of the plate's declared
                ``acquisitions``; it cannot be given if none were declared. Required
                when the plate declares more than one acquisition, as the spec demands.
            **writer_kwargs: Any other :class:`Writer` argument (``downscale_levels``,
                ``channels``, ...). ``overwrite`` is not accepted; it is controlled
                by the plate.

        Returns:
            The :class:`Writer` that wrote the field, e.g. to call ``add_labels``.
        """
        if row not in self.rows:
            raise ValueError(f"unknown row {row!r}; declared rows: {self.rows}")
        if column not in self.columns:
            raise ValueError(
                f"unknown column {column!r}; declared columns: {self.columns}"
            )
        if "overwrite" in writer_kwargs:
            raise TypeError("overwrite is controlled by the PlateWriter")
        if acquisition is not None and not self.acquisitions:
            # NGFF 0.5 (well metadata): a field's acquisition MUST match one of
            # the acquisitions defined in the plate metadata.
            raise ValueError(
                f"acquisition {acquisition} given, but the plate declares no "
                "acquisitions; pass acquisitions=[{'id': ...}] to PlateWriter"
            )
        if self.acquisitions is not None:
            ids = [a["id"] for a in self.acquisitions]
            if acquisition is None and len(ids) > 1:
                # NGFF 0.5 (well metadata): "acquisition" MUST be present when the
                # plate has multiple acquisitions.
                raise ValueError(
                    f"acquisition is required because the plate declares several "
                    f"acquisitions; declared ids: {ids}"
                )
            if acquisition is not None and acquisition not in ids:
                raise ValueError(
                    f"unknown acquisition {acquisition}; declared ids: {ids}"
                )

        images = self._wells.get((row, column), [])
        used = {img["path"] for img in images}
        if field is None:
            field = len(images)
            while str(field) in used:
                field += 1
        if not _is_index(field):
            raise ValueError(f"field must be a non-negative integer, got {field!r}")
        if str(field) in used:
            raise ValueError(f"field {field} already exists in well {row}/{column}")

        # Build the Writer first: it validates the arguments, so a bad call
        # leaves no empty row/well groups behind.
        field_path = self.path / row / column / str(field)
        writer_kwargs.setdefault("name", f"{row}/{column}/{field}")
        writer = Writer(field_path, image, dims, axis_units, **writer_kwargs)
        if self.check_consistency:
            self._check_consistent(writer, f"{row}/{column}/{field}")

        well_group = self._root.require_group(row).require_group(column)
        writer.write()
        if self._reference is None:
            self._reference = self._signature(writer)

        entry: Dict[str, Any] = {"path": str(field)}
        if acquisition is not None:
            entry["acquisition"] = acquisition
        images.append(entry)
        self._wells[(row, column)] = images

        well_group.attrs.update(
            {"ome": {"version": "0.5", "well": {"images": list(images)}}}
        )
        self._write_plate_metadata()
        return writer

    @staticmethod
    def _signature(writer: Writer) -> Tuple[Tuple[str, ...], list, list]:
        """The parts of a field that should be identical across a plate."""
        labels: list = []
        if writer._channel_specs is not None:
            labels = [c.label for c in writer._channel_specs]
        elif writer.omero_metadata is not None:
            labels = [c.label for c in writer.omero_metadata.channels]
        n_channels = (
            writer.image.shape[writer.dims.index("c")] if "c" in writer.dims else 0
        )
        return tuple(writer.dims), list(writer.axes), [n_channels, labels]

    def _check_consistent(self, writer: Writer, where: str) -> None:
        if self._reference is None:
            return
        dims, axes, channels = self._signature(writer)
        ref_dims, ref_axes, ref_channels = self._reference
        problems = []
        if dims != ref_dims:
            problems.append(f"dims {list(dims)} != {list(ref_dims)}")
        elif axes != ref_axes:
            problems.append(f"axes {axes} != {ref_axes}")
        if channels != ref_channels:
            problems.append(f"channels (count, labels) {channels} != {ref_channels}")
        if problems:
            raise ValueError(
                f"field {where} is inconsistent with the first field of the plate: "
                + "; ".join(problems)
                + " (pass check_consistency=False to allow this)"
            )

    def _write_plate_metadata(self) -> None:
        wells = [
            {
                "path": f"{row}/{column}",
                "rowIndex": self.rows.index(row),
                "columnIndex": self.columns.index(column),
            }
            for (row, column) in sorted(
                self._wells,
                key=lambda rc: (self.rows.index(rc[0]), self.columns.index(rc[1])),
            )
        ]
        plate: Dict[str, Any] = {
            "rows": [{"name": r} for r in self.rows],
            "columns": [{"name": c} for c in self.columns],
            "wells": wells,
            "field_count": max(len(v) for v in self._wells.values()),
        }
        if self.name is not None:
            plate["name"] = self.name
        if self.acquisitions is not None:
            plate["acquisitions"] = self.acquisitions
        self._root.attrs.update({"ome": {"version": "0.5", "plate": plate}})

    def close(self) -> None:
        """Validate the written plate and well metadata.

        Raises:
            ValueError: If no field was added (the plate would have no wells).
            jsonschema.exceptions.ValidationError: If any metadata is invalid.
        """
        if not self._wells:
            raise ValueError("plate has no fields; call add_field at least once")
        validator = OMEZarrValidator()
        validator.validate_plate_metadata(attrs_of(self._root))
        for row, column in self._wells:
            well_group = group_at(group_at(self._root, row), column)
            validator.validate_well_metadata(attrs_of(well_group))

    def __enter__(self) -> "PlateWriter":
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        # Don't mask an exception from the with-body with a validation error.
        if exc_type is None:
            self.close()
