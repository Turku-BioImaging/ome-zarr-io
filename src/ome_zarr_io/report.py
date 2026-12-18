"""Structured validation reports for OME-Zarr 0.5 filesets."""

import math
import re
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypeGuard, TypeVar

import zarr
from jsonschema.exceptions import ValidationError

from ._validator import OMEZarrValidator


@dataclass
class ValidationIssue:
    """A single problem found while validating a fileset."""

    #: Dotted location of the offending value, e.g. ``"ome.multiscales.0.axes"``.
    path: str
    #: What is wrong.
    message: str
    #: The node the problem is in, one of ``"image"``, ``"plate"``, ``"well"``,
    #: ``"labels/<name>"``, or the node's path inside a plate or well, for example
    #: ``"A/1"``, ``"A/1/0"`` or ``"A/1/0/labels/cells"``.
    location: str = "image"

    def __str__(self) -> str:
        where = f"{self.location}: {self.path}" if self.path else self.location
        return f"{where}: {self.message}"


@dataclass
class LevelInfo:
    """One resolution level of a multiscale pyramid."""

    path: str
    shape: tuple[int, ...] | None = None
    chunks: tuple[int, ...] | None = None
    dtype: str | None = None
    scale: list[float] | None = None
    translation: list[float] | None = None


@dataclass
class ChannelInfo:
    """A channel described by the OMERO metadata."""

    index: int
    label: str | None = None
    color: str | None = None
    window: dict[str, Any] | None = None

    def __str__(self) -> str:
        extras = []
        if self.color:
            extras.append(f"#{self.color.lstrip('#')}")
        if self.window and {"start", "end"} <= self.window.keys():
            extras.append(f"window {self.window['start']}-{self.window['end']}")
        name = self.label if self.label is not None else f"<unnamed {self.index}>"
        return f"{self.index}: {name}" + (f" ({', '.join(extras)})" if extras else "")


@dataclass
class LabelInfo:
    """A label image attached under the `labels/` group."""

    name: str
    n_levels: int = 0
    dtype: str | None = None
    has_colors: bool = False
    has_properties: bool = False
    source: str | None = None

    def __str__(self) -> str:
        extras = [self.dtype or "unknown dtype", f"{self.n_levels} levels"]
        if self.has_colors:
            extras.append("colors")
        if self.has_properties:
            extras.append("properties")
        return f"{self.name} ({', '.join(extras)})"


@dataclass
class FilesetReport:
    """Validity of an OME-Zarr fileset plus a summary of what it contains.

    A fileset is the whole hierarchy of Zarr groups under one path: an image, a
    plate (with its wells and fields), a well, or a bioformats2raw collection.
    `kind` says which.
    """

    #: Path or URL that was validated.
    path: str
    #: Whether the stricter ``strict_*`` schemas were used.
    strict: bool = False
    #: The kind of node the path is, one of ``"image"``, ``"plate"``, ``"well"``
    #: or ``"bf2raw"``.
    kind: str = "image"
    #: OME-Zarr version declared in the metadata, if any.
    spec_version: str | None = None
    #: Zarr format of the root group (OME-Zarr 0.5 requires 3).
    zarr_format: int | None = None
    #: Name of the tool that wrote the fileset, if it declares one.
    creator: str | None = None
    #: Axes of a root image.
    axes: list[dict[str, Any]] = field(default_factory=list)
    #: Resolution levels of a root image.
    levels: list[LevelInfo] = field(default_factory=list)
    #: Channels of a root image, from its OMERO metadata.
    channels: list[ChannelInfo] = field(default_factory=list)
    #: Label images of a root image.
    labels: list[LabelInfo] = field(default_factory=list)
    #: Short facts about a plate, well or bioformats2raw root.
    details: dict[str, Any] = field(default_factory=dict)
    #: Every problem found; empty when the fileset is valid.
    errors: list[ValidationIssue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """True if no validation issues were found."""
        return not self.errors

    def __bool__(self) -> bool:
        return self.is_valid

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable representation of the report."""
        result = asdict(self)
        result["is_valid"] = self.is_valid
        return result

    def raise_if_invalid(self) -> None:
        """Raise `jsonschema.exceptions.ValidationError` if the fileset is invalid."""
        if not self.is_valid:
            details = "\n".join(f"  - {issue}" for issue in self.errors)
            raise ValidationError(
                f"'{self.path}' is not a valid OME-Zarr fileset:\n{details}"
            )

    def __str__(self) -> str:
        zarr_format = self.zarr_format if self.zarr_format else "unknown"
        lines = [
            f"path:      {self.path}",
            f"kind:      {self.kind}",
            f"valid:     {'yes' if self.is_valid else 'NO'}"
            f"{' (strict)' if self.strict else ''}",
            f"OME-Zarr:  {self.spec_version or 'unknown'} (zarr format {zarr_format})",
        ]
        if self.creator:
            lines.append(f"creator:   {self.creator}")
        for key, value in self.details.items():
            lines.append(f"{key + ':':10} {value}")
        if self.axes:
            axes = ", ".join(
                a["name"] + (f" [{a['unit']}]" if a.get("unit") else "")
                for a in self.axes
            )
            lines.append(f"axes:      {axes}")
        if self.levels:
            lines.append(f"levels:    {len(self.levels)}")
            for i, level in enumerate(self.levels):
                lines.append(
                    f"  {i}: path={level.path} shape={level.shape}"
                    f" chunks={level.chunks} dtype={level.dtype}"
                )
        if self.channels:
            lines.append(f"channels:  {len(self.channels)}")
            lines.extend(f"  {c}" for c in self.channels)
        if self.labels:
            lines.append(f"labels:    {len(self.labels)}")
            lines.extend(f"  {label}" for label in self.labels)
        if self.errors:
            lines.append(f"problems:  {len(self.errors)}")
            lines.extend(f"  - {issue}" for issue in self.errors)
        return "\n".join(lines)


# NGFF 0.5: "The pixels of the label images MUST be integer data types, i.e. one of
# [uint8, int8, uint16, int16, uint32, int32, uint64, int64]."
LABEL_DTYPES = frozenset(
    {"uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64", "int64"}
)

_PATH_SEGMENT = re.compile(r"[A-Za-z0-9]+")
_WELL_PATH = re.compile(r"[A-Za-z0-9]+/[A-Za-z0-9]+")


def _dotted(path: Sequence[Any], prefix: str = "") -> str:
    parts = [prefix] if prefix else []
    parts.extend(str(p) for p in path)
    return ".".join(parts)


def _kind(ome: Any) -> str:
    """Which kind of OME-Zarr node the root group describes."""
    if isinstance(ome, dict):
        for key, kind in (
            ("plate", "plate"),
            ("well", "well"),
            ("bioformats2raw.layout", "bf2raw"),
        ):
            if key in ome:
                return kind
    return "image"


def _describe_node(kind: str, ome: Any) -> dict[str, Any]:
    """Short facts about a plate, well or bioformats2raw root."""
    if not isinstance(ome, dict):
        return {}
    if kind == "plate" and isinstance(ome.get("plate"), dict):
        plate = ome["plate"]
        rows, columns = plate.get("rows"), plate.get("columns")
        details: dict[str, Any] = {}
        if plate.get("name"):
            details["name"] = plate["name"]
        if isinstance(rows, list) and isinstance(columns, list):
            details["layout"] = f"{len(rows)} rows x {len(columns)} columns"
        if isinstance(plate.get("wells"), list):
            details["wells"] = len(plate["wells"])
        if plate.get("field_count") is not None:
            details["fields"] = plate["field_count"]
        return details
    if kind == "well" and isinstance(ome.get("well"), dict):
        images = ome["well"].get("images")
        return {"images": len(images)} if isinstance(images, list) else {}
    if kind == "bf2raw":
        return {"layout": f"bioformats2raw v{ome.get('bioformats2raw.layout')}"}
    return {}


def _first_multiscale(ome: Any) -> dict[str, Any]:
    if isinstance(ome, dict):
        multiscales = ome.get("multiscales")
        if isinstance(multiscales, list) and multiscales:
            if isinstance(multiscales[0], dict):
                return multiscales[0]
    return {}


def _dataset_count(multiscale: dict[str, Any]) -> int | None:
    """Number of entries in a multiscale's `datasets`, or None if it is malformed."""
    datasets = multiscale.get("datasets")
    return len(datasets) if isinstance(datasets, list) and datasets else None


def _transformation(transformations: Any, kind: str) -> list[float] | None:
    if isinstance(transformations, list):
        for t in transformations:
            if isinstance(t, dict) and t.get("type") == kind:
                value = t.get(kind)
                if isinstance(value, list):
                    return value
    return None


def _describe_levels(
    group: zarr.Group, multiscale: dict[str, Any], location: str
) -> tuple[list[LevelInfo], list[ValidationIssue]]:
    """Summarize pyramid levels, checking that listed arrays exist on disk."""
    levels: list[LevelInfo] = []
    issues: list[ValidationIssue] = []
    raw_axes = multiscale.get("axes")
    n_axes = len(raw_axes) if isinstance(raw_axes, list) else None
    axis_names = (
        [a.get("name") if isinstance(a, dict) else None for a in raw_axes]
        if isinstance(raw_axes, list)
        else None
    )

    datasets = multiscale.get("datasets")
    if not isinstance(datasets, list):
        return levels, issues

    for i, dataset in enumerate(datasets):
        if not isinstance(dataset, dict) or not isinstance(dataset.get("path"), str):
            continue  # reported by schema validation
        transformations = dataset.get("coordinateTransformations")
        level = LevelInfo(
            path=dataset["path"],
            scale=_transformation(transformations, "scale"),
            translation=_transformation(transformations, "translation"),
        )
        item_path = f"ome.multiscales.0.datasets.{i}.path"
        ct_path = f"ome.multiscales.0.datasets.{i}.coordinateTransformations"
        for kind, values in (
            ("scale", level.scale),
            ("translation", level.translation),
        ):
            if values is None:
                continue
            if n_axes is not None and len(values) != n_axes:
                issues.append(
                    ValidationIssue(
                        ct_path,
                        f"{kind} has {len(values)} values but {n_axes} axes are declared",
                        location,
                    )
                )
            if kind == "scale" and any(
                isinstance(v, (int, float)) and v <= 0 for v in values
            ):
                issues.append(
                    ValidationIssue(ct_path, "scale values must be positive", location)
                )
        try:
            array = group[dataset["path"]]
        except KeyError:
            issues.append(
                ValidationIssue(
                    item_path,
                    f"array '{dataset['path']}' listed in datasets does not exist",
                    location,
                )
            )
        else:
            if isinstance(array, zarr.Array):
                level.shape = tuple(array.shape)
                level.chunks = tuple(array.chunks)
                level.dtype = str(array.dtype)
                if n_axes is not None and n_axes != array.ndim:
                    issues.append(
                        ValidationIssue(
                            item_path,
                            f"array has {array.ndim} dimensions but {n_axes} axes "
                            "are declared",
                            location,
                        )
                    )
                issues.extend(
                    _dimension_name_issues(array, axis_names, item_path, location)
                )
            else:
                issues.append(
                    ValidationIssue(
                        item_path,
                        f"'{dataset['path']}' is a group, not an array",
                        location,
                    )
                )
        levels.append(level)

    issues.extend(_level_shape_issues(levels, axis_names, location))
    return levels, issues


def _dimension_name_issues(
    array: zarr.Array, axis_names: list[Any] | None, item_path: str, location: str
) -> list[ValidationIssue]:
    """NGFF 0.5: each level's `dimension_names` MUST exist and match the axis names."""
    if array.metadata.zarr_format != 3 or axis_names is None:
        return []  # Zarr format 2 is reported on its own
    names = getattr(array.metadata, "dimension_names", None)
    if names is None:
        return [
            ValidationIssue(
                item_path,
                "array has no dimension_names; they must be given and match the "
                f"axis names {axis_names}",
                location,
            )
        ]
    if len(names) == array.ndim == len(axis_names) and list(names) != axis_names:
        return [
            ValidationIssue(
                item_path,
                f"array dimension_names {list(names)} do not match the axis names "
                f"{axis_names}",
                location,
            )
        ]
    return []


def _is_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _level_shape_issues(
    levels: list[LevelInfo], axis_names: list[Any] | None, location: str
) -> list[ValidationIssue]:
    """Flag levels whose array shape clearly contradicts their scale.

    The spec does not tie shapes to scales, so only clear contradictions are reported:
    along each axis, a level must cover the same extent as level 0 (shape x scale) to
    within one pixel of the coarser of the two levels, which allows for both rounding
    down and rounding up when downsampling.
    """
    issues: list[ValidationIssue] = []

    def usable(level: LevelInfo) -> bool:
        return (
            level.shape is not None
            and level.scale is not None
            and len(level.scale) == len(level.shape)
            and all(_is_number(v) and v > 0 for v in level.scale)
        )

    if not levels or not usable(levels[0]):
        return issues
    base = levels[0]
    assert base.shape is not None and base.scale is not None
    for i, level in enumerate(levels[1:], start=1):
        if not usable(level) or len(level.shape or ()) != len(base.shape):
            continue
        assert level.shape is not None and level.scale is not None
        for k, (n0, s0, n, s) in enumerate(
            zip(base.shape, base.scale, level.shape, level.scale)
        ):
            extent0, extent = n0 * s0, n * s
            tolerance = max(s0, s)
            if abs(extent - extent0) <= tolerance or math.isclose(
                abs(extent - extent0), tolerance, rel_tol=1e-6
            ):
                continue
            name = (
                axis_names[k]
                if axis_names is not None and k < len(axis_names)
                else str(k)
            )
            issues.append(
                ValidationIssue(
                    f"ome.multiscales.0.datasets.{i}.coordinateTransformations",
                    f"along axis '{name}' the array has {n} entries at scale {s}, "
                    f"covering {extent:g}, but level 0 has {n0} at scale {s0}, "
                    f"covering {extent0:g}; the scale does not match the shape",
                    location,
                )
            )
    return issues


def _describe_channels(ome: Any) -> list[ChannelInfo]:
    omero = ome.get("omero") if isinstance(ome, dict) else None
    channels = omero.get("channels") if isinstance(omero, dict) else None
    if not isinstance(channels, list):
        return []
    return [
        ChannelInfo(
            index=i,
            label=ch.get("label"),
            color=ch.get("color"),
            window=ch.get("window"),
        )
        for i, ch in enumerate(channels)
        if isinstance(ch, dict)
    ]


def _check_channels(
    ome: Any, axes: list[dict[str, Any]], levels: Any, location: str = "image"
) -> list[ValidationIssue]:
    """Semantic OMERO checks the JSON schema does not express."""
    omero = ome.get("omero") if isinstance(ome, dict) else None
    channels = omero.get("channels") if isinstance(omero, dict) else None
    if not isinstance(channels, list):
        return []
    issues: list[ValidationIssue] = []

    def add(path: str, message: str) -> None:
        issues.append(ValidationIssue(f"ome.omero.{path}", message, location))

    # The spec ties the channel axis to its type, not its name, and makes it optional
    # ("MAY contain one additional entry of type:channel"). Without one, the image has a
    # single channel, so a single omero channel describes it.
    c_index = next(
        (
            i
            for i, a in enumerate(axes)
            if a.get("type") == "channel"
            or (a.get("type") is None and a.get("name") == "c")
        ),
        None,
    )
    if c_index is None:
        if len(channels) > 1:
            add(
                "channels",
                f"{len(channels)} channels described but there is no channel axis, "
                "so the image has 1 channel",
            )
    else:
        shape = getattr(levels[0], "shape", None) if levels else None
        if (
            shape is not None
            and c_index < len(shape)
            and shape[c_index] != len(channels)
        ):
            add(
                "channels",
                f"{len(channels)} channels described but the channel axis has "
                f"{shape[c_index]} entries",
            )

    labels = [ch.get("label") for ch in channels if isinstance(ch, dict)]
    labels = [x for x in labels if x is not None]
    for dup in sorted({x for x in labels if labels.count(x) > 1}, key=str):
        add("channels", f"duplicate channel label '{dup}'")

    for i, ch in enumerate(channels):
        if not isinstance(ch, dict):
            continue
        color = ch.get("color")
        if isinstance(color, str) and not re.fullmatch(r"[0-9A-Fa-f]{6}", color):
            add(
                f"channels.{i}.color",
                f"color '{color}' is not 6 hex digits without '#'",
            )
        w = ch.get("window")
        if isinstance(w, dict):
            try:
                ok = w["min"] <= w["start"] <= w["end"] <= w["max"]
            except (KeyError, TypeError):
                continue
            if not ok:
                add(
                    f"channels.{i}.window",
                    "window must satisfy min <= start <= end <= max",
                )
    return issues


def _describe_label(
    name: str,
    label_group: zarr.Group,
    validator: OMEZarrValidator,
    strict: bool,
    prefix: str = "",
    image_level_count: int | None = None,
) -> tuple[LabelInfo, list[ValidationIssue]]:
    location = _join(prefix, f"labels/{name}")
    attrs = dict(label_group.attrs)
    ome = attrs.get("ome")
    issues = [
        ValidationIssue(_dotted(path), message, location)
        for path, message in validator.iter_issues(
            attrs, "strict_label" if strict else "label"
        )
    ]

    multiscale = _first_multiscale(ome)
    if not multiscale and not any(i.path.startswith("ome.multiscales") for i in issues):
        issues.append(
            ValidationIssue(
                "ome.multiscales", "label image has no multiscales", location
            )
        )
    levels, level_issues = _describe_levels(label_group, multiscale, location)
    issues.extend(level_issues)

    # NGFF 0.5: a label MUST have the same number of scale levels as its image.
    label_level_count = _dataset_count(multiscale)
    if (
        image_level_count is not None
        and label_level_count is not None
        and label_level_count != image_level_count
    ):
        issues.append(
            ValidationIssue(
                "ome.multiscales.0.datasets",
                f"label has {label_level_count} scale levels but its image has "
                f"{image_level_count}; they must have the same number",
                location,
            )
        )

    image_label = ome.get("image-label") if isinstance(ome, dict) else None
    image_label = image_label if isinstance(image_label, dict) else {}
    source = image_label.get("source")
    label = LabelInfo(
        name=name,
        n_levels=len(levels),
        dtype=levels[0].dtype if levels else None,
        has_colors=bool(image_label.get("colors")),
        has_properties=bool(image_label.get("properties")),
        source=source.get("image") if isinstance(source, dict) else None,
    )

    if levels and levels[0].dtype is not None:
        if levels[0].dtype not in LABEL_DTYPES:
            issues.append(
                ValidationIssue(
                    "ome.multiscales.0.datasets.0.path",
                    f"label arrays must have an integer data type, got {levels[0].dtype}",
                    location,
                )
            )

    return label, issues


def _join(prefix: str, path: str) -> str:
    return f"{prefix}/{path}" if prefix else path


def _child_group(group: zarr.Group, path: str) -> zarr.Group | None:
    try:
        node = group[path]
    except KeyError:
        return None
    return node if isinstance(node, zarr.Group) else None


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _version_issues(
    ome: Any, expected: str | None, location: str
) -> list[ValidationIssue]:
    """NGFF 0.5: the OME-Zarr version MUST be consistent within a hierarchy."""
    if expected is None or not isinstance(ome, dict):
        return []
    version = ome.get("version")
    if isinstance(version, str) and version != expected:
        return [
            ValidationIssue(
                "ome.version",
                f"version '{version}' differs from the root's '{expected}'; the "
                "OME-Zarr version must be consistent within a hierarchy",
                location,
            )
        ]
    return []


def _inspect_image(
    group: zarr.Group,
    ome: Any,
    validator: OMEZarrValidator,
    strict: bool,
    prefix: str = "",
) -> tuple[
    list[dict[str, Any]],
    list[LevelInfo],
    list[ChannelInfo],
    list[LabelInfo],
    list[ValidationIssue],
]:
    """Describe an image group and run the checks the image schema cannot express.

    `prefix` is the image's path inside a plate or well ("" for a root image); it
    is used to say where each issue was found.
    """
    location = prefix or "image"
    issues: list[ValidationIssue] = []

    multiscale = _first_multiscale(ome)
    raw_axes = multiscale.get("axes")
    axes = (
        [a for a in raw_axes if isinstance(a, dict)]
        if isinstance(raw_axes, list)
        else []
    )
    levels, level_issues = _describe_levels(group, multiscale, location)
    issues.extend(level_issues)
    channels = _describe_channels(ome)
    issues.extend(_check_channels(ome, axes, levels, location))

    labels: list[LabelInfo] = []
    if "labels" in group:
        labels_group = group["labels"]
        labels_ome = dict(labels_group.attrs).get("ome")
        listed = labels_ome.get("labels") if isinstance(labels_ome, dict) else None
        label_names = [n for n in listed or [] if isinstance(n, str)]
        for name in label_names:
            label_group = (
                labels_group.get(name) if isinstance(labels_group, zarr.Group) else None
            )
            if not isinstance(label_group, zarr.Group):
                issues.append(
                    ValidationIssue(
                        "ome.labels",
                        f"label '{name}' is listed but no such group exists",
                        _join(prefix, "labels"),
                    )
                )
                continue
            label, label_issues = _describe_label(
                name, label_group, validator, strict, prefix, _dataset_count(multiscale)
            )
            labels.append(label)
            issues.extend(label_issues)

    return axes, levels, channels, labels, issues


#: A piece of a report, in order: issues already found, or a job that finds them.
_Segment = list[ValidationIssue] | Callable[[], list[ValidationIssue]]
_T = TypeVar("_T")


def _start(job: Callable[[], _T], executor: ThreadPoolExecutor | None) -> Future[_T]:
    """Run `job` on `executor`, or right away when there is none."""
    if executor is not None:
        return executor.submit(job)
    done: Future[_T] = Future()
    done.set_result(job())
    return done


def _done(value: _T) -> Future[_T]:
    future: Future[_T] = Future()
    future.set_result(value)
    return future


def _submit(
    segments: Sequence[_Segment], executor: ThreadPoolExecutor | None
) -> list[Future[list[ValidationIssue]]]:
    """Start every job in `segments`; issues already found pass through."""
    return [
        _done(segment) if isinstance(segment, list) else _start(segment, executor)
        for segment in segments
    ]


def _collect(started: Sequence[Future[list[ValidationIssue]]]) -> list[ValidationIssue]:
    """Concatenate the issues of started segments, in their original order."""
    return [issue for future in started for issue in future.result()]


def _check_well(
    well_group: zarr.Group,
    ome: Any,
    validator: OMEZarrValidator,
    strict: bool,
    version: str | None,
    prefix: str = "",
    acquisition_ids: list[Any] | None = None,
    executor: ThreadPoolExecutor | None = None,
) -> list[ValidationIssue]:
    """Check a well's fields of view: each listed image must exist and be a valid image.

    `acquisition_ids` are the ids declared by the enclosing plate; pass None when the
    well is validated on its own, in which case acquisitions cannot be checked. Fields
    are checked concurrently on `executor` when one is given.
    """
    segments = _well_segments(
        well_group, ome, validator, strict, version, prefix, acquisition_ids
    )
    return _collect(_submit(segments, executor))


def _well_segments(
    well_group: zarr.Group,
    ome: Any,
    validator: OMEZarrValidator,
    strict: bool,
    version: str | None,
    prefix: str,
    acquisition_ids: list[Any] | None,
) -> list[_Segment]:
    """The checks of `_check_well`, with one job per field of view."""
    location = prefix or "well"
    segments: list[_Segment] = []
    well = ome.get("well") if isinstance(ome, dict) else None
    images = well.get("images") if isinstance(well, dict) else None
    if not isinstance(images, list):
        return segments  # reported by schema validation

    seen: set = set()
    for i, image in enumerate(images):
        if not isinstance(image, dict) or not isinstance(image.get("path"), str):
            continue  # reported by schema validation
        path = image["path"]
        item = f"ome.well.images.{i}"
        if path in seen:
            segments.append(
                [
                    ValidationIssue(
                        f"{item}.path", f"duplicate image path '{path}'", location
                    )
                ]
            )
            continue
        seen.add(path)

        if acquisition_ids is not None:
            acquisition = image.get("acquisition")
            if acquisition is None:
                if len(acquisition_ids) > 1:
                    segments.append(
                        [
                            ValidationIssue(
                                item,
                                "'acquisition' is required because the plate "
                                "defines several acquisitions",
                                location,
                            )
                        ]
                    )
            elif acquisition not in acquisition_ids:
                segments.append(
                    [
                        ValidationIssue(
                            f"{item}.acquisition",
                            f"acquisition {acquisition!r} is not defined in the "
                            "plate metadata",
                            location,
                        )
                    ]
                )

        if not _PATH_SEGMENT.fullmatch(path):
            continue  # reported by schema validation; do not follow odd paths

        def check_field(path: str = path, item: str = item) -> list[ValidationIssue]:
            field_group = _child_group(well_group, path)
            if field_group is None:
                return [
                    ValidationIssue(
                        f"{item}.path",
                        f"image '{path}' is listed but no such group exists",
                        location,
                    )
                ]
            field_location = _join(prefix, path)
            field_attrs = dict(field_group.attrs)
            field_ome = field_attrs.get("ome")
            issues = [
                ValidationIssue(_dotted(p), message, field_location)
                for p, message in validator.iter_issues(
                    field_attrs, "strict_image" if strict else "image"
                )
            ]
            issues.extend(_version_issues(field_ome, version, field_location))
            issues.extend(
                _inspect_image(
                    field_group, field_ome, validator, strict, field_location
                )[4]
            )
            return issues

        segments.append(check_field)
    return segments


def _names(items: Any) -> list[Any] | None:
    """The `name` of each row/column object, or None if the list is malformed."""
    if not isinstance(items, list):
        return None
    return [item.get("name") if isinstance(item, dict) else None for item in items]


def _check_plate(
    root: zarr.Group,
    ome: Any,
    validator: OMEZarrValidator,
    strict: bool,
    version: str | None,
    executor: ThreadPoolExecutor | None = None,
) -> list[ValidationIssue]:
    """Plate rules the schema cannot express, then every listed well and its fields.

    Wells, and the fields within them, are checked concurrently on `executor` when one
    is given. The issues come out in the same order as in a sequential run.
    """
    # In order: issues already found, or a job that opens a well and returns the
    # well's own segments (its issues, then one job per field of view).
    segments: list[list[ValidationIssue] | Callable[[], list[_Segment]]] = []
    plate = ome.get("plate") if isinstance(ome, dict) else None
    if not isinstance(plate, dict):
        return []  # reported by schema validation

    def add(path: str, message: str) -> None:
        segments.append([ValidationIssue(f"ome.plate.{path}", message, "plate")])

    rows, columns = _names(plate.get("rows")), _names(plate.get("columns"))
    for key, names in (("rows", rows), ("columns", columns)):
        strings = [n for n in names or [] if isinstance(n, str)]
        for dup in sorted({n for n in strings if strings.count(n) > 1}):
            add(key, f"duplicate {key[:-1]} name '{dup}'")

    acquisitions = plate.get("acquisitions")
    acquisition_ids = (
        [a.get("id") for a in acquisitions if isinstance(a, dict)]
        if isinstance(acquisitions, list)
        else []
    )
    for dup_id in sorted(
        {i for i in acquisition_ids if _is_int(i) and acquisition_ids.count(i) > 1}
    ):
        add("acquisitions", f"duplicate acquisition id {dup_id}")

    wells = plate.get("wells")
    seen: set = set()
    for i, well in enumerate(wells if isinstance(wells, list) else []):
        if not isinstance(well, dict) or not isinstance(well.get("path"), str):
            continue  # reported by schema validation
        path = well["path"]
        if path in seen:
            add(f"wells.{i}.path", f"duplicate well path '{path}'")
            continue
        seen.add(path)
        if not _WELL_PATH.fullmatch(path):
            continue  # reported by schema validation; do not follow odd paths
        row_name, column_name = path.split("/")

        # rowIndex, columnIndex and path MUST all refer to the same row/column pair.
        for key, names, name, kind in (
            ("rowIndex", rows, row_name, "row"),
            ("columnIndex", columns, column_name, "column"),
        ):
            index = well.get(key)
            if names is None or not _is_int(index):
                continue  # reported by schema validation
            if not 0 <= index < len(names):
                add(
                    f"wells.{i}.{key}",
                    f"{key} {index} is out of range: the plate has {len(names)} {kind}s",
                )
            elif names[index] != name:
                add(
                    f"wells.{i}.{key}",
                    f"{key} {index} refers to {kind} '{names[index]}' but the path "
                    f"'{path}' names {kind} '{name}'",
                )

        def check_well(path: str = path, i: int = i) -> list[_Segment]:
            well_group = _child_group(root, path)
            if well_group is None:
                return [
                    [
                        ValidationIssue(
                            f"ome.plate.wells.{i}.path",
                            f"well '{path}' is listed but no such group exists",
                            "plate",
                        )
                    ]
                ]
            well_attrs = dict(well_group.attrs)
            well_ome = well_attrs.get("ome")
            issues = [
                ValidationIssue(_dotted(p), message, path)
                for p, message in validator.iter_issues(
                    well_attrs, "strict_well" if strict else "well"
                )
            ]
            issues.extend(_version_issues(well_ome, version, path))
            return [
                issues,
                *_well_segments(
                    well_group,
                    well_ome,
                    validator,
                    strict,
                    version,
                    path,
                    acquisition_ids,
                ),
            ]

        segments.append(check_well)

    # Open every well concurrently, then start each well's field jobs as soon as the
    # well is read; only then wait for the results, in order.
    opened = [
        _done([segment]) if isinstance(segment, list) else _start(segment, executor)
        for segment in segments
    ]
    started = [future for well in opened for future in _submit(well.result(), executor)]
    return _collect(started)


#: Default number of threads that read the wells and fields of a plate or well.
DEFAULT_MAX_WORKERS = 16


def validate(
    path: str | Path, strict: bool = False, max_workers: int | None = None
) -> FilesetReport:
    """Validate an OME-Zarr 0.5 fileset and summarize what it contains.

    Unlike `Reader`, this never fails on malformed metadata: every problem found is
    recorded in the returned report's `errors` instead of being raised.

    A plate is validated as a whole: its own metadata, every well it lists and every
    field of view (and label image) in those wells. A well is validated together with
    its fields. Each issue's `location` says which node it was found in.

    Args:
        path: Path (or URL) to the root OME-Zarr group. Images, plates, wells and
            bioformats2raw layouts are recognized; only a root image is described in
            detail (axes, levels, channels, labels).
        strict: If True, validate against the `strict_*` schemas.
        max_workers: How many wells and fields of a plate or well are read at once
            (default `DEFAULT_MAX_WORKERS`, 16). Reading in parallel matters most for
            remote plates, which need one request per node. 1 reads them one at a
            time. The report is the same either way.

    Returns:
        A `FilesetReport`. `bool(report)` is True when the fileset is valid.

    Raises:
        FileNotFoundError: If `path` does not exist (for URLs: if no Zarr group is
            found there).
        ValueError: If `max_workers` is less than 1.
    """
    workers = DEFAULT_MAX_WORKERS if max_workers is None else max_workers
    if workers < 1:
        raise ValueError(f"max_workers must be at least 1, got {max_workers}")
    location_str = str(path)
    if "://" not in location_str and not Path(location_str).exists():
        raise FileNotFoundError(f"No OME-Zarr group found at '{location_str}'")

    report = FilesetReport(path=location_str, strict=strict)

    try:
        root = zarr.open_group(location_str, mode="r")
    except zarr.errors.GroupNotFoundError:
        if "://" in location_str:  # e.g. a mistyped URL, not a malformed fileset
            raise FileNotFoundError(
                f"No OME-Zarr group found at '{location_str}'"
            ) from None
        report.errors.append(
            ValidationIssue("", "not a Zarr group (no zarr.json found)")
        )
        return report

    report.zarr_format = root.metadata.zarr_format
    if report.zarr_format != 3:
        report.errors.append(
            ValidationIssue(
                "",
                f"Zarr format {report.zarr_format} is not supported; "
                "OME-Zarr 0.5 requires Zarr format 3",
            )
        )

    validator = OMEZarrValidator()
    attrs = dict(root.attrs)
    ome = attrs.get("ome")

    if isinstance(ome, dict):
        version = ome.get("version")
        report.spec_version = version if isinstance(version, str) else None
        creator = ome.get("_creator")
        if isinstance(creator, dict) and creator.get("name"):
            report.creator = str(creator["name"])
    if report.spec_version and report.spec_version != validator.schema_version:
        report.errors.append(
            ValidationIssue(
                "ome.version",
                f"fileset declares OME-Zarr {report.spec_version}, "
                f"but this validator checks {validator.schema_version}",
            )
        )

    report.kind = _kind(ome)
    schema = (
        f"strict_{report.kind}" if strict and report.kind != "bf2raw" else report.kind
    )
    root_location = report.kind if report.kind in ("plate", "well") else "image"
    report.errors.extend(
        ValidationIssue(_dotted(p), message, root_location)
        for p, message in validator.iter_issues(attrs, schema)
    )
    if report.kind != "image":
        report.details = _describe_node(report.kind, ome)
        if report.kind in ("plate", "well"):
            executor = ThreadPoolExecutor(workers) if workers > 1 else None
            try:
                if report.kind == "plate":
                    issues = _check_plate(
                        root, ome, validator, strict, report.spec_version, executor
                    )
                else:
                    issues = _check_well(
                        root,
                        ome,
                        validator,
                        strict,
                        report.spec_version,
                        executor=executor,
                    )
            finally:
                if executor is not None:
                    executor.shutdown(cancel_futures=True)
            report.errors.extend(issues)
        return report  # axes, levels, channels and labels describe a root image only

    report.axes, report.levels, report.channels, report.labels, issues = _inspect_image(
        root, ome, validator, strict
    )
    report.errors.extend(issues)
    return report
