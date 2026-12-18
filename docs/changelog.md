# Changelog

## Unreleased

### Added

- `validate()` now checks that every multiscale level's array (images and labels) has `dimension_names` equal to
  the axis names, in order, which OME-Zarr 0.5 requires. A missing or different `dimension_names` is an error
  ([#45](https://github.com/Turku-BioImaging/ome-zarr-io/issues/45)).
- `validate()` now reports a level whose array shape clearly contradicts its `scale`: along each axis, a level must
  cover the same extent as level 0 (shape × scale) to within one pixel of the coarser level
  ([#45](https://github.com/Turku-BioImaging/ome-zarr-io/issues/45)).
- `validate(max_workers=...)` and `ome-zarr-io validate --max-workers N`.

### Changed

- Plates and wells are validated in parallel (16 threads by default), so remote plates validate much faster: IDR's
  `idr0010/76-45.ome.zarr` (384 wells) went from about 8 minutes to under 20 seconds
  ([#46](https://github.com/Turku-BioImaging/ome-zarr-io/issues/46)). The report is the same as before, in the same
  order.

## 0.15.1 (2026-12-18)

### Fixed

- `validate()` no longer rejects an image that has `omero` metadata but no channel axis. The OME-Zarr 0.5
  spec makes the channel axis optional, so such an image has one channel, and one `omero` channel
  describes it. More than one is still an error. The channel axis is now found by its type
  (`"channel"`), as the spec defines it, rather than by the name `"c"`. Some IDR datasets
  (e.g. idr0066) were affected.
- `PlateWriter.close()` (and leaving its `with` block) now runs `ome_zarr_io.validate()` on the
  whole plate, so it agrees with `Reader.validate()` and the CLI. It used to check only the plate
  and well schemas.

### Deprecated

| Deprecated | Use instead |
|---|---|
| `ome_zarr_io.validator` (module; removed without a warning in 0.15.0, restored with one) | `ome_zarr_io.validate(path)`, or `Reader(path).validate()` |

## 0.15.0 (2026-12-18)

This release removes APIs that were deprecated or never documented. Each has a replacement that has been available
since 0.14.0 or earlier.

### Removed

| Removed | Use instead |
|---|---|
| `Writer(omero_metadata=Omero(...))` | `Writer(channels=...)` with a dict or list (see below) |
| An `Omero` object in `Writer(channels=...)` | A dict or list; passing an `Omero` now raises `TypeError` |
| `ome_zarr_io.Omero` | Nothing: describe channels with `channels=`. `Omero` stays in `ome_zarr_io.schema_models` as the metadata model `Reader` uses |
| `Writer(colors="random")` | Nothing: channels without a color always get an automatic one |
| `downscale_method="gaussian"` | `downscale_method="mean"` (it was an alias) |
| `Writer.add_labels(downscale_levels=...)` | Nothing: a label always gets as many levels as its image |
| `schema_models.create_axes`, `create_yx_axes` … `create_tczyx_axes`, `create_2d_axes`, `create_3d_axes` | `Writer(axis_units={...}, scale_transformations={...})`. `create_axes` ignored the pixel sizes it was given |
| `schema_models.create_scale_transformation`, `create_translation_transformation` | `ScaleTransformation(scale=...)`, `TranslationTransformation(translation=...)` |
| `schema_models.AxisType`, `schema_models.TransformationType` | Plain strings (`"space"`, `"scale"`, ...) |

### Changed

- **One validation answer.** `Reader.validate()` now runs exactly the checks of `ome_zarr_io.validate()`: the schemas
  plus the checks that need the data on disk (array dimensions, level counts, scale values, label dtypes, ...).
  Before, it checked the schemas only, so some invalid images passed. It still raises
  `jsonschema.exceptions.ValidationError` if the image is invalid, now listing every issue, and returns the
  `FilesetReport` (truthy) instead of `True` when it is valid.
- An unknown `downscale_method` now raises `ValueError`. It used to fall back to `"mean"` silently.

### Deprecated

These still work but emit a `DeprecationWarning`, and will be removed in a later release.

| Deprecated | Use instead |
|---|---|
| `Reader.get_validation_errors()` | `ome_zarr_io.validate(path).errors` (messages are now `ValidationIssue` strings) |
| `Reader.report()` | `ome_zarr_io.validate(path)` |
| `ome_zarr_io.OMEZarrValidator` | `ome_zarr_io.validate(path)`, or `Reader(path).validate()`. The schema validator is internal |

### Migrating from `Omero` objects

An `Omero` with `Channel`s maps directly onto `channels=`:

```python
import numpy as np
from ome_zarr_io import Writer

image = np.random.randint(0, 4096, size=(2, 64, 64), dtype=np.uint16)

# Before: omero_metadata=Omero(channels=[
#     Channel(label="DAPI", color="0000FF", window=Window(start=0, min=0, end=4095, max=4095)),
#     Channel(label="GFP", color="00FF00"),
# ])
Writer(
    "migrated.ome.zarr",
    image,
    ["c", "y", "x"],
    {"y": "micrometer", "x": "micrometer"},
    channels={
        "DAPI": {"color": "0000FF", "window": {"start": 0, "min": 0, "end": 4095, "max": 4095}},
        "GFP": {"color": "00FF00"},  # no window given: Fiji-style auto-contrast
    },
    overwrite=True,
).write()
```

A channel without a window used to get the full data range; pass `"window": "minmax"` to keep that behaviour.
