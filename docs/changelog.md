# Changelog

## 0.15.0 (unreleased)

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

- An unknown `downscale_method` now raises `ValueError`. It used to fall back to `"mean"` silently.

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
