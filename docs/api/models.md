# Models and helpers

## Axes

```{eval-rst}
.. autoclass:: ome_zarr_io.Axis
   :members:
   :undoc-members:
```

## Channel windows

Describe channels with the `channels=` argument of {py:class}`~ome_zarr_io.Writer` (see
[Channels and display windows](../guides/channels.md)). A channel's `window` can be given as a
{py:class}`~ome_zarr_io.schema_models.Window` when all four values are known in advance.

```{eval-rst}
.. autoclass:: ome_zarr_io.schema_models.Window
   :members:
   :undoc-members:
```

## Helpers

```{eval-rst}
.. autofunction:: ome_zarr_io.random_colors
```
