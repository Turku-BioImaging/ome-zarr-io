# Roadmap

## 1. OME-Zarr 0.6 support

Spec: https://ngff.openmicroscopy.org/specifications/0.6/index.html (latest release).

0.6 keeps zarr v3 storage but replaces the 0.5 transform model with named
`coordinateSystems` and transforms that declare their `input`/`output`, and adds many
transform types (affine, rotation, mapAxis, displacements, sequence, bijection, ...).
`ome.version` becomes `"0.6"` and must be consistent within a hierarchy.

**Done when:** 0.6 datasets validate and read with `Reader` as well as 0.5 ones do, and
`Writer`/`PlateWriter` can write valid 0.6 on request, with 0.5 still fully supported.

### 1.1 Validation
- [ ] Bundle the 0.6 JSON schemas under `src/ome_zarr_io/spec/0.6/schemas/`.
- [ ] Choose the schema set from each group's `ome.version` in `_validator.py` and
      `report.validate`, and report an error when versions are mixed within a hierarchy.
- [ ] Validate all 0.6 transform types, even those the library cannot yet apply.
- [ ] `ome-zarr-io validate` reports the detected version (text and `--json`).
- [ ] Find public 0.6 sample datasets and add them to the reference list in `CLAUDE.md`
      and the `samples-validator` run.

### 1.2 Data model and reading
- [ ] Model `coordinateSystems` (axes with `type`, `unit`, `discrete`) in `schema_models.py`.
- [ ] Model transforms with `input`/`output`, including `identity`, `sequence`,
      `mapAxis`, `affine` and `rotation`; keep unknown types as opaque dicts instead of failing.
- [ ] `OMEZarrImageMetadata.from_dict()` parses both 0.5 and 0.6.
- [ ] `Reader`: `dims`, `axes`, `level_transforms`, `get_physical_size()` and
      `get_voxel_size()` work on 0.6 images and give the same results for equivalent
      0.5/0.6 data.
- [ ] Expose the image's coordinate systems on `Reader`, e.g. `Reader.coordinate_systems`.
- [ ] Labels and plates/wells: read 0.6 metadata.

### 1.3 Writing
- [ ] `Writer(..., ngff_version="0.5" | "0.6")`, with 0.5 as the default at first.
- [ ] Multiscale datasets keep the allowed forms (scale, or scale then translation),
      written in the 0.6 format with the input/output coordinate systems.
- [ ] `add_labels()` / `add_channels()` keep the parent image's version and refuse to mix.
- [ ] `PlateWriter` writes 0.6 plates and wells.
- [ ] Round-trip tests: write, read back with `Reader`, `validate()`, for both versions.
- [ ] Decide when 0.6 becomes the default, and announce it in `docs/changelog.md` one
      release ahead. Prerequisite: napari-ome-zarr and neuroglancer read 0.6 (see 7).

### 1.4 Later / out of scope for the first release
- Scene-level transforms between images, and the API to build them.
- Applying non-scale transforms (affine, displacements, coordinates) when reading or
  resampling.
- Converting 0.5 to 0.6: see section 8 (upgrading older datasets).

### 1.5 Docs
- [ ] Guide section on versions: what 0.6 changes and how to choose a version.
- [ ] API docs for new models and parameters; changelog entries.

## 2. Faster downscaling and writing

Today `Downscaler` builds each level from the full-resolution image with `da.coarsen` +
`np.mean`, and `Writer.write()` loads each level fully into memory
(`zarr_array[:] = np.asarray(level)`) before writing it. Remove these costs before
considering new backends.

**Done when:** a benchmarked reference pyramid (see 2.1) writes at least N× faster with
peak memory bounded by a few shards rather than a whole level, with identical output.

### 2.1 Measure first
- [ ] Add a benchmark suite (pytest-benchmark or asv) covering 2D, 3D/5D and
      uint8/uint16/float32 images of realistic size (e.g. 4k × 4k × Z × C, 5 levels).
- [ ] Record time and peak memory for: downscaling, compression, and storage writes.
- [ ] Profile to find where the time actually goes before choosing among 2.2–2.4.

### 2.2 Algorithmic
- [ ] Build level `L` from level `L-1` instead of from the original: about 1.33× one pass
      over the data instead of N×. Results stay exact because
      `floor(floor(n/f)/f) == floor(n/f²)`; keep intermediates in float for integer dtypes
      so they are rounded only once.
- [ ] Avoid the float64 upcast: sum in float32 where it is exact enough, or use
      `reshape(...).sum()` with a suitable accumulator dtype.
- [ ] Tests that the new path matches the current output bit-for-bit (or within a
      documented tolerance for floats).

### 2.3 Streaming writes
- [ ] Write all levels with one `da.store` call (or similar), so level 0 is read once and
      reading, downscaling, compression and writing overlap.
- [ ] Align dask chunks to the zarr shard (or chunk) shape so no two tasks write the same
      shard.
- [ ] Bound peak memory; make the scheduler and number of workers configurable.
- [ ] Same for `add_labels()` and `add_channels()`.

### 2.4 Optional backends (only if 2.1 shows a compute hotspot after 2.2–2.3)
- [ ] numba kernel for block mean as an optional extra.
- [ ] CuPy path for data already on the GPU. Copying host data to the GPU and back costs
      more than a box mean saves, so this is not a general speedup.
- Rust extension: not planned. NumPy block reduction is already close to memory
  bandwidth, and per-platform wheels add a lot of build and release work.

### 2.5 Compression and I/O tuning
- [ ] Benchmark codecs (zstd/blosc levels, shuffle) and thread settings, and document
      recommended defaults.
- [ ] Docs: guidance on choosing chunks/shards for large images.

## 3. Reading whole plates

`Reader` opens one image, so a plate must be read field by field via paths such as
`plate.zarr/A/1/0`.

**Done when:** a plate can be opened once and browsed by row, column, well and field,
without building paths by hand.

- [ ] `PlateReader(path)`: plate metadata (`rows`, `columns`, `wells`, acquisitions) and
      `field(row, column, index)` returning a `Reader`.
- [ ] Iterate wells/fields, and skip missing wells in partial plates.
- [ ] Helper to load one channel and level across all wells (e.g. a dict keyed by well, or
      a stacked dask array when shapes match).
- [ ] Validation hook: `PlateReader.validate()` on top of `report.validate`.
- [ ] Docs guide for HCS reading; round-trip tests with `PlateWriter`.

## 4. Writing data in pieces

`Writer.write()` writes a complete image in one call.

**Done when:** an image can be created empty and filled region by region or time point
by time point, with the pyramid kept consistent, and the result validates at every step.

- [ ] Create an image of a given shape/dtype without data (`Writer.create(...)` or similar).
- [ ] `write_region(slices, data)`: write into level 0 and recompute only the affected
      blocks of the lower levels (regions aligned to `downscale_factor ** n_levels`, or the
      edges recomputed).
- [ ] `append_timepoint(data)` / grow along `t`, as `add_channels()` grows along `c`.
- [ ] Defer channel windows (`"auto"`) until data is complete, or recompute them on request.
- [ ] Builds on the streaming writes in 2.3.

## 5. Downscaling Z

The pyramid only downscales Y and X, so coarse levels of near-isotropic 3D data (e.g.
light-sheet) stay large in Z.

**Done when:** pyramids can optionally downscale Z, read back with correct
transforms, and validate.

- [ ] `Writer(..., downscale_axes="zyx")` (default stays `"yx"`), possibly with per-axis
      factors.
- [ ] Update `Downscaler`, the scale transformations, `validate_downscale_levels`, and
      everything that assumes "only the last two axes are downscaled" (`Writer.from_existing`,
      `add_labels`, `Reader.resample`, `resample_array`).
- [ ] Labels follow the image's downscaling axes.
- [ ] Tests for anisotropic inputs and for Z smaller than Y/X.

## 6. Writing to remote storage

Remote URLs can be read with the `[remote]` extra, but writing to object storage is
neither documented nor tested.

**Done when:** `Writer` and `PlateWriter` can write to S3/GCS-compatible stores, and this
is tested in CI against a local emulator.

- [ ] Accept zarr store objects and fsspec/obstore URLs as `Writer` / `PlateWriter`
      targets.
- [ ] CI tests against a local S3 emulator (e.g. MinIO or moto).
- [ ] Docs: credentials, recommended shard sizes for object storage, and costs of
      rewriting metadata (e.g. `PlateWriter` rewrites plate metadata after every field).

## 7. Compatibility with other tools

napari (with the napari-ome-zarr plugin) and neuroglancer are the key viewers: the team
visualizes this library's output in napari, and neuroglancer must work too. Other tools
are checked less deeply.

**Done when:** CI shows that images, labels and plates written by this library open
correctly in napari (napari-ome-zarr) and neuroglancer, for every NGFF version this
library writes, and a feature that would break either viewer is caught before release.

### 7.1 napari + napari-ome-zarr (key)
- [ ] CI job (headless Qt, e.g. `QT_QPA_PLATFORM=offscreen`) that opens written datasets
      with napari-ome-zarr and checks the resulting layers, not just that loading succeeds:
  - one image layer per channel, with names, colormaps and contrast limits from
    `omero` (colors, windows),
  - multiscale data with the right number of levels and shapes,
  - `scale` (and `translate`) matching the physical pixel sizes and units,
  - labels opened as label layers, aligned with the image,
  - plates and wells opening as expected.
- [ ] Cover the writer's options: 2D to 5D, all dtypes, sharded and unsharded,
      `add_labels(source_level=...)`, `add_channels()`.
- [ ] Track the plugin's NGFF version support; do not make 0.6 the default output (1.3)
      until napari-ome-zarr reads it.
- [ ] Pin tested versions and run a scheduled job against the latest releases, so plugin
      updates that break reading are noticed.
- [ ] Docs: "Viewing in napari" guide.

### 7.2 neuroglancer (key)
- [ ] CI job that serves written datasets over HTTP (with CORS) and loads them in
      neuroglancer through its Python package and headless Chrome, checking that layers
      load without errors and that dimensions, scales and units are correct.
- [ ] Confirm that the codecs and layouts this library writes (zarr v3, sharding,
      compressors, chunk key encoding) are supported by neuroglancer, and document any
      writer settings to avoid.
- [ ] Labels open as segmentation layers.
- [ ] Track neuroglancer's 0.6 support, as for napari.
- [ ] Docs: "Viewing in neuroglancer" guide, including how to serve local data.

### 7.3 Other tools
- [ ] Read output of this library with ome-zarr-py and the reference ngff-validator in CI.
- [ ] Read datasets written by ome-zarr-py, ngff-zarr and bioformats2raw.
- [ ] Repeat for 0.6 once section 1 lands.

## 8. Upgrading older datasets (0.4 → 0.5 → 0.6)

Much existing data is OME-Zarr 0.4, which is zarr v2. Moving to 0.5 means changing both the
zarr format (v2 → v3) and the metadata layout.

**Done when:** `ome-zarr-io upgrade` turns valid 0.4 images, labels and plates into valid
0.5 (and 0.6) datasets, and the result validates and reads with `Reader`.

- [ ] Metadata conversion as a chain of single-version steps (0.4 → 0.5, 0.5 → 0.6), so 0.6
      reuses the 0.5 step:
  - move attributes under the `ome` key and add `ome.version`; drop per-object `version`
    fields,
  - add `dimension_names` to arrays from the axes,
  - convert multiscales, labels, plate and well metadata.
- [ ] Two modes for the array data:
  - **metadata only:** write v3 `zarr.json` files that point at the existing chunks
    (`chunk_key_encoding: v2`, v2 compressors mapped to v3 codecs). Fast and copies no
    data, but only possible when every codec maps; otherwise fail with a clear message.
  - **copy:** write a new dataset, optionally re-chunked and sharded, using the streaming
    writer from 2.3.
- [ ] Write to a new location by default; in-place upgrade only with an explicit flag,
      and only in metadata-only mode, after a dry run.
- [ ] `--dry-run` reporting what would change and whether metadata-only is possible.
- [ ] Validate the 0.4 input first (needs the 0.4 schemas, or a minimal 0.4 check) and
      the output afterwards.
- [ ] Python API (`ome_zarr_io.upgrade(src, dst, target_version=...)`) with the CLI on top.
- [ ] Tests on 0.4 data written by ome-zarr-py and on 0.4 versions of the reference
      datasets.

## 9. Toward 1.0

- [ ] Decide what 1.0 requires (at least reading/validating 0.6, section 1.1–1.2).
- [ ] Document the deprecation policy: how many minor releases a deprecated API is kept.
- [ ] Document the supported Python versions and when old ones are dropped.
- [ ] Review the public API (`__init__.py` exports) for names to settle before 1.0.
