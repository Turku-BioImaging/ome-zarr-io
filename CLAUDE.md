# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

`ome-zarr-io` is a Python library (and small CLI) for writing, reading and validating
OME-Zarr 0.5 multiscale images and high-content-screening plates, built on NumPy, Dask and
zarr-python v3 (zarr format 3 only). Package name on PyPI: `ome-zarr-io`; import name:
`ome_zarr_io`. Source lives under `src/ome_zarr_io/` (src-layout); the bundled NGFF 0.5 JSON
schemas live under `src/ome_zarr_io/spec/0.5/schemas/`. User documentation (Sphinx + MyST)
lives in `docs/` (`guides/`, `api/`).

## Reference
For the NGFF (OME-Zarr 0.5) spec, refer to the pages in https://ngff.openmicroscopy.org/specifications/0.5/index.html

Reference datasets that this project can validate against:
- https://livingobjects.ebi.ac.uk/idr/zarr/v0.5/idr0010/76-45.ome.zarr
- https://livingobjects.ebi.ac.uk/idr/zarr/v0.5/idr0090/190129.zarr
- https://livingobjects.ebi.ac.uk/idr/zarr/v0.5/idr0066/ExpD_chicken_embryo_MIP.ome.zarr
- https://livingobjects.ebi.ac.uk/idr/zarr/v0.5/idr0066/ExpA_VIP_ASLM_on.zarr
- https://livingobjects.ebi.ac.uk/idr/zarr/v0.5/idr0062A/6001240_labels.zarr
- https://livingobjects.ebi.ac.uk/idr/zarr/v0.5/idr0157/Asterella%20gracilis%20SWE/IMG_1033-1112%20Asterella%20gracilis%20(Mannia%20gracilis)%20stature.ome.zarr
- https://livingobjects.ebi.ac.uk/idr/zarr/v0.5/idr0051/180712_H2B_22ss_Courtney1_20180712-163837_p00_c00_preview.zarr
- https://livingobjects.ebi.ac.uk/idr/zarr/v0.5/idr0026/3.66.9-6.141020_15-41-29.00.ome.zarr


## Commands

```bash
# Setup (creates venv/, installs package + dev deps, sets up pre-commit)
./setup-dev.sh
source venv/bin/activate

# Tests
pytest                                  # full suite (~40 s)
pytest tests/test_reader.py             # single file
pytest tests/test_reader.py::test_name  # single test
pytest -m "not slow"                    # skip slow-marked tests
make test-cov                           # tests + coverage (term-missing + html)

# Lint / format / type-check (all three are enforced in CI)
black src/ tests/
black --check src/ tests/
ruff check src/ tests/                  # lint; config in pyproject.toml [tool.ruff]
ruff check --fix src/ tests/            # apply ruff's safe autofixes
mypy src/                               # needs Python 3.12+ (numpy's stubs)
make check                              # black --check + ruff + mypy + pytest, as CI does

# Docs and CLI
make docs                               # sphinx-build -W (warnings are errors)
ome-zarr-io validate <path-or-url> [--strict] [--json|--quiet]
python -m ome_zarr_io validate ...      # same, without the entry point
```

Test configuration notes:

- pytest is configured in `pyproject.toml` (`[tool.pytest.ini_options]`) with
  `filterwarnings = error`: **any warning fails a test**, so new code that warns needs tests
  that expect it with `pytest.warns`.
- Tests build axis lists with `make_axes("tczyx", unit=..., time_unit=...)` from
  `tests/axes_helpers.py`; the library itself takes axes via `Writer(axis_units=...)`.
- `tests/test_docs_snippets.py` executes every `python` code block in `README.md` and
  `docs/**/*.md` (and `ome-zarr-io ...` lines in `bash` blocks). Changing a public API means
  updating the docs examples too, or the tests fail. Use `<!-- skip-test -->` above a block
  that cannot run.

CI (`.github/workflows/`):

- `ci-cd.yml`: a `lint` job on Python 3.13 (`black --check`, `ruff check`, `mypy`) and a `test`
  job on Python 3.11/3.12/3.13/3.14 (`pytest --cov`, then Codecov upload). On a published
  GitHub release it also builds and publishes to PyPI (Trusted Publishing); the build needs
  both jobs to pass.
- `docs.yml`: builds the Sphinx docs on every PR (warnings are errors) and deploys to GitHub
  Pages from `main`.

## Architecture

The public API is re-exported from `src/ome_zarr_io/__init__.py`: `Writer`, `PlateWriter`,
`Reader`, `PhysicalSize`, `LevelTransform`, `validate`, `FilesetReport`,
`ValidationIssue`, `Axis`, `random_colors`. Removals and migrations are recorded in
`docs/changelog.md`; add an entry there for any user-visible change.

- **`schema_models.py`**: dataclasses mirroring the OME-Zarr 0.5 `image.schema` (`Axis`,
  `Dataset`, `Multiscale`, `OMEMetadata`, `OMEZarrImageMetadata`, `Omero`/`Channel`/`Window`,
  `ScaleTransformation`/`TranslationTransformation`). Each has `to_dict()`, and
  `OMEZarrImageMetadata.from_dict()` parses zarr attrs back into objects (used by `Reader`).
  Also holds `validate_tczyx_axis_ordering`, which requires axes to appear in
  `t, c, z, y, x` order.
  **The last two axes are always assumed to be Y, X** by the rest of the codebase.

- **`channels.py`**: turns plain-Python channel descriptions (`Writer(channels=...)`: a dict
  keyed by label, or a list of labels or dicts) into `ChannelSpec`s and then into OMERO
  metadata (an `Omero` model). Handles color normalization, automatic distinct colors
  (`random_colors`, seeded) and windows (`"auto"` = Fiji-style auto-contrast, `"minmax"`,
  explicit). NGFF 0.5 requires every channel to have a color and a window, so missing ones are
  always filled in. `Omero` objects are not accepted as input.

- **`downscaler.py`** (`Downscaler`): builds the pyramid (Y/X only). Level `L` is computed
  directly from the original with block size `downscale_factor ** L` (an integer >= 2):
  `"mean"` (default, intensity) averages blocks via `da.coarsen` (rounded back for integer
  dtypes), `"nearest"` (labels) strides, keeping discrete values; any other method raises
  `ValueError`. Spatial sizes are `floor(n / factor**L)`, so image and label pyramids
  always have the same shapes. `validate_downscale_levels` clamps requested levels to what the
  smallest spatial dimension supports and warns (`UserWarning`) instead of raising. Also
  computes per-level `ScaleTransformation`s (Y/X scale × `downscale_factor ** level`); array
  shapes must stay consistent with this.

- **`writer.py`** (`Writer`): the image write path. Accepts a NumPy or Dask array plus `dims`
  and `axis_units` (list of `Axis` or a per-dimension dict), optional `scale_transformations`
  dict, `channels`, `name`, and downscale settings.
  - `write(chunks, shards, compressors)`: creates a zarr v3 group, writes one array per level
    (`create_array` with `dimension_names = dims`, then `zarr_array[:] = np.asarray(level)`,
    so each level is fully materialized in memory, not written lazily), resolves channel
    metadata (needs level-0 data for auto windows), and sets the `ome` attributes.
  - `Writer.from_existing(path)`: attaches to an image already on disk. `write()` is then
    disabled; only the two methods below are allowed.
  - `add_labels(name, array, ..., source_level=None)`: writes `labels/<name>` with its own
    `ome.multiscales` and `ome.image-label`, and lists the name in `labels/zarr.json`'s
    `ome.labels`. Labels must be integer dtype, default to `"nearest"`, always get **the same
    number of levels as the image**, and may be given at a
    coarser `source_level` (upscaled to level 0 first by nearest-neighbour repetition).
  - `add_channels(array, channels)`: appends channels along `c` to every level (same dtype
    and non-`c` shape as the image, new unique labels) and extends `omero.channels`. It rolls
    back the `c` resize if writing fails.

- **`plate.py`** (`PlateWriter`): writes HCS plates as `plate/<row>/<column>/<field>`, each
  field written with `Writer`. Rows and columns are declared up front (they define
  `rowIndex`/`columnIndex`). Plate and well metadata are rewritten after every `add_field`, so
  an interrupted acquisition leaves a valid partial plate. By default, `check_consistency`
  requires all fields to match the first one's dims, axes and channels. Usable as a context
  manager.

- **`reader.py`** (`Reader`, `PhysicalSize`, `LevelTransform`): opens an image group
  read-only (for a plate, open a field such as `plate.zarr/A/1/0`). Provides:
  - `validate()`: runs `ome_zarr_io.validate` on the image, raises `ValidationError` if invalid,
    returns the `FilesetReport` otherwise (`get_validation_errors()` and `report()` are
    deprecated wrappers)
  - `channel_names` and `get_channel(name, level, as_type)`, which resolve channels by OMERO
    label against the raw `omero.channels` list, so unlabeled channels don't shift indices
  - `label_names` and `get_label(...)`
  - `dims`, `axes`, `n_levels`
  - `level_transforms` and `get_level_transform(level)`, which compose dataset and
    multiscale transforms
  - `get_physical_size()` / `get_voxel_size()`
  - `resample(array, from_level, to_level, kind=..., method=...)`

  `as_type="dask"` uses `_to_dask`, which takes blocks that are whole multiples of the
  shard/chunk shape, not one task per chunk. `as_type="numpy"` reads straight from zarr
  without going through dask. Negative `level` counts from the coarsest level in
  `get_channel`/`get_label`.

- **`resample.py`** (`resample_array`): moves arrays between pyramid-level grids
  (`"nearest"`, `"mean"` for downscaling, `"linear"` for upscaling via scipy), then crops or
  edge-pads to the exact stored level shape.

- **`_validator.py`** (`OMEZarrValidator`, internal; the top-level name is deprecated): loads
  every `*.schema` under
  `spec/<version>/schemas/` into a `referencing.Registry` (keyed by `$id`) and validates
  attribute dicts with `Draft202012Validator`. Schema type names (`"image"`, `"label"`,
  `"plate"`, `"well"`, `"ome_zarr"`, and `strict_*` variants) map to `<type>.schema` files.
  `iter_issues` yields the individual errors.

- **`report.py`** (`validate`, `FilesetReport`, `ValidationIssue`): **the** validation entry
  point; every other public validation path (`Reader.validate`, the CLI) goes through it. Validates a whole
  fileset (image, plate with all wells/fields/labels, well, or bioformats2raw layout, local
  or URL) and **never raises on bad metadata**. Problems go into `report.errors` with a
  location. `bool(report)` / `is_valid`, `to_dict()`, `raise_if_invalid()`.

- **`_zarr_typing.py`** (private): `attrs_of`, `ome_of`, `group_at`, `array_at`. zarr types
  attribute values as a JSON union and `group[key]` as `Array | Group`; use these helpers
  (plain lookups plus `cast`) instead of `# type: ignore` when reading metadata or child
  nodes.

- **`cli.py`** / **`__main__.py`**: `ome-zarr-io validate` on top of `report.validate`. Exit
  status 0 = valid, 1 = invalid, 2 = usage error or unreadable target. Remote URLs need the
  `[remote]` extra.

### Key invariants to preserve when editing

- Axis order is fixed to `t, c, z, y, x` (subsets allowed, relative order kept).
  `validate_tczyx_axis_ordering` enforces it, and downscaling/scale logic hardcodes "last two
  dims = Y, X".
- Only zarr format 3 is written; there is no v2 path. Arrays carry `dimension_names` equal to
  the axis names.
- Every OMERO channel written must have a color and a window (spec requirement).
- Label pyramids reuse the parent image's transforms/axes and always have the same number of
  levels as the image, so `add_labels()` requires the image to already be on disk.
- Removing or renaming public API is a breaking change: deprecate first (a
  `DeprecationWarning` naming the replacement) and remove in a later minor release, with a
  migration entry in `docs/changelog.md`.

### Code style

- Annotations use the modern forms: `list[int]`, `dict[str, Any]`, `X | None`, `A | B`, and
  `Sequence`/`Mapping`/`Callable` from `collections.abc`. Ruff's `UP` rules enforce this;
  `ruff check --fix` converts old-style code.

## Git and GitHub conventions

- Do not add AI attribution trailers to commits or PRs.
- Keep purely mechanical changes (reformatting, autofixes) in their own commit and list its
  hash in `.git-blame-ignore-revs`. A PR with such a commit must be merged with **"Create a
  merge commit"**: squash and rebase merges rewrite the hash, so the entry would no longer
  match anything on `main`.

## Definition of done

A task is done when:

1. `pytest` passes in full. Warnings are errors, and README/docs code blocks are executed.
2. New behaviour has tests. Any new or changed metadata path has a test that writes, reads
   back with `Reader` and checks `validate()` (or `ome_zarr_io.validate(...)`).
3. `black --check src tests`, `ruff check src tests` and `mypy src` all pass (`make check` runs
   these and the tests). Fix type errors properly; a new `# type: ignore` needs a specific
   error code and a reason.
4. User-facing changes are reflected in `docs/guides/`, `docs/api/` and `README.md`, and
   `make docs` builds without warnings.
