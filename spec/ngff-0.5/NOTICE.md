# OME-Zarr (NGFF) 0.5 specification

`index.bs` is the source (Bikeshed format) of the OME-Zarr / OME-NGFF specification, version 0.5.
It is copied **unmodified** from the `ome/ngff` repository:

- Source: https://github.com/ome/ngff/blob/0.5.2/0.5/index.bs
- Tag `0.5.2` (2025-01-28), commit `5cdf83b6806b5e500477c7af69dae9ed2adcf77d`
- Rendered version: https://ngff.openmicroscopy.org/specifications/0.5/index.html

Copyright © 2020-2025 OME® (U. Dundee). OME trademark rules apply.

The specification is licensed under the
[W3C Software and Document License](https://www.w3.org/Consortium/Legal/2015/copyright-software-and-document),
as stated in the repository's
[LICENSE.md](https://github.com/ome/ngff/blob/main/LICENSE.md).

It is kept here so that people and tools working on ome-zarr-io can read and cite the spec text
offline. It is not part of the `ome-zarr-io` package. The JSON schemas the library validates
against are bundled separately, under `src/ome_zarr_io/spec/0.5/schemas/`.

To update it, replace `index.bs` with the file from a newer tag and update the tag and commit
above. Do not edit `index.bs` itself; pre-commit excludes `spec/` so its whitespace is kept as
published.
