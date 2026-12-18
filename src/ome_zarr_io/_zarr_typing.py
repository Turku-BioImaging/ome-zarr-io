"""Typed access to zarr nodes and their attributes.

zarr-python types attribute values as a JSON union and ``group[key]`` as
``Array | Group``, so indexing metadata or a child node needs narrowing at every
use. These helpers narrow once, without changing runtime behaviour: they are
plain lookups plus ``cast``.
"""

from typing import Any, Dict, Union, cast

import zarr


def attrs_of(node: Union[zarr.Group, zarr.Array]) -> Dict[str, Any]:
    """A shallow copy of ``node.attrs`` as a plain dict."""
    return dict(node.attrs)


def ome_of(node: Union[zarr.Group, zarr.Array]) -> Dict[str, Any]:
    """A shallow copy of ``node.attrs["ome"]``, or ``{}`` if it is absent."""
    return dict(cast(Dict[str, Any], node.attrs.get("ome", {})))


def group_at(parent: zarr.Group, path: str) -> zarr.Group:
    """``parent[path]``, typed as the group it is expected to be."""
    return cast(zarr.Group, parent[path])


def array_at(parent: zarr.Group, path: str) -> zarr.Array:
    """``parent[path]``, typed as the array it is expected to be."""
    return cast(zarr.Array, parent[path])
