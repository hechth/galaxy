"""Datatypes for alabaster bundles.

Alabaster (https://github.com/ArtifactDB/alabaster.base) serializes Bioconductor
objects (e.g. ``SummarizedExperiment``, ``DataFrame``) to self-contained
directory artifacts instead of opaque RDS/RData files. Every alabaster object is
a directory containing an ``OBJECT`` descriptor file - pretty-printed JSON with a
``type`` property plus a type-specific block, e.g.::

    {
        "type": "summarized_experiment",
        "summarized_experiment": {
            "version": "1.0",
            "dimensions": [1000, 4]
        }
    }

Child objects are saved in nested subdirectories (``assays/``, ``column_data/``,
``other_columns/``, ...), each with its own ``OBJECT`` file; bulk data lives in
formats like HDF5 or CSV. Files and directories with a leading underscore are
reserved for application-specific metadata and are not treated as part of the
object structure here. This datatype represents such a bundle - as produced by
``saveObject()`` or ``saveAlabasterObjects()`` - as a single dataset.
"""

import json
import logging
import os
from collections.abc import Iterable
from typing import Optional

from galaxy.datatypes.metadata import (
    ListParameter,
    MetadataElement,
)
from galaxy.datatypes.protocols import (
    DatasetHasHidProtocol,
    DatasetProtocol,
)

from .data import Directory

log = logging.getLogger(__name__)

OBJECT_FILENAME = "OBJECT"
MAX_SEARCH_DEPTH = 10
MAX_OBJECTS = 1000


class Alabaster(Directory):
    """Class representing an alabaster bundle of Bioconductor object artifacts.

    >>> import json, os, shutil, tempfile
    >>> bundle = tempfile.mkdtemp(prefix="alabaster-doctest-")
    >>> os.makedirs(os.path.join(bundle, "other_columns", "1"))
    >>> for directory in [bundle, os.path.join(bundle, "other_columns", "1")]:
    ...     with open(os.path.join(directory, "OBJECT"), "w") as fh:
    ...         _ = fh.write(json.dumps({"type": "data_frame", "data_frame": {"version": "1.1"}}))
    >>> [path for path, _ in Alabaster.find_objects(bundle)]
    ['', 'other_columns/1']
    >>> shutil.rmtree(bundle)
    """

    file_ext = "alabaster"

    MetadataElement(
        name="object_types",
        default=(),
        desc="Types of the alabaster objects in the bundle (root object first)",
        param=ListParameter,
        readonly=True,
        visible=True,
        no_value=(),
    )

    def set_meta(self, dataset: DatasetProtocol, **kwd) -> None:
        objects = self.find_objects(dataset.extra_files_path)
        if not objects:
            log.debug("No alabaster %s descriptor file found in %s", OBJECT_FILENAME, dataset.extra_files_path)
            return
        dataset.metadata.object_types = tuple(dict.fromkeys(str(descriptor["type"]) for _, descriptor in objects if descriptor.get("type")))

    def set_peek(self, dataset: DatasetProtocol, **kwd) -> None:
        if not dataset.dataset.purged:
            object_types = dataset.metadata.object_types
            if object_types:
                previewed = ", ".join(object_types[:4])
                if len(object_types) > 4:
                    previewed += f", +{len(object_types) - 4} more"
                dataset.blurb = f"alabaster bundle ({previewed})"
            else:
                dataset.blurb = "alabaster bundle"
        else:
            dataset.peek = "file does not exist"
            dataset.blurb = "file purged from disk"

    def display_data(
        self,
        trans,
        dataset: DatasetHasHidProtocol,
        preview: bool = False,
        filename: Optional[str] = None,
        to_ext: Optional[str] = None,
        **kwd,
    ):
        if preview:
            bundle_root = self._find_bundle_root(dataset.extra_files_path)
            if bundle_root:
                headers = kwd.get("headers", {})
                headers["content-type"] = "application/json"
                return self._yield_user_file_content(trans, dataset, os.path.join(bundle_root, OBJECT_FILENAME), headers), headers

        return super().display_data(trans, dataset, preview, filename, to_ext, **kwd)

    def to_archive(self, dataset: DatasetProtocol, name: str = "") -> Iterable:
        # The base implementation only archives extra files for composite or HTML
        # datasets - an alabaster dataset has no main file at all, so archive the
        # full bundle contents instead.
        rel_paths = []
        file_paths = []
        for fpath, rpath in self._walk_bundle(dataset.extra_files_path):
            rel_paths.append(os.path.join(name, rpath))
            file_paths.append(fpath)
        return zip(file_paths, rel_paths)

    @classmethod
    def find_objects(cls, root_directory: str, max_depth: int = MAX_SEARCH_DEPTH, max_objects: int = MAX_OBJECTS) -> list[tuple[str, dict]]:
        """Return ``(relative_path, descriptor)`` for every alabaster object in the bundle.

        An object is any directory containing an ``OBJECT`` descriptor file, in
        line with the recursive discovery of ``alabaster.base::listObjects()``.
        The bundle root itself may be an object (relative path ``""``) or just
        contain objects (bundles from ``saveAlabasterObjects()``). Unreadable or
        malformed descriptors are skipped; the search is bounded in depth and
        object count.
        """
        objects = []
        for current_dir, dir_names, file_names in os.walk(root_directory):
            relative_dir = os.path.relpath(current_dir, root_directory)
            depth = 0 if relative_dir == "." else relative_dir.count(os.sep) + 1
            if depth >= max_depth:
                # Search bound: never descend deeper than max_depth.
                dir_names.clear()
            # Directories with a leading underscore are reserved for applications.
            dir_names[:] = sorted(d for d in dir_names if not d.startswith("_"))
            if OBJECT_FILENAME in file_names:
                descriptor = cls._load_object_file(os.path.join(current_dir, OBJECT_FILENAME))
                if descriptor:
                    relative_path = "" if relative_dir == "." else relative_dir.replace(os.sep, "/")
                    objects.append((relative_path, descriptor))
                    if len(objects) >= max_objects:
                        break
        # Root object first, children sorted by path.
        objects.sort(key=lambda entry: (entry[0] != "", entry[0]))
        return objects

    @classmethod
    def _load_object_file(cls, object_file_path: str) -> Optional[dict]:
        try:
            with open(object_file_path) as fh:
                descriptor = json.load(fh)
        except (OSError, ValueError):
            log.debug("Could not parse alabaster descriptor file %s", object_file_path)
            return None
        if not isinstance(descriptor, dict):
            log.debug("Alabaster descriptor file %s is not a JSON object", object_file_path)
            return None
        return descriptor

    @classmethod
    def _find_bundle_root(cls, extra_files_path: str) -> Optional[str]:
        """Return the directory holding the root ``OBJECT`` file, if there is one.

        Mirrors the zarr store-root logic: the bundle may sit directly in
        ``extra_files_path`` or inside a single (wrapper) subdirectory, e.g.
        after unpacking an archive. Bundles without a single root object
        (``saveAlabasterObjects()`` output) return None.
        """
        if os.path.isfile(os.path.join(extra_files_path, OBJECT_FILENAME)):
            return extra_files_path
        try:
            entries = [entry for entry in os.listdir(extra_files_path) if not entry.startswith("_")]
        except OSError:
            return None
        if len(entries) == 1:
            subdirectory = os.path.join(extra_files_path, entries[0])
            if os.path.isfile(os.path.join(subdirectory, OBJECT_FILENAME)):
                return subdirectory
        return None

    @staticmethod
    def _walk_bundle(extra_files_path: str) -> Iterable[tuple[str, str]]:
        """Yield absolute and relative file paths of everything in the bundle."""
        for root, _, file_names in os.walk(extra_files_path):
            for file_name in file_names:
                file_path = os.path.join(root, file_name)
                yield file_path, os.path.relpath(file_path, extra_files_path)
