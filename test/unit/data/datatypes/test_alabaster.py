"""Unit tests for the alabaster datatype — run with: pytest test/unit/data/datatypes/test_alabaster.py

Bundle fixtures are built programmatically following the on-disk format written
by alabaster.base (https://github.com/ArtifactDB/alabaster.base): an ``OBJECT``
JSON descriptor per object directory, child objects in nested subdirectories.
"""

import json
import os
import tempfile

from galaxy.datatypes.alabaster import Alabaster

from .util import (
    MockDatasetDataset,
    MockMetadata,
)


class MockBundleDataset:
    """Minimal stand-in for a directory-backed dataset instance."""

    def __init__(self, extra_files_path):
        self.metadata = MockMetadata()
        # Mirrors the MetadataElement defaults a real dataset gets from init_meta.
        self.metadata.object_types = ()
        self.extra_files_path = extra_files_path
        self.dataset = MockDatasetDataset(extra_files_path)
        self.peek = ""
        self.blurb = ""


def write_object(directory, type_name, block=None):
    """Create a directory with an OBJECT descriptor like alabaster.base::saveObjectFile()."""
    os.makedirs(directory, exist_ok=True)
    descriptor = {"type": type_name, type_name: {"version": "1.0", **(block or {})}}
    with open(os.path.join(directory, "OBJECT"), "w") as fh:
        json.dump(descriptor, fh, indent=4)


def write_file(path, content="placeholder\n"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(content)


def make_dataframe_bundle(extra_files_path):
    """A single DataFrame saved with saveObject() directly into extra_files_path."""
    write_object(extra_files_path, "data_frame")
    write_file(os.path.join(extra_files_path, "basic_columns.h5"))
    write_object(os.path.join(extra_files_path, "other_columns", "1"), "data_frame")
    write_object(os.path.join(extra_files_path, "column_annotations", "1"), "factor")
    write_file(os.path.join(extra_files_path, "_metadata.json"), "{}\n")


def make_se_bundle(directory):
    """A SummarizedExperiment object directory with nested child objects."""
    write_object(directory, "summarized_experiment", {"dimensions": [1000, 4]})
    write_object(os.path.join(directory, "row_data"), "data_frame")
    write_object(os.path.join(directory, "column_data"), "data_frame")
    write_object(os.path.join(directory, "assays", "count_data"), "hdf5_dense_array")
    write_file(os.path.join(directory, "assays", "count_data", "matrix.h5"))


def test_find_objects_dataframe_bundle():
    with tempfile.TemporaryDirectory() as extra_files_path:
        make_dataframe_bundle(extra_files_path)
        objects = Alabaster.find_objects(extra_files_path)
        # Root object first, children sorted; the underscore file is no object.
        assert [path for path, _ in objects] == ["", "column_annotations/1", "other_columns/1"]
        assert objects[0][1]["type"] == "data_frame"


def test_set_meta_dataframe_bundle():
    alabaster = Alabaster()
    with tempfile.TemporaryDirectory() as extra_files_path:
        make_dataframe_bundle(extra_files_path)
        dataset = MockBundleDataset(extra_files_path)
        alabaster.set_meta(dataset)
        assert dataset.metadata.object_types == ("data_frame", "factor")

        alabaster.set_peek(dataset)
        assert dataset.blurb == "alabaster bundle (data_frame, factor)"


def test_set_meta_se_bundle():
    alabaster = Alabaster()
    with tempfile.TemporaryDirectory() as extra_files_path:
        make_se_bundle(extra_files_path)
        dataset = MockBundleDataset(extra_files_path)
        alabaster.set_meta(dataset)
        # Root object first, then depth-first in sorted directory order.
        assert dataset.metadata.object_types == ("summarized_experiment", "hdf5_dense_array", "data_frame")
        alabaster.set_peek(dataset)
        assert dataset.blurb == "alabaster bundle (summarized_experiment, hdf5_dense_array, data_frame)"


def test_layout_wrapper_subdirectory():
    """Zip/tar extraction may wrap the saved bundle into a single subdirectory."""
    alabaster = Alabaster()
    with tempfile.TemporaryDirectory() as extra_files_path:
        make_se_bundle(os.path.join(extra_files_path, "my_experiment"))
        dataset = MockBundleDataset(extra_files_path)
        alabaster.set_meta(dataset)
        assert dataset.metadata.object_types[0] == "summarized_experiment"
        objects = Alabaster.find_objects(extra_files_path)
        assert objects[0][0] == "my_experiment"
        assert Alabaster._find_bundle_root(extra_files_path) == os.path.join(extra_files_path, "my_experiment")


def test_layout_multi_object_bundle():
    """saveAlabasterObjects() writes several top-level objects and no root OBJECT."""
    alabaster = Alabaster()
    with tempfile.TemporaryDirectory() as extra_files_path:
        make_se_bundle(os.path.join(extra_files_path, "se1"))
        make_se_bundle(os.path.join(extra_files_path, "se2"))
        dataset = MockBundleDataset(extra_files_path)
        alabaster.set_meta(dataset)
        assert dataset.metadata.object_types == ("summarized_experiment", "hdf5_dense_array", "data_frame")
        # Without a single root object there is no bundle root to preview.
        assert Alabaster._find_bundle_root(extra_files_path) is None


def test_malformed_descriptor_is_skipped():
    alabaster = Alabaster()
    with tempfile.TemporaryDirectory() as extra_files_path:
        write_object(extra_files_path, "data_frame")
        write_file(os.path.join(extra_files_path, "other_columns", "1", "OBJECT"), "not {{{ valid json")
        dataset = MockBundleDataset(extra_files_path)
        alabaster.set_meta(dataset)  # must not raise
        assert dataset.metadata.object_types == ("data_frame",)


def test_descriptor_without_type_is_ignored_in_metadata():
    with tempfile.TemporaryDirectory() as extra_files_path:
        write_file(os.path.join(extra_files_path, "OBJECT"), json.dumps({"nonsense": True}))
        dataset = MockBundleDataset(extra_files_path)
        Alabaster().set_meta(dataset)  # must not raise
        assert dataset.metadata.object_types == ()


def test_plain_directory_has_no_objects():
    alabaster = Alabaster()
    with tempfile.TemporaryDirectory() as extra_files_path:
        write_file(os.path.join(extra_files_path, "readme.txt"))
        dataset = MockBundleDataset(extra_files_path)
        alabaster.set_meta(dataset)
        assert dataset.metadata.object_types == ()
        alabaster.set_peek(dataset)
        assert dataset.blurb == "alabaster bundle"


def test_set_peek_purged():
    with tempfile.TemporaryDirectory() as extra_files_path:
        dataset = MockBundleDataset(extra_files_path)
        dataset.dataset.purged = True
        Alabaster().set_peek(dataset)
        assert dataset.peek == "file does not exist"
        assert dataset.blurb == "file purged from disk"


def test_peek_truncates_many_types():
    alabaster = Alabaster()
    with tempfile.TemporaryDirectory() as extra_files_path:
        write_object(extra_files_path, "summarized_experiment")
        for i, type_name in enumerate(["data_frame", "factor", "hdf5_dense_array", "string_factor", "atomic_vector"]):
            write_object(os.path.join(extra_files_path, "assays", str(i)), type_name)
        dataset = MockBundleDataset(extra_files_path)
        alabaster.set_meta(dataset)
        alabaster.set_peek(dataset)
        # 6 distinct types, only the first 4 are listed in the blurb.
        assert dataset.blurb.endswith(", +2 more)")


def test_search_bound_depth():
    with tempfile.TemporaryDirectory() as extra_files_path:
        deep = extra_files_path
        write_object(extra_files_path, "data_frame")
        for _ in range(5):
            deep = os.path.join(deep, "child")
            write_object(deep, "data_frame")
        objects = Alabaster.find_objects(extra_files_path, max_depth=2)
        # Objects at relative depth 0, 1 and 2 are found, deeper ones are not descended into.
        assert len(objects) == 3


def test_search_bound_max_objects():
    with tempfile.TemporaryDirectory() as extra_files_path:
        for i in range(5):
            write_object(os.path.join(extra_files_path, f"obj{i}"), "data_frame")
        assert len(Alabaster.find_objects(extra_files_path, max_objects=2)) == 2


def test_underscore_directories_are_not_objects():
    with tempfile.TemporaryDirectory() as extra_files_path:
        make_se_bundle(extra_files_path)
        write_object(os.path.join(extra_files_path, "_intermediates", "scratch"), "data_frame")
        paths = [path for path, _ in Alabaster.find_objects(extra_files_path)]
        assert all(not path.startswith("_") for path in paths)


def test_to_archive_contains_whole_bundle():
    with tempfile.TemporaryDirectory() as extra_files_path:
        make_se_bundle(extra_files_path)
        with tempfile.TemporaryDirectory() as name_dir:
            archive_entries = list(Alabaster().to_archive(MockBundleDataset(extra_files_path), name=name_dir))
        file_paths, rel_paths = zip(*archive_entries)
        assert os.path.isfile(file_paths[0])
        expected = {
            "OBJECT",
            os.path.join("row_data", "OBJECT"),
            os.path.join("column_data", "OBJECT"),
            os.path.join("assays", "count_data", "OBJECT"),
            os.path.join("assays", "count_data", "matrix.h5"),
        }
        assert {os.path.relpath(rel, name_dir) for rel in rel_paths} == expected
