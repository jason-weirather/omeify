"""The Python baseline and complete image-I/O installation are public contracts."""
from __future__ import annotations

import ast
import importlib
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest
from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

from omeify import MultichannelImage, PixelSize

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def project():
    with (ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def test_minimum_python_and_stdlib_toml(project):
    assert sys.version_info >= (3, 12), "Run the tests on a supported interpreter"
    supported = SpecifierSet(project["project"]["requires-python"])
    assert "3.11.99" not in supported
    for version in ("3.12.0", "3.13.0", "3.14.0"):
        assert version in supported
    assert project["tool"]["ruff"]["target-version"] == "py312"


def test_complete_image_io_dependencies_are_unconditional(project):
    requirements = [Requirement(value) for value in project["project"]["dependencies"]]
    for name in ("numpy", "tifffile", "czifile", "pyisyntax", "imagecodecs", "zarr", "fsspec", "ome-schema"):
        selected = [r for r in requirements if r.name == name]
        assert len(selected) == 1, name
        assert selected[0].marker is None, name
    assert "http" in next(r for r in requirements if r.name == "fsspec").extras
    assert not any(r.name in {"tomli", "ome-zarr-models"} for r in requirements)
    assert not {"zarr", "czi"}.intersection(project["project"].get("optional-dependencies", {}))


def test_baseline_environment_definitions_and_selected_floors(project):
    assert (ROOT / "Dockerfile").read_text().splitlines()[0] == "FROM python:3.12-slim"
    assert "  - python=3.12" in (ROOT / "environment.yml").read_text().splitlines()
    environment = default_environment()
    environment.update(python_version="3.12", python_full_version="3.12.0")
    active = [Requirement(value) for value in project["project"]["dependencies"]]
    active = {r.name: r for r in active if r.marker is None or r.marker.evaluate(environment)}
    for line in (ROOT / "constraints/python312-min.txt").read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            requirement = Requirement(line)
            specifiers = list(requirement.specifier)
            assert len(specifiers) == 1 and specifiers[0].operator == "=="
            assert specifiers[0].version in active[requirement.name].specifier


def test_all_source_test_and_example_syntax_supports_python312():
    # Grammar checks complement, but cannot replace, the real Python 3.12 test run.
    for directory in ("omeify", "tests", "examples"):
        for path in (ROOT / directory).rglob("*.py"):
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 12))


@pytest.mark.parametrize("module", ["czifile", "isyntax", "imagecodecs", "omeschema", "zarr", "fsspec", "aiohttp"])
def test_required_image_io_dependencies_import_without_skip(module):
    importlib.import_module(module)


def test_subclass_factories_preserve_types_and_lifetimes():
    class SpecializedImage(MultichannelImage):
        pass

    values = np.arange(30, dtype=np.uint16).reshape(5, 6)
    image = SpecializedImage.from_array(values, axes="YX", pixel_size=PixelSize(1, 1, "µm"))
    assert type(image) is SpecializedImage and not image.is_open
    with image as opened:
        assert opened is image
        handle = opened[0]
        with SpecializedImage.from_channels([handle]) as selected:
            assert type(selected) is SpecializedImage
            np.testing.assert_array_equal(selected[0].asarray(), values)
        # Cropped views deliberately return a semantic wrapper, not the reader subclass.
        with opened.crop(1, 4, 2, 5) as cropped:
            np.testing.assert_array_equal(cropped.asarray(), values[1:4, 2:5])
    with pytest.raises(RuntimeError):
        handle.asarray()
