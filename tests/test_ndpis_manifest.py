"""Manifest parsing and file identity tests independent of slide decoding."""

from pathlib import Path

import pytest

from omeify.io.ndpis import read_ndpis

_HEADER = "[NanoZoomer Digital Pathology Image Set]\r\n"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_explicit_numeric_order_and_relative_paths(tmp_path, encoding):
    directory = tmp_path / "pyramids"
    directory.mkdir()
    files = [directory / f"filter {i} (µm) = test.NDPI" for i in range(12)]
    for path in files:
        path.touch()
    (tmp_path / "another.ndpi").touch()
    lines = ["; comment", "NoImages = 12", "Version=1"]
    lines += [f"Image{i}=pyramids\\{files[i].name}" for i in reversed(range(len(files)))]
    manifest = tmp_path / "set.ndpis"
    manifest.write_bytes((_HEADER + "\r\n".join(lines)).encode(encoding))
    assert read_ndpis(str(manifest)) == tuple(files)


@pytest.mark.parametrize("prefix", ["NoImages=1\n", _HEADER])
def test_complete_assignment_list(tmp_path, prefix):
    member = tmp_path / "channel.ndpi"
    member.touch()
    manifest = tmp_path / "set.ndpis"
    manifest.write_text(prefix + "Image0=channel.ndpi")
    assert read_ndpis(manifest) == (member,)


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "Image0=a.ndpi",
        "NoImages=0",
        "NoImages=2\nImage0=a.ndpi",
        "NoImages=1\nImage0=a.ndpi\nImage1=b.ndpi",
        "NoImages=2\nImage0=a.ndpi\nImage2=b.ndpi",
        _HEADER + "Image0=a.ndpi\nImage2=b.ndpi",
        "NoImages=1\nImage1=a.ndpi",
        "NoImages=1\nImage0=a.ndpi\nImage00=b.ndpi",
        "NoImages=1\nNoImages=1\nImage0=a.ndpi",
        "NoImages=1\nImage0=a.ndpi\nImageZ=b.ndpi",
        "NoImages=2\nImage0=a.ndpi\nImage1=./a.ndpi",
        "NoImages=1\nImage0=",
        "NoImages=1\nImage0=a.ndpi\nMalformed",
        "[unrelated]\nNoImages=1\nImage0=a.ndpi",
        "NoImages=1\nImage0=a.ndpi\0",
    ],
)
def test_malformed_set(tmp_path, bad):
    (tmp_path / "a.ndpi").touch()
    (tmp_path / "b.ndpi").touch()
    manifest = tmp_path / "set.ndpis"
    manifest.write_text(bad)
    with pytest.raises(ValueError, match="NDPIS"):
        read_ndpis(manifest)


@pytest.mark.parametrize(
    "path",
    [
        "/root.ndpi", "../outside.ndpi", r"..\outside.ndpi", r"C:\data\outside.ndpi",
        "D:slide.ndpi", r"\\host\share\slide.ndpi", "https://host/slide.ndpi", "other.tif",
    ],
)
def test_reject_nonlocal_or_non_ndpi_paths(tmp_path, path):
    manifest = tmp_path / "set.ndpis"
    manifest.write_text(_HEADER + f"Image0={path}")
    with pytest.raises(ValueError, match="relative .ndpi"):
        read_ndpis(manifest)


def test_member_identity_and_containment(tmp_path):
    root = tmp_path / "set"
    root.mkdir()
    manifest = root / "set.ndpis"
    first = root / "first.ndpi"
    first.touch()
    second = root / "second.ndpi"
    manifest.write_text(_HEADER + "NoImages=2\nImage0=first.ndpi\nImage1=second.ndpi")
    with pytest.raises(FileNotFoundError, match="Image1"):
        read_ndpis(manifest)
    second.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        read_ndpis(manifest)
    second.rmdir()
    second.hardlink_to(first)
    with pytest.raises(ValueError, match="Duplicate"):
        read_ndpis(manifest)
    second.unlink()
    target = tmp_path / "outside.ndpi"
    target.touch()
    second.symlink_to(target)
    with pytest.raises(ValueError, match="outside"):
        read_ndpis(manifest)


def test_manifest_size_and_encoding(tmp_path: Path):
    manifest = tmp_path / "set.ndpis"
    manifest.write_bytes(b"\xff\xff")
    with pytest.raises(ValueError, match="UTF-8"):
        read_ndpis(manifest)
    manifest.write_bytes(b" " * (2**20 + 1))
    with pytest.raises(ValueError, match="exceeds"):
        read_ndpis(manifest)
