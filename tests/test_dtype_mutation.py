from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile
from click.testing import CliRunner

from omeify import PixelSize, mutate
from omeify.io import OMETiffReader
from omeify.cli import main
from omeify.io._writer.precision import round_float32_mantissa


def _write_float_ome(path: Path, data: np.ndarray, names: list[str] | None = None) -> None:
    channel_names = names or [f"Marker {index + 1}" for index in range(data.shape[0])]
    tifffile.imwrite(
        path,
        data,
        ome=True,
        tile=(16, 16),
        photometric="minisblack",
        metadata={
            "axes": "CYX",
            "PhysicalSizeX": 0.5,
            "PhysicalSizeXUnit": "µm",
            "PhysicalSizeY": 0.6,
            "PhysicalSizeYUnit": "µm",
            "Channel": {"Name": channel_names},
        },
    )


def _write_indica_float(path: Path, data: np.ndarray) -> None:
    channels = "".join(
        f'<channel id="{index}" name="Marker {index + 1}" min="0" max="150"/>'
        for index in range(data.shape[0])
    )
    dimensions = "".join(
        f'<dimension sizeX="{data.shape[2]}" sizeY="{data.shape[1]}" '
        f'ifd="{index}" channel="{index}" level="0"/>'
        for index in range(data.shape[0])
    )
    description = (
        "<indica><image><pixels>"
        + dimensions
        + "</pixels><channels>"
        + channels
        + "</channels></image></indica>"
    )
    with tifffile.TiffWriter(path, bigtiff=True) as writer:
        for index, plane in enumerate(data):
            options = {
                "tile": (16, 16),
                "description": description if index == 0 else None,
                "software": "IndicaLabsImageWriter synthetic" if index == 0 else False,
                "metadata": None,
            }
            if index == 0:
                options["resolution"] = (20_000.0, 25_000.0)
                options["resolutionunit"] = "CENTIMETER"
            writer.write(plane, **options)


def test_auto_preserves_integer_scale_when_float_values_show_integer_ancestry(
    tmp_path: Path,
) -> None:
    source = tmp_path / "integer-like.ome.tif"
    output = tmp_path / "integer-like.uint8.ome.tif"
    base = (np.arange(2 * 64 * 64, dtype=np.uint16) % 151).astype(np.float32)
    data = base.reshape(2, 64, 64)
    data[:, 1::8, 1::8] += np.float32(0.25)
    _write_float_ome(source, data, names=["DAPI", "PanCK"])

    report = mutate(
        source,
        output,
        input_format="ome_tiff",
        dtype="uint8",
        range_mode="auto",
        compression="Uncompressed",
        tile_size=16,
        pyramid_levels=0,
    )

    channels = report["dtype_mutation"]["channels"]
    assert [channel["mapping"]["name"] for channel in channels] == [
        "identity",
        "identity",
    ]
    assert channels[0]["integer_lattice_evidence"]["classification"] == "strong"
    assert channels[0]["mapping"]["quantum_source_units_per_output_code"] == 1.0
    assert channels[0]["mapping"]["exact_output_code_minimum_from_source_bounds"] == 0
    assert channels[0]["mapping"]["exact_output_code_maximum_from_source_bounds"] == 150
    assert channels[0]["anticipated_loss"]["clipped_finite_pixels"] == 0
    assert (
        channels[0]["anticipated_loss"]["theoretical_maximum_absolute_error_source_units"]
        == 0.5
    )

    with OMETiffReader(output) as reader:
        assert reader.dtype == np.dtype("uint8")
        assert reader.pixel_size == PixelSize(0.5, 0.6, "µm")
        np.testing.assert_array_equal(reader.asarray(), np.rint(data).astype(np.uint8))


def test_auto_preserves_1500_count_scale_in_uint16_but_rescales_for_uint8(
    tmp_path: Path,
) -> None:
    source = tmp_path / "wide-integer-like.ome.tif"
    uint16_output = tmp_path / "wide.uint16.ome.tif"
    uint8_output = tmp_path / "wide.uint8.ome.tif"
    data = (np.arange(64 * 64, dtype=np.uint16) % 1501).astype(np.float32).reshape(1, 64, 64)
    data[:, 2::16, 2::16] += np.float32(0.25)
    _write_float_ome(source, data, names=["Wide"])

    uint16_report = mutate(
        source,
        uint16_output,
        input_format="ome_tiff",
        dtype="uint16",
        range_mode="auto",
        compression="Uncompressed",
        tile_size=16,
        pyramid_levels=0,
    )
    uint16_channel = uint16_report["dtype_mutation"]["channels"][0]
    assert uint16_channel["mapping"]["name"] == "identity"
    assert uint16_channel["source"]["integer_code_span_bits"] == 11
    assert (
        uint16_channel["source"]["smallest_unsigned_dtype_after_unit_rounding"]
        == "uint16"
    )

    uint8_report = mutate(
        source,
        uint8_output,
        input_format="ome_tiff",
        dtype="uint8",
        range_mode="auto",
        compression="Uncompressed",
        tile_size=16,
        pyramid_levels=0,
    )
    uint8_channel = uint8_report["dtype_mutation"]["channels"][0]
    assert uint8_channel["mapping"]["name"] == "zero_anchored_linear"
    assert uint8_channel["mapping"]["source_upper"] == 1500.0
    assert uint8_channel["mapping"]["quantum_source_units_per_output_code"] == pytest.approx(
        1500.0 / 255.0
    )
    assert uint8_channel["anticipated_loss"]["clipped_finite_pixels"] == 0


def test_auto_does_not_percentile_clip_a_rare_bright_pixel(tmp_path: Path) -> None:
    source = tmp_path / "bright-outlier.ome.tif"
    output = tmp_path / "bright-outlier.uint8.ome.tif"
    data = (np.arange(64 * 64, dtype=np.uint16) % 151).astype(np.float32).reshape(1, 64, 64)
    data[0, -1, -1] = 1000.0
    _write_float_ome(source, data, names=["Outlier"])

    report = mutate(
        source,
        output,
        input_format="ome_tiff",
        dtype="uint8",
        range_mode="auto",
        compression="Uncompressed",
        tile_size=16,
        pyramid_levels=0,
    )
    channel = report["dtype_mutation"]["channels"][0]
    assert channel["source"]["sample_percentiles"]["p99_9"] < 200
    assert channel["mapping"]["source_upper"] == 1000.0
    assert channel["mapping"]["exact_output_code_maximum_from_source_bounds"] == 255
    assert channel["anticipated_loss"]["clipped_finite_pixels"] == 0


def test_mutate_reads_indica_float_source_directly_without_float_ome_intermediate(
    tmp_path: Path,
) -> None:
    source = tmp_path / "halo-float.tif"
    output = tmp_path / "halo-uint16.ome.tif"
    data = (np.arange(2 * 32 * 48, dtype=np.uint16) % 151).astype(np.float32)
    data = data.reshape(2, 32, 48)
    data[:, 1::8, 1::8] += np.float32(0.25)
    _write_indica_float(source, data)

    report = mutate(
        source,
        output,
        input_format="indica",
        dtype="uint16",
        range_mode="auto",
        compression="Uncompressed",
        tile_size=16,
        pyramid_levels=0,
    )

    assert report["options"]["input_format"] == "indica"
    assert report["input_file"]["pixel_size"] == [0.5, 0.4, "µm"]
    assert all(
        channel["mapping"]["name"] == "identity"
        for channel in report["dtype_mutation"]["channels"]
    )
    with OMETiffReader(output) as reader:
        assert reader.channel_names == ("Marker 1", "Marker 2")
        np.testing.assert_array_equal(reader.asarray(), np.rint(data).astype(np.uint16))


def test_auto_uses_zero_anchored_scaling_when_subinteger_values_look_continuous(
    tmp_path: Path,
) -> None:
    source = tmp_path / "continuous.ome.tif"
    output = tmp_path / "continuous.uint16.ome.tif"
    data = np.linspace(0.0, 1.0, 2 * 64 * 64, dtype=np.float32).reshape(2, 64, 64)
    _write_float_ome(source, data)

    report = mutate(
        source,
        output,
        input_format="ome_tiff",
        dtype="uint16",
        range_mode="auto",
        compression="Uncompressed",
        tile_size=16,
        pyramid_levels=0,
    )

    channels = report["dtype_mutation"]["channels"]
    assert all(
        channel["mapping"]["name"] == "zero_anchored_linear" for channel in channels
    )
    assert all(
        channel["integer_lattice_evidence"]["classification"] == "weak"
        for channel in channels
    )
    assert channels[1]["mapping"]["source_upper"] == pytest.approx(1.0)
    assert channels[1]["mapping"]["quantum_source_units_per_output_code"] == pytest.approx(
        1.0 / 65535.0
    )
    assert channels[1]["anticipated_loss"]["sample_output_code_maximum"] == 65535

    expected = np.empty_like(data, dtype=np.uint16)
    for channel_index, channel in enumerate(channels):
        mapping = channel["mapping"]
        expected[channel_index] = np.rint(
            (data[channel_index].astype(np.float64) - mapping["offset_source_units"])
            / mapping["quantum_source_units_per_output_code"]
        ).astype(np.uint16)
    with OMETiffReader(output) as reader:
        np.testing.assert_array_equal(reader.asarray(), expected)


def test_auto_preserves_broad_source_scale_when_unit_rounding_loss_is_small(
    tmp_path: Path,
) -> None:
    source = tmp_path / "broad-continuous.ome.tif"
    preserved = tmp_path / "broad-preserved.ome.tif"
    scaled = tmp_path / "broad-scaled.ome.tif"
    data = np.linspace(0.0, 150.0, 64 * 64, dtype=np.float32).reshape(1, 64, 64)
    _write_float_ome(source, data, names=["Broad"])

    preserved_report = mutate(
        source,
        preserved,
        input_format="ome_tiff",
        dtype="uint8",
        range_mode="auto",
        compression="Uncompressed",
        tile_size=16,
        pyramid_levels=0,
    )
    channel = preserved_report["dtype_mutation"]["channels"][0]
    assert channel["integer_lattice_evidence"]["classification"] == "weak"
    assert channel["mapping"]["name"] == "identity"
    assert channel["automatic_preserve_assessment"]["unit_rounding_loss_within_limit"]

    scaled_report = mutate(
        source,
        scaled,
        input_format="ome_tiff",
        dtype="uint8",
        range_mode="auto",
        auto_max_normalized_rmse=0.0,
        compression="Uncompressed",
        tile_size=16,
        pyramid_levels=0,
    )
    scaled_channel = scaled_report["dtype_mutation"]["channels"][0]
    assert scaled_channel["mapping"]["name"] == "zero_anchored_linear"


def test_preserve_mode_forces_source_scale_and_rejects_an_unrepresentable_range(
    tmp_path: Path,
) -> None:
    source = tmp_path / "preserve.ome.tif"
    output = tmp_path / "preserve.uint8.ome.tif"
    data = np.linspace(0.0, 1.0, 32 * 32, dtype=np.float32).reshape(1, 32, 32)
    _write_float_ome(source, data)

    report = mutate(
        source,
        output,
        input_format="ome_tiff",
        dtype="uint8",
        range_mode="preserve",
        compression="Uncompressed",
        tile_size=16,
        pyramid_levels=0,
    )
    assert report["dtype_mutation"]["channels"][0]["mapping"]["name"] == "identity"
    with OMETiffReader(output) as reader:
        np.testing.assert_array_equal(reader.asarray(), np.rint(data[0]).astype(np.uint8))

    too_wide = tmp_path / "too-wide.ome.tif"
    _write_float_ome(
        too_wide,
        np.linspace(0.0, 300.0, 32 * 32, dtype=np.float32).reshape(1, 32, 32),
    )
    with pytest.raises(ValueError, match="does not fit uint8"):
        mutate(
            too_wide,
            tmp_path / "too-wide.uint8.ome.tif",
            input_format="ome_tiff",
            dtype="uint8",
            range_mode="preserve",
            compression="Uncompressed",
            tile_size=16,
            pyramid_levels=0,
        )


def test_auto_rejects_negative_values_and_full_range_maps_them_explicitly(
    tmp_path: Path,
) -> None:
    source = tmp_path / "negative.ome.tif"
    output = tmp_path / "negative.uint8.ome.tif"
    data = np.linspace(-2.0, 3.0, 64 * 64, dtype=np.float32).reshape(1, 64, 64)
    _write_float_ome(source, data, names=["Signed"])

    with pytest.raises(ValueError, match="negative pixels"):
        mutate(
            source,
            output,
            input_format="ome_tiff",
            dtype="uint8",
            range_mode="auto",
            compression="Uncompressed",
            tile_size=16,
            pyramid_levels=0,
        )
    assert not output.exists()

    report = mutate(
        source,
        output,
        input_format="ome_tiff",
        dtype="uint8",
        range_mode="full",
        compression="Uncompressed",
        tile_size=16,
        pyramid_levels=0,
    )
    mapping = report["dtype_mutation"]["channels"][0]["mapping"]
    assert mapping["name"] == "full_range_linear"
    assert mapping["offset_source_units"] == pytest.approx(-2.0)
    assert mapping["source_lower"] == pytest.approx(-2.0)
    assert mapping["source_upper"] == pytest.approx(3.0)

    with OMETiffReader(output) as reader:
        converted = reader.asarray()
        assert int(converted.min()) == 0
        assert int(converted.max()) == 255


def test_mutation_rejects_nonfinite_values_before_writing(tmp_path: Path) -> None:
    source = tmp_path / "nonfinite.ome.tif"
    output = tmp_path / "nonfinite.uint16.ome.tif"
    data = np.zeros((1, 32, 32), dtype=np.float32)
    data[0, 2, 3] = np.nan
    data[0, 4, 5] = np.inf
    _write_float_ome(source, data)

    with pytest.raises(ValueError, match="NaN=1, \\+Inf=1"):
        mutate(
            source,
            output,
            input_format="ome_tiff",
            dtype="uint16",
            compression="Uncompressed",
            tile_size=16,
            pyramid_levels=0,
        )
    assert not output.exists()


def test_mutation_cli_emits_structured_per_channel_report(tmp_path: Path) -> None:
    source = tmp_path / "cli-source.ome.tif"
    output = tmp_path / "cli-output.ome.tif"
    report_path = tmp_path / "mutation.json"
    data = (np.arange(2 * 32 * 48, dtype=np.uint16) % 201).astype(np.float32)
    _write_float_ome(source, data.reshape(2, 32, 48), names=["A", "B"])

    result = CliRunner().invoke(
        main,
        [
            "mutate",
            str(source),
            "--output",
            str(output),
            "--input-format",
            "ome_tiff",
            "--dtype",
            "uint8",
            "--range-mode",
            "auto",
            "--compression",
            "Uncompressed",
            "--tile-size",
            "16",
            "--pyramid-levels",
            "0",
            "--output-json",
            str(report_path),
        ],
    )

    assert result.exit_code == 0, result.output
    # Explicit --output-json keeps the detailed report in the file; routine CLI
    # output is now one short completion line rather than silent success.
    assert result.output.startswith("Wrote ")
    assert "sampled verification passed" in result.output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["operation"] == "dtype"
    assert report["dtype_mutation"]["protocol_version"] == "1.0"
    assert report["dtype_mutation"]["target_dtype"] == "uint8"
    assert [item["channel_name"] for item in report["dtype_mutation"]["channels"]] == [
        "A",
        "B",
    ]
    assert output.exists()


def test_mutation_python_api_supports_convert_channel_rename_semantics(
    tmp_path: Path,
) -> None:
    source = tmp_path / "rename-source.ome.tif"
    name_output = tmp_path / "rename-by-name.ome.tif"
    index_output = tmp_path / "rename-by-index.ome.tif"
    data = np.arange(3 * 16 * 16, dtype=np.float32).reshape(3, 16, 16)
    _write_float_ome(source, data, names=["A", "B", "C"])

    name_report = mutate(
        source,
        name_output,
        input_format="ome_tiff",
        dtype="uint16",
        range_mode="full",
        rename_channels={"A": "Alpha", "C": "Gamma"},
        rename_channels_by="name",
        compression="Uncompressed",
        tile_size=16,
        pyramid_levels=0,
    )
    assert [item["name"] for item in name_report["input_file"]["channels"]] == [
        "A",
        "B",
        "C",
    ]
    assert name_report["image"]["channel_names"] == ["Alpha", "B", "Gamma"]
    assert name_report["options"]["rename_channels"] == {"A": "Alpha", "C": "Gamma"}
    assert name_report["options"]["rename_channels_by"] == "name"
    assert [
        item["channel_name"] for item in name_report["dtype_mutation"]["channels"]
    ] == ["A", "B", "C"]
    with OMETiffReader(name_output) as reader:
        assert reader.channel_names == ("Alpha", "B", "Gamma")

    index_report = mutate(
        source,
        index_output,
        input_format="ome_tiff",
        dtype="uint16",
        range_mode="full",
        rename_channels={0: "First", 2: "Third"},
        rename_channels_by="index",
        compression="Uncompressed",
        tile_size=16,
        pyramid_levels=0,
    )
    assert index_report["image"]["channel_names"] == ["First", "B", "Third"]
    # JSON-compatible operation reports serialize rename mapping keys as strings.
    assert index_report["options"]["rename_channels"] == {"0": "First", "2": "Third"}
    assert index_report["options"]["rename_channels_by"] == "index"

    with pytest.raises(ValueError, match="explicitly set"):
        mutate(
            source,
            tmp_path / "missing-mode.ome.tif",
            input_format="ome_tiff",
            dtype="uint16",
            range_mode="full",
            rename_channels={"A": "Alpha"},
            compression="Uncompressed",
            tile_size=16,
            pyramid_levels=0,
        )


def test_mutation_cli_accepts_channel_rename_json_with_interspersed_options(
    tmp_path: Path,
) -> None:
    source = tmp_path / "cli-rename-source.ome.tif"
    output = tmp_path / "cli-rename-output.ome.tif"
    rename_path = tmp_path / "renames.json"
    report_path = tmp_path / "rename-report.json"
    data = np.arange(2 * 16 * 16, dtype=np.float32).reshape(2, 16, 16)
    _write_float_ome(source, data, names=["A", "B"])
    rename_path.write_text(json.dumps({"A": "Alpha"}), encoding="utf-8")

    result = CliRunner().invoke(
        main,
        [
            "mutate",
            "--input-format",
            "ome_tiff",
            "--series",
            "0",
            "--dtype",
            "uint16",
            "--range-mode",
            "full",
            "--rename-channels-by",
            "name",
            "--rename-channels-json",
            str(rename_path),
            str(source),
            "--compression",
            "Uncompressed",
            "--tile-size",
            "16",
            "--pyramid-levels",
            "0",
            "--output-json",
            str(report_path),
            "--verbose",
            "-o",
            str(output),
        ],
    )

    assert result.exit_code == 0, result.output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["image"]["channel_names"] == ["Alpha", "B"]
    assert report["options"]["rename_channels"] == {"A": "Alpha"}
    assert report["options"]["rename_channels_by"] == "name"
    with OMETiffReader(output) as reader:
        assert reader.channel_names == ("Alpha", "B")

    help_result = CliRunner().invoke(main, ["mutate", "--help"])
    assert help_result.exit_code == 0
    assert "--rename-channels-json" in help_result.output
    assert "--rename-channels-by" in help_result.output
    assert "--float32-mantissa-bits" in help_result.output
    assert "--software" not in help_result.output

def test_mutation_cli_trims_float32_mantissa_and_updates_ome_significant_bits(
    tmp_path: Path,
) -> None:
    source = tmp_path / "float32-precision-source.ome.tif"
    output = tmp_path / "float32-precision-output.ome.tif"
    report_path = tmp_path / "float32-precision-report.json"
    data = np.linspace(0.0, 4095.0, 32 * 48, dtype=np.float32).reshape(1, 32, 48)
    data[0, 3::7, 5::11] += np.float32(0.123456)
    _write_float_ome(source, data, names=["DAPI"])

    result = CliRunner().invoke(
        main,
        [
            "mutate",
            str(source),
            "--output",
            str(output),
            "--input-format",
            "ome_tiff",
            "--float32-mantissa-bits",
            "11",
            "--compression",
            "Uncompressed",
            "--tile-size",
            "16",
            "--pyramid-levels",
            "0",
            "--output-json",
            str(report_path),
        ],
    )

    assert result.exit_code == 0, result.output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["operation"] == "float32_precision"
    assert report["output_file"]["dtype"] == "float32"
    assert report["image"]["float32_mantissa_bits"] == 11
    assert report["image"]["float_precision_bits"] == 12
    assert report["image"]["significant_bits"] == 20
    precision = report["float_precision_mutation"]
    assert precision["float32_mantissa_bits"] == 11
    assert precision["float_significand_precision_bits"] == 12
    assert precision["ome_significant_bits"] == 20

    with OMETiffReader(output) as reader:
        assert reader.dtype == np.dtype("float32")
        assert reader.inspect().report["ome"]["images"][0]["significant_bits"] == 20
        np.testing.assert_array_equal(
            reader.asarray(),
            round_float32_mantissa(data, 11)[0],
        )


def test_mutation_cli_requires_exactly_one_pixel_mutation(tmp_path: Path) -> None:
    source = tmp_path / "mutation-choice-source.ome.tif"
    data = np.arange(16 * 16, dtype=np.float32).reshape(1, 16, 16)
    _write_float_ome(source, data, names=["DAPI"])

    missing = CliRunner().invoke(
        main,
        [
            "mutate",
            str(source),
            "--output",
            str(tmp_path / "missing.ome.tif"),
            "--input-format",
            "ome_tiff",
        ],
    )
    assert missing.exit_code == 2
    assert "Choose exactly one mutation" in missing.output

    both = CliRunner().invoke(
        main,
        [
            "mutate",
            str(source),
            "--output",
            str(tmp_path / "both.ome.tif"),
            "--input-format",
            "ome_tiff",
            "--dtype",
            "uint16",
            "--float32-mantissa-bits",
            "11",
        ],
    )
    assert both.exit_code == 2
    assert "Choose exactly one mutation" in both.output


def test_float32_precision_mutation_rejects_full_precision_noop(tmp_path: Path) -> None:
    source = tmp_path / "full-precision-source.ome.tif"
    data = np.arange(16 * 16, dtype=np.float32).reshape(1, 16, 16)
    _write_float_ome(source, data, names=["DAPI"])

    with pytest.raises(ValueError, match="use convert"):
        mutate(
            source,
            tmp_path / "full-precision-output.ome.tif",
            input_format="ome_tiff",
            float32_mantissa_bits=23,
            compression="Uncompressed",
            tile_size=16,
            pyramid_levels=0,
        )
