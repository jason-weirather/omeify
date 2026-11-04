"""Logical-channel selection shared by crop, convert and mutate.

Selectors refer to original source channels. This module does not read pixels.
"""
from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import Any

from .io.image_metadata import integer
from .workflow import (
    ChannelRenameMapping,
    RenameChannelsBy,
    apply_channel_renames,
)


# A plain selector retains its source name; (selector, new_name) renames just
# that occurrence. Python strings are always exact names; CLI parses numeric indices.
CropChannel = int | str | tuple[int | str, str]


def _channel_requests(
    channels: Sequence[CropChannel] | None,
) -> tuple[tuple[int | str, str | None], ...] | None:
    if channels is None:
        return None
    if isinstance(channels, (str, bytes)) or not isinstance(channels, Sequence):
        raise TypeError("channels must be a sequence of names, indices or (selector, name) pairs")
    if not channels:
        raise ValueError("channels must not be empty; omit channels to keep all source channels")
    result = []
    for item in channels:
        selector, name = item if isinstance(item, tuple) and len(item) == 2 else (item, None)
        if isinstance(selector, bool) or not isinstance(selector, (Integral, str)):
            raise TypeError("Channel selectors must be integer indices or exact source names")
        if isinstance(selector, Integral):
            selector = integer(selector, "channel index")
        elif not selector:
            raise ValueError("Channel names must not be empty")
        if name is not None:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Selected output channel names must be non-empty strings")
            name = name.strip()
        result.append((selector, name))
    return tuple(result)


def _resolved_channels(
    source_names: Sequence[str], requests: tuple[tuple[int | str, str | None], ...] | None,
    renames: ChannelRenameMapping, rename_by: RenameChannelsBy | None,
) -> tuple[tuple[int, ...], tuple[str, ...], list[dict[str, Any]]]:
    source_names = tuple(source_names)
    renamed_names = apply_channel_renames(source_names, renames, rename_by)
    if requests is None:
        requests = tuple((index, None) for index in range(len(source_names)))
    resolved = []
    for selector, new_name in requests:
        if isinstance(selector, str):
            matches = [i for i, name in enumerate(source_names) if name == selector]
            if not matches:
                raise ValueError(f"Unknown channel name {selector!r}")
            if len(matches) != 1:
                raise ValueError(
                    f"Channel name {selector!r} is ambiguous; select its zero-based index"
                )
            index = matches[0]
        else:
            index = selector
            if index >= len(source_names):
                raise IndexError(
                    f"Channel index {index} is outside 0..{len(source_names) - 1}"
                )
        resolved.append((index, renamed_names[index] if new_name is None else new_name))
    mapping = [
        {"source_index": index, "source_name": source_names[index],
         "output_index": output_index, "output_name": name}
        for output_index, (index, name) in enumerate(resolved)
    ]
    return (tuple(index for index, _ in resolved),
            tuple(name for _, name in resolved), mapping)


def resolve_channel_selection(
    source_names: Sequence[str], image_type: str,
    channels: Sequence[CropChannel] | None,
    renames: ChannelRenameMapping, rename_by: RenameChannelsBy | None,
) -> tuple[tuple[int, ...], tuple[str, ...], list[dict[str, Any]]]:
    """Resolve original source IDs into ordered output channels without reading pixels.

    As in crop, a named occurrence and a JSON rename mapping are alternative
    naming policies; no implicit precedence is permitted. RGB/labels have just
    one indivisible logical channel.
    """
    requests = _channel_requests(channels)
    if renames and requests is not None and any(name is not None for _, name in requests):
        raise ValueError("Choose either named channel selections or a rename mapping, not both")
    indices, names, mapping = _resolved_channels(source_names, requests, renames, rename_by)
    if image_type != "multichannel" and (len(indices) != 1 or indices[0] != 0):
        raise ValueError("RGB and label images have one indivisible logical channel (index 0)")
    return indices, names, mapping


def require_roi_channel_identity(indices: Sequence[int], source_count: int, *, preserve_rois: bool):
    """ROI TheC indices cannot follow a channel reorder without remapping."""
    if preserve_rois and tuple(indices) != tuple(range(source_count)):
        raise ValueError(
            "--preserve-rois requires original channel count and order; "
            "channel filtering, repetition and reordering would change ROI TheC assignments. "
            "Omit --preserve-rois or keep all channels in their original order."
        )
