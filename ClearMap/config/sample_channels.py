"""
What the sample config says about its channels: the data type of each, and the pipeline each is of (the pipeline of
its data type, see :data:`~ClearMap.IO.assets_constants.CONTENT_TYPE_TO_PIPELINE`).
"""
from __future__ import annotations

from collections.abc import Mapping

from ClearMap.IO.assets_constants import CONTENT_TYPE_TO_PIPELINE


def data_types_of_the_channels(sample_config: Mapping | None) -> dict[str, str | None]:
    """The data type of each channel of a sample config, 'undefined' for a channel without one"""
    channels = (sample_config or {}).get('channels') or {}
    return {channel: (channel_config or {}).get('data_type', 'undefined')
            for channel, channel_config in channels.items()}


def channels_of_the_pipeline(data_types_by_channel: Mapping[str, str | None], pipeline: str) -> list[str]:
    """
    The channels whose data type is one of the pipeline, in the order of data_types_by_channel (e.g. from
    data_types_of_the_channels)
    """
    return [channel for channel, data_type in data_types_by_channel.items()
            if CONTENT_TYPE_TO_PIPELINE.get(data_type) == pipeline]
