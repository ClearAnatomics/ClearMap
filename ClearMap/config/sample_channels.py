"""
What the sample config says about its channels: the data type of each, the pipeline each is of (the pipeline of its
data type, see :data:`~ClearMap.IO.assets_constants.CONTENT_TYPE_TO_PIPELINE`), and whether each can join the
workspace.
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


def can_join_workspace(path: str | None, data_type: str | None) -> bool:
    # 'undefined' differs from None semantically (intention) but neither can join yet
    return bool(path) and bool(data_type) and data_type != 'undefined'


def channel_can_join_workspace(channel_cfg) -> bool:
    """
    Whether a sample channel config is complete enough for the channel to be added to the workspace.

    .. note::
        Single source of truth for this rule: used by
        :meth:`~ClearMap.pipeline_orchestrators.sample_info_management.SampleManager.update_workspace` and by
        the config-derived facts that must agree with the workspace (e.g. stitchable channels).
    """
    if not isinstance(channel_cfg, dict):
        return False
    return can_join_workspace(channel_cfg.get('path'), channel_cfg.get('data_type'))
