"""
Smoothing or filling the binary of a vessel channel reads the binary, not the stitched image. Its progress bar read the
shape of the stitched image though, so once that image was deleted (e.g. to free space once binarized), these steps
failed before they started. The shape now comes from SampleManager.stitched_shape, which falls back to the resampled
image.
"""
import functools
from types import SimpleNamespace

import numpy as np

from ClearMap.pipeline_orchestrators.tube_map import BinaryVesselProcessor, BinaryVesselProcessorSteps

CHANNEL = 'vessels'
RESOLUTION = (2, 2, 2)


class FakeBinaryVesselProcessor:
    """What smooth_channel uses of a BinaryVesselProcessor, the smoothing itself recorded"""
    smooth_channel = BinaryVesselProcessor.smooth_channel
    block_re = 'Processing block'

    def __init__(self, sample_manager):
        self.sample_manager = sample_manager
        self.get = functools.partial(sample_manager.get, sample_id=sample_manager.prefix)
        self.channels_to_binarize = (CHANNEL,)
        self.steps = {CHANNEL: SimpleNamespace(steps=list(BinaryVesselProcessorSteps._default_steps))}
        self._BinaryVesselProcessor__get_n_blocks = functools.partial(
            BinaryVesselProcessor._BinaryVesselProcessor__get_n_blocks, self)
        self.smoothed_channels = []
        self.n_blocks = None

    def prepare_watcher_for_substep(self, n_blocks, *args, **kwargs):
        self.n_blocks = n_blocks

    def _smooth(self, channel):
        self.smoothed_channels.append(channel)


def test_a_vessel_channel_whose_stitched_image_was_deleted_is_smoothed(sample_manager, channel_editor):
    channel_editor.add(CHANNEL, 'vessels', with_path=True, resolution=RESOLUTION)
    # The resampled image is an asset of the registration, which adds it at its setup
    sample_manager.workspace.ensure_pipeline('registration', CHANNEL, sample_id=sample_manager.prefix)
    resampled = sample_manager.get('resampled', channel=CHANNEL, sample_id=sample_manager.prefix)
    resampled.write(np.zeros((10, 10, 10), dtype=np.uint16))
    processor = FakeBinaryVesselProcessor(sample_manager)

    processor.smooth_channel(CHANNEL)

    assert processor.smoothed_channels == [CHANNEL]
    assert processor.n_blocks >= 1
