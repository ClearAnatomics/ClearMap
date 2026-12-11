"""
3.0 kept the binarization of a vasculature channel at binarization.<channel>, keyed by its name once the vasculature
tab had been opened, by its data type before (binarization.vessels, binarization.arteries). 3.1 reads it at
binarization.single_channels.<channel>, and the deep fill block sizes at performance.binarization.single_channels.

The upgrade left the settings where 3.0 kept them and the adjusters of 3.1 filled the channels with the defaults: a
tuned binarization was silently replaced. The data types are never channels of 3.1.
"""
from copy import deepcopy

import pytest

from ClearMap.config.config_adjusters.patch_ops import deep_merge
from ClearMap.config.validators._schema import SectionValidators
from tests.config.experiment_of_3_0 import (ARTERIES_CHANNEL, SAMPLE_OF_3_0, VESSELS_CHANNEL,
                                            binarization_entry_of_3_0, upgraded_experiment_of_3_0, vasculature_of_3_0)
from tests.config.test_config_adjusters import (_FakeSampleManager, _adjust_vasc,  # noqa: F401 (fixture)
                                                _package_defaults_provider)

TUNED_VESSELS = binarization_entry_of_3_0(clip_range=(400, 1200), threshold=None, smooth=False,
                                          deep_fill_size_max=600, deep_fill_overlap=60, resample_factor=1)
TUNED_ARTERIES = binarization_entry_of_3_0(clip_range=(900, 9000), threshold=500, smooth=True,
                                           deep_fill_size_max=1200, deep_fill_overlap=120, resample_factor=3)
TUNED_BINARIZE = {VESSELS_CHANNEL: {'clip_range': [400, 1200], 'threshold': None},
                  ARTERIES_CHANNEL: {'clip_range': [900, 9000], 'threshold': 500}}
TUNED_DEEP_FILL_BLOCKS = {VESSELS_CHANNEL: {'size_max': 600, 'overlap': 60},
                          ARTERIES_CHANNEL: {'size_max': 1200, 'overlap': 120}}

KEYS_OF_3_0 = {
    'by channel name': ({VESSELS_CHANNEL: TUNED_VESSELS, ARTERIES_CHANNEL: TUNED_ARTERIES}, False),
    'by data type, the tab never opened': ({'vessels': TUNED_VESSELS, 'arteries': TUNED_ARTERIES}, True),
    'as the 3.0 tab wrote them': ({'vessels': TUNED_VESSELS, ARTERIES_CHANNEL: TUNED_ARTERIES}, False),
}


@pytest.fixture(params=list(KEYS_OF_3_0))
def upgraded_vasculature(request, tmp_path):
    binarization_entries, is_default = KEYS_OF_3_0[request.param]
    configs_of_3_0 = {'sample_params.cfg': SAMPLE_OF_3_0,
                      'vasculature_params.cfg': vasculature_of_3_0(binarization_entries, is_default=is_default)}
    return upgraded_experiment_of_3_0(tmp_path / 'experiment', configs_of_3_0)['vasculature']


def test_the_binarization_of_3_0_is_the_binarization_of_its_channel(upgraded_vasculature):
    single_channels = upgraded_vasculature['binarization']['single_channels']

    assert set(single_channels) == {VESSELS_CHANNEL, ARTERIES_CHANNEL}
    for channel, binarize in TUNED_BINARIZE.items():
        assert single_channels[channel]['binarize'] | binarize == single_channels[channel]['binarize']
    assert single_channels[VESSELS_CHANNEL]['smooth']['run'] is False
    assert single_channels[ARTERIES_CHANNEL]['deep_fill']['resample_factor'] == 3


def test_the_deep_fill_block_sizes_of_3_0_are_the_performance_of_its_channel(upgraded_vasculature):
    performance = upgraded_vasculature['performance']['binarization']['single_channels']

    assert set(performance) == {VESSELS_CHANNEL, ARTERIES_CHANNEL}
    for channel, block_sizes in TUNED_DEEP_FILL_BLOCKS.items():
        block_processing = performance[channel]['deep_fill']['block_processing']
        assert block_processing | block_sizes == block_processing
    for channel in (VESSELS_CHANNEL, ARTERIES_CHANNEL):
        assert set(upgraded_vasculature['binarization']['single_channels'][channel]['deep_fill']) == {
            'run', 'save', 'resample_factor'}


def test_nothing_is_left_where_3_0_kept_it(upgraded_vasculature):
    assert set(upgraded_vasculature['binarization']) == {'templates', 'single_channels', 'combined'}
    assert set(upgraded_vasculature['performance']['binarization']) == {'templates', 'single_channels', 'combine'}


def test_the_upgraded_vasculature_config_passes_the_schema(upgraded_vasculature, schemas_dir):
    vasculature_validator = SectionValidators(schemas_dir).validator_for('vasculature')

    errors = [error.message for error in vasculature_validator.iter_errors(upgraded_vasculature)]

    assert not errors, errors


def test_the_adjusters_of_3_1_keep_the_binarization_of_3_0(upgraded_vasculature):
    sample_manager = _FakeSampleManager([VESSELS_CHANNEL, ARTERIES_CHANNEL],
                                        types={VESSELS_CHANNEL: 'vessels', ARTERIES_CHANNEL: 'arteries'})
    view = {'vasculature': deepcopy(upgraded_vasculature)}

    adjusted = deep_merge(deepcopy(view), _adjust_vasc(view, sample_manager))['vasculature']

    assert adjusted['binarization']['single_channels'] == upgraded_vasculature['binarization']['single_channels']
    assert (adjusted['performance']['binarization']['single_channels']
            == upgraded_vasculature['performance']['binarization']['single_channels'])
