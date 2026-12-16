"""The group analysis tab computes the p values of the channel picked in the tab, as its other actions do, not of every
channel which has a density map"""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from ClearMap.Utils.exceptions import MissingRequirementException
from ClearMap.gui.tabs import GroupAnalysisTab

PICKED_CHANNEL = 'CD163'
OTHER_CHANNEL = 'Yoyo'


class FakeGroupAnalysis:
    def __init__(self):
        self.channels_computed = []

    def find_analysable_channels(self, *, density_suffix, groups=None):
        return [PICKED_CHANNEL, OTHER_CHANNEL]

    def compute_p_values(self, comparisons, *, channels, advanced, density_files_suffix):
        self.channels_computed.append(list(channels))


class FakeMainWindow:
    def print_status_msg(self, msg):
        pass

    def popup(self, msg, base_msg=''):
        raise AssertionError(f'unexpected popup: {msg}')

    def signal_process_finished(self):
        pass


class FakeGroupAnalysisTab:
    run_p_vals = GroupAnalysisTab.run_p_vals
    channel = GroupAnalysisTab.channel
    get_analysable_channels = GroupAnalysisTab.get_analysable_channels

    def __init__(self, picked_channel):
        self.params = SimpleNamespace(selected_comparisons=[('CTRL', 'TEST')], channel=picked_channel,
                                      compute_sd_and_effect_size=False, density_suffix='counts')
        self.processor = FakeGroupAnalysis()
        self.main_window = FakeMainWindow()

    def busy_dialog(self, title, message):
        return nullcontext()


def test_the_p_values_are_computed_for_the_channel_picked_only():
    tab = FakeGroupAnalysisTab(picked_channel=PICKED_CHANNEL)

    tab.run_p_vals()

    assert tab.processor.channels_computed == [[PICKED_CHANNEL]]


def test_without_a_channel_to_pick_no_p_value_is_computed():
    tab = FakeGroupAnalysisTab(picked_channel=None)

    with pytest.raises(MissingRequirementException):
        tab.run_p_vals()

    assert tab.processor.channels_computed == []
