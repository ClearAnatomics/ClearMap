"""
The graph of several vessel channels is built from their combined binary (final, or combined when it was not
post-processed). When the channels were never combined, the skeletonization failed with
``UnboundLocalError: cannot access local variable 'binary'`` (the log of 2026-11-18): the decorator meant to refuse it
only checked that the asset was declared, not that its file existed. The radii had the same lookup.
"""
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from ClearMap.pipeline_orchestrators import tube_map
from ClearMap.pipeline_orchestrators.tube_map import VesselGraphProcessor
from ClearMap.Utils.exceptions import AssetNotFoundError

CHANNELS = ('SM22', 'Podo_CD31')
SAMPLE_DIRECTORY = Path('/data/sample')


class FakeBinary:
    def __init__(self, path, *, present):
        self.path = path
        self._present = present

    def exists(self):
        return self._present


class _GraphProcessor(VesselGraphProcessor, abstract=True):
    """The graph processor of a sample in which the binaries of existing_sub_types exist, without a workspace"""
    # abstract: it belongs to no pipeline, so the orchestrator contract tests do not list it
    compound_channel = None
    config = {'graph_construction': {'skeletonize': True}}
    skel_re = 'Iteration'

    def __init__(self, compound_channel, existing_sub_types=()):  # Not the orchestrator's: it needs a workspace
        self.compound_channel = compound_channel
        self._existing_sub_types = existing_sub_types
        self.prepared_watchers = []

    def get(self, asset_type, channel, asset_sub_type):
        path = SAMPLE_DIRECTORY / f'{"-".join(channel)}_{asset_type}_{asset_sub_type}.npy'
        return FakeBinary(path, present=asset_sub_type in self._existing_sub_types)

    def get_path(self, *args, **kwargs):
        return SAMPLE_DIRECTORY / 'skeleton.npy'

    def prepare_watcher_for_substep(self, *args, **kwargs):
        self.prepared_watchers.append(args)

    def _n_processes(self, step):
        return None


def test_building_the_graph_of_channels_never_combined_names_the_missing_binaries():
    processor = _GraphProcessor(CHANNELS)

    expected = ('neither SM22-Podo_CD31_binary_final.npy nor SM22-Podo_CD31_binary_combined.npy exists: '
                'combine the channels')
    with pytest.raises(AssetNotFoundError, match=re.escape(expected)):
        processor.skeletonize()


def test_no_progress_bar_is_prepared_for_a_skeletonization_which_cannot_start():
    processor = _GraphProcessor(CHANNELS)

    with pytest.raises(AssetNotFoundError):
        processor.skeletonize()

    assert processor.prepared_watchers == []


@pytest.mark.parametrize('existing_sub_types, expected_sub_type', [
    (('final', 'combined'), 'final'),
    (('combined',), 'combined'),
], ids=['final', 'combined only'])
def test_the_graph_is_built_from_the_final_binary_or_else_the_combined_one(monkeypatch, existing_sub_types,
                                                                          expected_sub_type):
    skeletonized = []
    monkeypatch.setattr(tube_map.skeletonization, 'skeletonize',
                        lambda binary, **kwargs: skeletonized.append(binary))

    _GraphProcessor(CHANNELS, existing_sub_types).skeletonize()

    assert skeletonized == [SAMPLE_DIRECTORY / f'SM22-Podo_CD31_binary_{expected_sub_type}.npy']


def test_the_graph_of_one_channel_is_built_from_its_last_binary():
    last_binary = SAMPLE_DIRECTORY / 'arteries_binary_filled.npy'
    binary_processor = SimpleNamespace(steps={'arteries': SimpleNamespace(get_last_output=lambda: last_binary)})

    assert _GraphProcessor(('arteries',))._binary_of_the_graph(binary_processor) == last_binary
