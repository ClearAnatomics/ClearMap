"""
"View atlas" on a channel page showed nothing until the registration ran (#P0024): the atlas of a channel is set up
with the registration processor, which was set up only by the registration tab or a registration. Showing the atlas
needs the channels of the sample and the orientation of the channel only: the processor is now set up when the atlas
is shown, and says what is missing otherwise.
"""
import sys
from types import ModuleType

import pytest

import ClearMap.Visualization
from ClearMap.Utils.exceptions import MissingRequirementException


@pytest.fixture
def plotted_paths(monkeypatch):
    """The paths given to Plot3d.plot (no viewer in the tests)"""
    paths = []
    fake_plot_3d = ModuleType('ClearMap.Visualization.Plot3d')
    fake_plot_3d.plot = lambda path, **kwargs: paths.append(path)
    monkeypatch.setitem(sys.modules, 'ClearMap.Visualization.Plot3d', fake_plot_3d)
    monkeypatch.setattr(ClearMap.Visualization, 'Plot3d', fake_plot_3d, raising=False)
    return paths


def test_the_atlas_of_a_channel_is_shown_before_any_registration(experiment, channel_editor, plotted_paths):
    channel_editor.add('auto', 'autofluorescence', with_path=True)
    aligner = experiment.get_worker('registration')

    aligner.plot_atlas('auto')

    assert [path.name for path in plotted_paths] == ['ABA_25um_2017_reference_1_2_3_None.tif']


def test_an_incomplete_channel_does_not_stop_the_atlas_of_another(experiment, channel_editor, plotted_paths):
    channel_editor.add('auto', 'autofluorescence', with_path=True)
    channel_editor.add('fos', 'nuclei')  # No path yet
    aligner = experiment.get_worker('registration')

    aligner.plot_atlas('auto')

    assert len(plotted_paths) == 1


def test_the_atlas_of_an_incomplete_channel_is_not_shown_and_the_message_says_what_to_set(experiment, channel_editor,
                                                                                         plotted_paths):
    channel_editor.add('auto', 'autofluorescence')  # No path yet
    aligner = experiment.get_worker('registration')

    with pytest.raises(MissingRequirementException, match='channel auto before the channel is complete: set its path'):
        aligner.plot_atlas('auto')
    assert plotted_paths == []


def test_the_atlas_of_a_channel_without_orientation_is_not_shown_and_the_message_says_so(experiment, channel_editor,
                                                                                        plotted_paths):
    channel_editor.add('auto', 'autofluorescence', with_path=True)
    experiment.apply_ui_patch({'sample': {'channels': {'auto': {'orientation': [0, 0, 0]}}}})
    aligner = experiment.get_worker('registration')

    with pytest.raises(MissingRequirementException, match='channel auto before its orientation is set'):
        aligner.plot_atlas('auto')
    assert plotted_paths == []
