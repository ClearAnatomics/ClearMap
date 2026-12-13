"""
The steps which read the stitched image of a channel check it before they start (see requires_assets): without it
(never stitched or imported, or deleted once the results were computed), they stop with an error naming the channel and
what makes the image, instead of failing in the middle with an error of the file system or of the plot.

The orchestrators are stand-ins with a real workspace and nothing else: a step which did not check first would fail on
something else of its stand-in.
"""
import functools
from types import SimpleNamespace

import numpy as np
import pytest

from ClearMap.Utils.exceptions import AssetNotFoundError
from ClearMap.pipeline_orchestrators.cell_map import CellDetector
from ClearMap.pipeline_orchestrators.tract_map import TractMapProcessor
from ClearMap.pipeline_orchestrators.tube_map import BinaryVesselProcessor, VesselGraphProcessor

STITCHED_CHANNEL = 'vessels'
NOT_STITCHED_CHANNEL = 'arteries'
MISSING_STITCHED_IMAGE = f'needs the stitched asset of channel "{NOT_STITCHED_CHANNEL}"'


@pytest.fixture()
def workspace(sample_manager, channel_editor):
    """The vessels are stitched, not the arteries"""
    channel_editor.add(STITCHED_CHANNEL, 'vessels', with_path=True)
    channel_editor.add(NOT_STITCHED_CHANNEL, 'arteries', with_path=True)
    stitched = sample_manager.get('stitched', channel=STITCHED_CHANNEL, sample_id=sample_manager.prefix)
    np.save(stitched.path, np.zeros((4, 5, 6), dtype=np.uint16))
    return sample_manager.workspace


def orchestrator_of(workspace, channel=NOT_STITCHED_CHANNEL, **attributes):
    return SimpleNamespace(workspace=workspace, channel=channel, **attributes)


def with_its_private_step(orchestrator, cls, private_step_name):
    """The public step calls this private one, which checks"""
    setattr(orchestrator, private_step_name, functools.partial(getattr(cls, private_step_name), orchestrator))
    return orchestrator


@pytest.mark.parametrize('step, kwargs', [
    (CellDetector.create_test_dataset, {'slicing': (slice(0, 2),) * 3}),
    (TractMapProcessor.create_test_dataset, {'slicing': (slice(0, 2),) * 3}),
    (TractMapProcessor.binarize, {'clip_low': 100, 'clip_high': 1000}),
    (TractMapProcessor.plot_binarization_levels, {'low_spin_box': None, 'high_spin_box': None}),
], ids=['cell map tuning subset', 'tract map tuning subset', 'tract map binarization', 'tract map levels plot'])
def test_a_step_of_the_channel_of_the_orchestrator(workspace, step, kwargs):
    with pytest.raises(AssetNotFoundError, match=MISSING_STITCHED_IMAGE):
        step(orchestrator_of(workspace), **kwargs)


def test_the_cell_detection(workspace):
    detector = with_its_private_step(orchestrator_of(workspace), CellDetector, '_detect_cells')

    with pytest.raises(AssetNotFoundError, match=MISSING_STITCHED_IMAGE):
        CellDetector.run_cell_detection(detector)


def test_the_tuning_cell_detection_checks_the_tuning_subset(workspace):
    detector = with_its_private_step(orchestrator_of(workspace, channel=STITCHED_CHANNEL), CellDetector,
                                     '_detect_cells')

    with pytest.raises(AssetNotFoundError, match=f'stitched asset of channel "{STITCHED_CHANNEL}".* tuning subset'):
        CellDetector.run_cell_detection(detector, tuning=True)


def test_the_clipping_range_of_the_tract_map(workspace):
    processor = with_its_private_step(orchestrator_of(workspace), TractMapProcessor, '_compute_uniques')

    with pytest.raises(AssetNotFoundError, match=MISSING_STITCHED_IMAGE):
        TractMapProcessor.compute_clip_range(processor)


def test_the_binarization_of_a_vessel_channel_given_by_position(workspace):
    processor = orchestrator_of(workspace, channel=STITCHED_CHANNEL)

    with pytest.raises(AssetNotFoundError, match=MISSING_STITCHED_IMAGE):
        BinaryVesselProcessor.binarize_channel(processor, NOT_STITCHED_CHANNEL)


def test_the_graph_with_arteries_checks_their_image_before_the_skeletonization(workspace):
    processor = orchestrator_of(workspace, arteries_channel=NOT_STITCHED_CHANNEL, veins_channel='')

    with pytest.raises(AssetNotFoundError, match=MISSING_STITCHED_IMAGE):
        VesselGraphProcessor.skeletonize_and_build_graph(processor)


def test_the_nearest_neighbours_plot_of_a_colocalization(workspace):
    colocalization = pytest.importorskip('ClearMap.pipeline_orchestrators.colocalization')
    processor = orchestrator_of(workspace)

    with pytest.raises(AssetNotFoundError, match=MISSING_STITCHED_IMAGE):
        colocalization.ColocalizationProcessor.plot_nearest_neighbors(processor, STITCHED_CHANNEL,
                                                                      NOT_STITCHED_CHANNEL)
