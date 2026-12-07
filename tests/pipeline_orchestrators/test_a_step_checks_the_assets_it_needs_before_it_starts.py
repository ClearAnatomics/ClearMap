"""
A step decorated with ``requires_assets`` checks, before it starts, that the assets it reads exist (all the files of a
tiled asset), for the channel each required asset names explicitly: an argument of the step, positional or keyword, an
attribute of the orchestrator, or none (a global asset, e.g. the log). A missing asset stops it with an error naming the
asset, the channel, the step and what makes the asset.
"""
import numpy as np
import pytest
import tifffile

from ClearMap.IO.asset_requirements import RequiredAsset, requires_assets
from ClearMap.Utils.exceptions import AssetNotFoundError, ClearMapValueError

from .conftest import RAW_FOLDER_NAME

SHAPE = (4, 5, 6)
STEP_RAN = 'step ran'
TILES_EXPRESSION = 'tile[<Y,2> x <X,2>].ome.tif'
N_TILES_Y, N_TILES_X = 2, 2


class Orchestrator:
    """What requires_assets uses of an orchestrator: its workspace, and its channel attributes"""

    def __init__(self, sample_manager, channel='vessels', arteries_channel=''):
        self.workspace = sample_manager.workspace
        self.channel = channel
        self.arteries_channel = arteries_channel

    @requires_assets([RequiredAsset('stitched', channel_argument='channel')])
    def step_of_a_channel(self, channel, parent=None):
        return STEP_RAN

    @requires_assets([RequiredAsset('stitched', channel_attribute='channel')])
    def step_of_its_channel(self):
        return STEP_RAN

    @requires_assets([RequiredAsset('stitched', channel_attribute='arteries_channel', skip_without_channel=True)])
    def step_using_the_arteries_if_any(self):
        return STEP_RAN

    @requires_assets([RequiredAsset('raw', channel_attribute='channel')])
    def step_of_the_tiles(self):
        return STEP_RAN

    @requires_assets([RequiredAsset('info', global_asset=True)])
    def step_reading_the_log(self):
        return STEP_RAN


def _write_stitched(sample_manager, channel):
    np.save(sample_manager.get('stitched', channel=channel, sample_id=sample_manager.prefix).path,
            np.zeros(SHAPE, dtype=np.uint16))


@pytest.fixture()
def orchestrator(sample_manager, channel_editor):
    """The vessels are stitched, not the arteries"""
    channel_editor.add('vessels', 'vessels', with_path=True)
    channel_editor.add('arteries', 'arteries', with_path=True)
    _write_stitched(sample_manager, 'vessels')
    return Orchestrator(sample_manager)


def test_a_step_whose_assets_exist_runs(orchestrator):
    assert orchestrator.step_of_a_channel('vessels') == STEP_RAN
    assert orchestrator.step_of_its_channel() == STEP_RAN


@pytest.mark.parametrize('args, kwargs', [(('arteries',), {}), ((), {'channel': 'arteries'})],
                         ids=['positional', 'keyword'])
def test_the_channel_of_the_call_is_checked_not_the_one_of_the_orchestrator(orchestrator, args, kwargs):
    with pytest.raises(AssetNotFoundError, match='Orchestrator.step_of_a_channel needs the stitched asset of '
                                                 'channel "arteries"'):
        orchestrator.step_of_a_channel(*args, **kwargs)


def test_the_channel_of_the_orchestrator_is_checked(sample_manager, orchestrator):
    orchestrator.channel = 'arteries'

    with pytest.raises(AssetNotFoundError, match='channel "arteries"'):
        orchestrator.step_of_its_channel()


def test_the_error_says_what_makes_the_missing_asset_and_where_it_is_expected(sample_manager, orchestrator):
    with pytest.raises(AssetNotFoundError) as error:
        orchestrator.step_of_a_channel('arteries')

    assert 'Run the stitching, or "Convert to ClearMap format"' in str(error.value)
    expected_path = sample_manager.get('stitched', channel='arteries', sample_id=sample_manager.prefix).path
    assert error.value.asset_path == str(expected_path)


def test_in_debug_the_tuning_subset_is_checked(sample_manager, orchestrator):
    sample_manager.workspace.debug = True

    with pytest.raises(AssetNotFoundError, match='A tuning run needs the tuning subset'):
        orchestrator.step_of_a_channel('vessels')


@pytest.mark.parametrize('use_id_as_prefix', [True, False], ids=['id as prefix', 'id not as prefix'])
def test_the_file_checked_is_the_one_of_the_sample_manager(experiment, sample_manager, orchestrator, use_id_as_prefix):
    """With the sample id as the prefix of the files only if use_id_as_prefix (SampleManager.prefix)"""
    experiment.apply_ui_patch({'sample': {'sample_id': 'mouse_1', 'use_id_as_prefix': use_id_as_prefix}})
    sample_managers_file = sample_manager.get('stitched', channel='arteries', sample_id=sample_manager.prefix).path
    assert sample_managers_file.name.startswith('mouse_1') == use_id_as_prefix

    with pytest.raises(AssetNotFoundError) as error:
        orchestrator.step_of_a_channel('arteries')
    assert error.value.asset_path == str(sample_managers_file)

    _write_stitched(sample_manager, 'arteries')
    assert orchestrator.step_of_a_channel('arteries') == STEP_RAN


def test_a_channel_named_by_an_attribute_is_checked(orchestrator):
    orchestrator.arteries_channel = 'arteries'

    with pytest.raises(AssetNotFoundError, match='channel "arteries"'):
        orchestrator.step_using_the_arteries_if_any()


def test_an_asset_of_a_channel_which_is_not_set_may_be_skipped(orchestrator):
    assert orchestrator.step_using_the_arteries_if_any() == STEP_RAN


def test_all_the_tiles_are_checked(experiment, channel_editor, sample_manager, tmp_path):
    folder = tmp_path / RAW_FOLDER_NAME / 'tiles'
    folder.mkdir(parents=True)
    for y in range(N_TILES_Y):
        for x in range(N_TILES_X):
            if (y, x) != (1, 0):  # A tile missing inside the grid
                tifffile.imwrite(folder / f'tile[{y:02d} x {x:02d}].ome.tif', np.zeros((3, 4, 5), dtype=np.uint16))
    channel_editor.add('tiled', 'nuclei')
    experiment.apply_ui_patch({'sample': {'channels': {'tiled': {'path': str(folder / TILES_EXPRESSION)}}}})
    orchestrator = Orchestrator(sample_manager, channel='tiled')

    with pytest.raises(AssetNotFoundError, match='of which only 3 of 4 files exist'):
        orchestrator.step_of_the_tiles()


def test_a_global_asset_is_checked_without_a_channel(sample_manager, orchestrator):
    with pytest.raises(AssetNotFoundError, match='Orchestrator.step_reading_the_log needs the info asset: info.log, '
                                                 'which does not exist'):
        orchestrator.step_reading_the_log()

    sample_manager.workspace.get('info', channel=None).path.write_text('a log line')

    assert orchestrator.step_reading_the_log() == STEP_RAN


@pytest.mark.parametrize('channel_sources', [{}, {'channel_argument': 'channel', 'channel_attribute': 'channel'},
                                             {'channel_attribute': 'channel', 'global_asset': True}],
                         ids=['none', 'argument and attribute', 'attribute and global'])
def test_a_required_asset_names_exactly_one_source_of_its_channel(channel_sources):
    with pytest.raises(ClearMapValueError, match='exactly one of channel_argument, channel_attribute or global_asset'):
        RequiredAsset('stitched', **channel_sources)


def test_a_channel_argument_the_step_does_not_have_is_refused_when_decorating():
    with pytest.raises(ClearMapValueError, match='argument "channel", which it does not have'):
        @requires_assets([RequiredAsset('stitched', channel_argument='channel')])
        def step_without_a_channel(self):
            return STEP_RAN
