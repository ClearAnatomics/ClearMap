"""
3.0 kept the processes and block sizes of several steps in the machine config. 3.1 keeps them in the experiment
configs, and does not carry the machine config of 3.0 over to its own: the upgrade of an experiment did not carry
them either, and 3.1 ran with its defaults (e.g. all the cores but one instead of the 10 processes set in 3.0).
"""
from copy import deepcopy

from ClearMap.config.config_adjusters.patch_ops import deep_merge
from tests.config.experiment_of_3_0 import (ARTERIES_CHANNEL, CELLS_CHANNELS, SAMPLE_OF_3_0, VESSELS_CHANNEL,
                                            upgraded_experiment_of_3_0, vasculature_of_3_0)
from tests.config.test_config_adjusters import (_FakeSampleManager, _adjust_cell_map,  # noqa: F401 (fixture)
                                                _package_defaults_provider)

MACHINE_CONFIG_OF_3_0 = """clearmap_version = '3.0.0'
verbosity = 'info'
n_processes_file_conv = 3
n_processes_stitching = 4
n_processes_resampling = 5
n_processes_cell_detection = 6
n_processes_binarization = 7
detection_chunk_size_min = 11
detection_chunk_size_max = 22
detection_chunk_overlap = 3
start_folder = '~/'
temp_folder = None
start_full_screen = False
default_lut = 'white'
three_d_plot_bg = 'grey'
font_size = 8
pattern_finder_min_n_files = 10
elastix_path = None
"""
CELL_DETECTION_BLOCKS_OF_3_0 = {'n_processes': 6, 'size_min': 11, 'size_max': 22, 'overlap': 3}
BINARIZE_BLOCKS_OF_3_0 = {'n_processes': 7, 'size_min': 11, 'size_max': 22, 'overlap': 3}
CONFIGS_OF_3_0 = {
    'sample_params.cfg': SAMPLE_OF_3_0,
    'stitching_params.cfg': "clearmap_version = '3.0.0'\n",
    'registration_params.cfg': "clearmap_version = '3.0.0'\n",
    'cell_map_params.cfg': "clearmap_version = '3.0.0'\n",
    'vasculature_params.cfg': vasculature_of_3_0({}, is_default=True),
}


def test_the_processes_of_the_stitching_and_of_the_resampling_of_3_0_are_carried(tmp_path):
    upgraded = upgraded_experiment_of_3_0(tmp_path / 'experiment', CONFIGS_OF_3_0,
                                          machine_config_of_3_0=MACHINE_CONFIG_OF_3_0)

    assert upgraded['stitching']['performance'] == {'file_conversion': {'n_processes': 3},
                                                    'stitching': {'n_processes': 4}}
    assert upgraded['registration']['performance'] == {'resampling': {'n_processes': 5}}


def test_the_cell_detection_blocks_of_3_0_are_the_performance_of_each_cell_channel(tmp_path):
    upgraded = upgraded_experiment_of_3_0(tmp_path / 'experiment', CONFIGS_OF_3_0,
                                          machine_config_of_3_0=MACHINE_CONFIG_OF_3_0)

    performance_of_the_channels = upgraded['cell_map']['performance']['channels']
    assert set(performance_of_the_channels) == set(CELLS_CHANNELS)
    for channel in CELLS_CHANNELS:
        assert performance_of_the_channels[channel]['detection']['block_processing'] == CELL_DETECTION_BLOCKS_OF_3_0


def test_the_adjusters_of_3_1_keep_the_cell_detection_blocks_of_3_0(tmp_path):
    upgraded = upgraded_experiment_of_3_0(tmp_path / 'experiment', CONFIGS_OF_3_0,
                                          machine_config_of_3_0=MACHINE_CONFIG_OF_3_0)
    sample_manager = _FakeSampleManager(list(CELLS_CHANNELS), types=dict.fromkeys(CELLS_CHANNELS, 'nuclei'))
    view = {'cell_map': deepcopy(upgraded['cell_map'])}

    adjusted = deep_merge(deepcopy(view), _adjust_cell_map(view, sample_manager))['cell_map']

    assert adjusted['performance']['channels'] == upgraded['cell_map']['performance']['channels']


def test_the_binarize_blocks_of_3_0_are_the_performance_of_each_vasculature_channel(tmp_path):
    upgraded = upgraded_experiment_of_3_0(tmp_path / 'experiment', CONFIGS_OF_3_0,
                                          machine_config_of_3_0=MACHINE_CONFIG_OF_3_0)

    performance_of_the_channels = upgraded['vasculature']['performance']['binarization']['single_channels']
    for channel in (VESSELS_CHANNEL, ARTERIES_CHANNEL):
        assert performance_of_the_channels[channel]['binarize']['block_processing'] == BINARIZE_BLOCKS_OF_3_0


def test_without_a_machine_config_of_3_0_the_defaults_of_3_1_are_kept(tmp_path):
    upgraded = upgraded_experiment_of_3_0(tmp_path / 'experiment', CONFIGS_OF_3_0)

    assert upgraded['stitching']['performance'] == {'file_conversion': {'n_processes': -1},
                                                    'stitching': {'n_processes': -1}}
    assert 'channels' not in upgraded['cell_map']['performance']
