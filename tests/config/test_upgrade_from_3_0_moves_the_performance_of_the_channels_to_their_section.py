"""
3.0 kept the performance of the tract map in each channel (parallel_params) and that of the colocalization in each pair
of channels. 3.1 keeps it once for the section, in performance: the upgrade left it in the channels, and 3.1 ran with
its defaults instead.
"""
import pytest

from ClearMap.config.validators._schema import SectionValidators
from tests.config.experiment_of_3_0 import CELLS_CHANNELS, MYELIN_CHANNELS, SAMPLE_OF_3_0, upgraded_experiment_of_3_0

PAIR_OF_CELLS_CHANNELS = '-'.join(CELLS_CHANNELS)


def tract_map_channel_of_3_0(channel: str, *, n_processes_binarization: int) -> str:
    return f"""
    [[{channel}]]
        [[[binarization]]]
            clip_range = [180, 5000]
            decimation_ratio = 10
            percentage_range = [70, 99.999]
        [[[display]]]
            decimation_ratio = 100
        [[[parallel_params]]]
            max_point_list_size = 20000000
            min_point_list_size = 2000000
            n_processes_binarization = {n_processes_binarization}
            n_processes_label = 4
            n_processes_resampling = 3
            n_processes_transform = 6
            n_processes_where = 5"""


def tract_map_of_3_0(*channels: str) -> str:
    return f"clearmap_version = '3.0.0'\n[channels]{''.join(channels)}\n"


COLOCALIZATION_OF_3_0 = f"""clearmap_version = '3.0.0'
[channels]
    [[{PAIR_OF_CELLS_CHANNELS}]]
        [[[comparison]]]
            particle_diameter = 30
        [[[analysis]]]
            max_particle_distance = 10
            relative_overlap_threshold = 0.5
            voxel_number_overlap_threshold = 0
        [[[voxelization]]]
            radii = [5, 5, 5]
        [[[performance]]]
            n_processes = 6
"""


def upgraded_section(tmp_path, file_name: str, config_of_3_0: str, section: str) -> dict:
    configs_of_3_0 = {'sample_params.cfg': SAMPLE_OF_3_0, file_name: config_of_3_0}
    return upgraded_experiment_of_3_0(tmp_path / 'experiment', configs_of_3_0)[section]


def errors_of_the_schema(section: str, config: dict, schemas_dir) -> list[str]:
    return [error.message for error in SectionValidators(schemas_dir).validator_for(section).iter_errors(config)]


def test_the_parallel_params_of_a_tract_map_channel_of_3_0_are_the_performance_of_the_tract_map(tmp_path,
                                                                                                schemas_dir):
    tract_map_of_3_0_with_one_channel = tract_map_of_3_0(
        tract_map_channel_of_3_0('example', n_processes_binarization=15),  # Of the defaults of 3.0, not of the sample
        tract_map_channel_of_3_0(MYELIN_CHANNELS[0], n_processes_binarization=7))

    tract_map = upgraded_section(tmp_path, 'tract_map_params.cfg', tract_map_of_3_0_with_one_channel, 'tract_map')

    assert tract_map['performance'] == {
        'binarization': {'n_processes': 7},
        'where': {'n_processes': 5},
        'transform': {'block_processing': {'n_processes': 6, 'size_min': 2000000, 'size_max': 20000000,
                                           'overlap': None}},
        'label': {'block_processing': {'n_processes': 4, 'size_min': 2000000, 'size_max': 20000000,
                                       'overlap': None}}}
    assert all('parallel_params' not in channel_config for channel_config in tract_map['channels'].values())
    assert not errors_of_the_schema('tract_map', tract_map, schemas_dir)


def test_tract_map_channels_of_3_0_with_different_parallel_params_keep_those_of_the_first(tmp_path):
    tract_map_of_3_0_with_two_channels = tract_map_of_3_0(
        tract_map_channel_of_3_0(MYELIN_CHANNELS[0], n_processes_binarization=7),
        tract_map_channel_of_3_0(MYELIN_CHANNELS[1], n_processes_binarization=9))

    with pytest.warns(UserWarning, match=f'keeps that of {MYELIN_CHANNELS[0]}, not that of {MYELIN_CHANNELS[1]}'):
        tract_map = upgraded_section(tmp_path, 'tract_map_params.cfg', tract_map_of_3_0_with_two_channels,
                                     'tract_map')

    assert tract_map['performance']['binarization']['n_processes'] == 7


def test_the_performance_of_a_pair_of_channels_of_3_0_is_the_performance_of_the_colocalization(tmp_path,
                                                                                               schemas_dir):
    colocalization = upgraded_section(tmp_path, 'colocalization_params.cfg', COLOCALIZATION_OF_3_0,
                                      'colocalization')

    assert colocalization['performance'] == {'n_processes': 6}
    assert 'performance' not in colocalization['channels'][PAIR_OF_CELLS_CHANNELS]
    assert not errors_of_the_schema('colocalization', colocalization, schemas_dir)
