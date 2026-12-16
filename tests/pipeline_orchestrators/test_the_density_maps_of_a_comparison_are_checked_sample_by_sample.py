"""
Before computing the p values of a comparison, the density maps of its samples are checked: each sample whose map has
another size is named with the size of its map, each sample without its map with the path of the map looked for.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

from ClearMap.Utils.exceptions import GroupStatsError
from ClearMap.pipeline_orchestrators.group_orchestrators import FILE_SIZE_TOLERANCE, DensityGroupAnalysisOrchestrator

CHANNEL = 'CD163'
SUFFIX = 'counts'
MAP_SIZE = 4 * FILE_SIZE_TOLERANCE


class FakeSampleManager:
    """The density map of a sample, at the path of its workspace"""
    def __init__(self, sample_dir):
        self.sample_dir = Path(sample_dir)

    def get(self, asset_type, *, channel, suffix=None, **kwargs):
        return SimpleNamespace(path=self.sample_dir / f'{channel}_{asset_type}_{suffix}.tif')


def density_map_path(sample_dir):
    return FakeSampleManager(sample_dir).get('density', channel=CHANNEL, suffix=SUFFIX).path


def save_density_map(sample_dir, size):
    path = density_map_path(sample_dir)
    path.write_bytes(bytes(size))
    return path


@pytest.fixture()
def sample_dirs(tmp_path):
    """One control and one test sample"""
    dirs = tmp_path / 'ctrl_1', tmp_path / 'test_1'
    for sample_dir in dirs:
        sample_dir.mkdir()
    return dirs


def group_analysis(ctrl_dir, test_dir):
    controller = SimpleNamespace(groups={'CTRL': [str(ctrl_dir)], 'TEST': [str(test_dir)]},
                                 get_sample_manager=FakeSampleManager)
    return DensityGroupAnalysisOrchestrator(group_controller=controller, pipeline='CellMap')


def test_density_maps_of_the_same_size_are_comparable(sample_dirs):
    ctrl_dir, test_dir = sample_dirs
    save_density_map(ctrl_dir, MAP_SIZE)
    save_density_map(test_dir, MAP_SIZE)

    assert group_analysis(ctrl_dir, test_dir).density_files_are_comparable([ctrl_dir], [test_dir], CHANNEL, SUFFIX)


def test_each_sample_whose_density_map_differs_is_named_with_its_size(sample_dirs):
    ctrl_dir, test_dir = sample_dirs
    ctrl_map = save_density_map(ctrl_dir, MAP_SIZE)
    test_map = save_density_map(test_dir, 2 * MAP_SIZE)

    with pytest.raises(GroupStatsError) as error:
        group_analysis(ctrl_dir, test_dir).density_files_are_comparable([ctrl_dir], [test_dir], CHANNEL, SUFFIX)

    assert f'{ctrl_map}: {MAP_SIZE:,}' in str(error.value)
    assert f'{test_map}: {2 * MAP_SIZE:,}' in str(error.value)


def test_each_sample_without_its_density_map_is_named(sample_dirs):
    ctrl_dir, test_dir = sample_dirs
    save_density_map(ctrl_dir, MAP_SIZE)

    with pytest.raises(GroupStatsError) as error:
        group_analysis(ctrl_dir, test_dir).density_files_are_comparable([ctrl_dir], [test_dir], CHANNEL, SUFFIX)

    assert str(density_map_path(test_dir)) in str(error.value)
    assert str(density_map_path(ctrl_dir)) not in str(error.value)
