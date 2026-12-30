"""
The default blocks of the cell detection overlap enough to keep the size of the cells at their borders, and can split a
sample of any number of planes.
"""
from pathlib import Path

import pytest
import yaml

from ClearMap.ParallelProcessing.BlockProcessing import block_sizes

DEFAULTS = Path(__file__).parents[2] / 'ClearMap' / 'config' / 'defaults' / 'v3.1' / 'cell_map.yml'


@pytest.fixture
def blocks():
    defaults = yaml.safe_load(DEFAULTS.read_text())
    return defaults['performance']['templates']['channel']['detection']['block_processing']


def test_the_default_blocks_overlap_by_12_planes(blocks):
    # With 5, on a real image, 1 cell in 25 was wrongly in or out of the size filter
    assert blocks['overlap'] == 12
    assert blocks['overlap'] < blocks['size_min'] <= blocks['size_max']


@pytest.mark.parametrize('n_processes', [1, 4, 10])
def test_the_default_blocks_split_any_number_of_planes(blocks, n_processes):
    for n_planes in range(1, 300):
        _, _, valid = block_sizes(n_planes, processes=n_processes, size_min=blocks['size_min'],
                                  size_max=blocks['size_max'], overlap=blocks['overlap'])

        assert valid[0][0] == 0 and valid[-1][1] == n_planes
        assert all(previous[1] == following[0] for previous, following in zip(valid, valid[1:]))
        assert all(lower < upper for lower, upper in valid)
