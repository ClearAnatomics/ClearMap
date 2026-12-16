"""
A tile pattern found by the wizard becomes the path of its channel in the sample config: relative to the sample folder
when the tiles are in it, so that the sample folder can be moved, absolute otherwise (e.g. a read-only disk of raw data).
"""
from pathlib import Path

import pytest

from ClearMap.IO.tile_patterns import Pattern, sample_config_path

TILE_PATTERN = 'Tile_[?? x ??]_C00.ome.tif'


def test_tiles_in_the_sample_folder_have_a_relative_path(tmp_path):
    pattern = Pattern(str(tmp_path / 'raw' / 'cfos' / TILE_PATTERN))

    path = pattern.channel_path_string(sample_folder=tmp_path)

    assert not Path(path).is_absolute()
    assert path.startswith('raw/cfos/Tile_')


def test_tiles_outside_the_sample_folder_have_an_absolute_path(tmp_path):
    sample_folder = tmp_path / 'sample'
    pattern = Pattern(str(tmp_path / 'read_only_disk' / 'cfos' / TILE_PATTERN))

    path = pattern.channel_path_string(sample_folder=sample_folder)

    assert path.startswith(str(tmp_path / 'read_only_disk' / 'cfos' / 'Tile_'))


@pytest.mark.parametrize('folder, expected', [('', ''), ('raw', 'raw'), ('raw/stack_1', 'raw/stack_1')])
def test_a_folder_in_the_sample_folder_is_written_relative_to_it(tmp_path, folder, expected):
    assert sample_config_path(tmp_path / folder, sample_folder=tmp_path) == expected


def test_a_folder_outside_the_sample_folder_is_written_absolute(tmp_path):
    other_disk = tmp_path / 'read_only_disk'

    assert sample_config_path(other_disk, sample_folder=tmp_path / 'sample') == str(other_disk)
