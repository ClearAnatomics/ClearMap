"""
The wizard of the file paths finds the folders of tiles below the folder it scans, e.g. raw/<channel>/ in the sample
folder, not only its direct sub-folders. It skips the folders it is told to (those the workspace writes) and the
hidden ones, and looks a few levels deep at most.
"""
from pathlib import Path

import pytest

from ClearMap.IO.tile_patterns import MAX_TILE_FOLDER_DEPTH, pattern_finders_from_base_dir

MIN_FILE_NUMBER = 10
TILE_NAME = 'Tile_[{y:02d} x {x:02d}]_C00.ome.tif'


def write_tiles(folder: Path) -> Path:
    """More tiles than MIN_FILE_NUMBER: a grid of 3 x 4"""
    folder.mkdir(parents=True)
    for y in range(3):
        for x in range(4):
            (folder / TILE_NAME.format(y=y, x=x)).write_bytes(b'')
    return folder


def tile_folders_found(scanned_folder: Path, min_file_number=MIN_FILE_NUMBER, **kwargs) -> list[str]:
    finders = pattern_finders_from_base_dir(scanned_folder, min_file_number=min_file_number, **kwargs)
    return sorted(str(Path(finder.pattern.relative_string(scanned_folder)).parent) for finder in finders)


def test_the_tiles_in_a_folder_of_the_raw_folder_are_found(tmp_path):
    write_tiles(tmp_path / 'raw' / 'autofluo')
    write_tiles(tmp_path / 'raw' / 'cfos')

    assert tile_folders_found(tmp_path) == ['raw/autofluo', 'raw/cfos']


def test_the_tiles_in_the_folder_scanned_are_found(tmp_path):
    write_tiles(tmp_path / 'raw')

    assert tile_folders_found(tmp_path / 'raw') == ['.']


def test_the_folders_excluded_and_the_hidden_ones_are_skipped(tmp_path):
    write_tiles(tmp_path / 'raw' / 'cfos')
    snapshots = write_tiles(tmp_path / 'config_snapshots' / 'cfos')
    write_tiles(tmp_path / '.cache' / 'cfos')

    assert tile_folders_found(tmp_path, excluded_folders=[snapshots.parent]) == ['raw/cfos']


def test_the_tiles_deeper_than_the_depth_limit_are_not_found(tmp_path):
    too_deep = tmp_path.joinpath(*(f'level_{i}' for i in range(MAX_TILE_FOLDER_DEPTH + 1)))
    write_tiles(too_deep)
    deepest_found = tmp_path.joinpath(*(f'level_{i}' for i in range(MAX_TILE_FOLDER_DEPTH - 1)), 'cfos')
    write_tiles(deepest_found)

    assert tile_folders_found(tmp_path) == [str(deepest_found.relative_to(tmp_path))]


def test_a_folder_with_exactly_the_minimum_number_of_tiles_is_found(tmp_path):
    write_tiles(tmp_path / 'raw' / 'cfos')  # 12 tiles

    assert tile_folders_found(tmp_path, min_file_number=12) == ['raw/cfos']
    assert tile_folders_found(tmp_path, min_file_number=13) == []
