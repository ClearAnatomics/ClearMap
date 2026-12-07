"""
The files of a tiled or stacked asset are listed on disk when they are asked for. The list was cached at the first read
for the life of the asset (the whole session for the assets of a workspace), so tiles added or deleted afterwards were
not seen: a deleted tile still counted, and a channel whose tiles were copied in later stayed without tiles.
"""
import pytest

from ClearMap.IO.workspace2 import Workspace2
from ClearMap.IO.workspace_asset import Asset, StackedAsset, TiledAsset

SAMPLE_ID = 'S1'
TILES_EXPRESSION = 'tiles/t_<Y,2>_<X,2>.tif'
PLANES_EXPRESSION = 'planes/Z<Z,4>.tif'


def raw_asset(directory, expression) -> Asset:
    workspace = Workspace2(directory, sample_id=SAMPLE_ID)
    workspace.ensure_pipeline('stitching', 'fos', sample_id=SAMPLE_ID, channel_content_type='cells',
                              create_channel=True)
    return Asset(directory, workspace.asset_types['raw'], workspace['fos'].channel_spec,
                 expression=expression, sample_id=SAMPLE_ID)


def write_files(directory, *names):
    for name in names:
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text(name)


def tile_name(y, x):
    return f'tiles/t_{y:02d}_{x:02d}.tif'


def test_a_tile_deleted_after_the_first_read_makes_the_asset_incomplete(tmp_path):
    asset = raw_asset(tmp_path, TILES_EXPRESSION)
    write_files(tmp_path, *(tile_name(y, x) for y in range(2) for x in range(2)))
    assert isinstance(asset, TiledAsset)
    assert asset.exists()

    (tmp_path / tile_name(1, 0)).unlink()

    assert not asset.exists()
    assert asset.n_files_present == 3
    assert str(tmp_path / tile_name(1, 0)) not in [str(f) for f in asset.file_list]


def test_tiles_copied_in_after_the_first_read_are_seen(tmp_path):
    asset = raw_asset(tmp_path, TILES_EXPRESSION)
    (tmp_path / 'tiles').mkdir()
    with pytest.warns(UserWarning, match='No tiles found'):
        assert not asset.exists()

    write_files(tmp_path, *(tile_name(y, x) for y in range(2) for x in range(3)))

    assert asset.exists()
    assert asset.tile_grid_shape == {'X': 3, 'Y': 2}


def test_a_plane_deleted_after_the_first_read_is_counted_missing(tmp_path):
    planes = raw_asset(tmp_path, PLANES_EXPRESSION)
    write_files(tmp_path, *(f'planes/Z{z:04d}.tif' for z in range(4)))
    assert isinstance(planes, StackedAsset)
    assert planes.exists()

    (tmp_path / 'planes' / 'Z0002.tif').unlink()

    assert not planes.exists()
    assert list(planes.stack_indices) == [0, 1, 3]
