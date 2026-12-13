"""
The overlay preview of the tiles read the npy copies of the tiles whatever the channel had: it tested
``sample_manager.has_npy``, the method itself, which is always true. For tiles kept as tif, the npy file list was
empty and the preview came out black (only its shape was right). It now asks has_npy for its channel.
"""
import numpy as np
import pytest
import tifffile

import ClearMap.pipeline_orchestrators.stitching_orchestrator as stitching_orchestrator

from .conftest import RAW_FOLDER_NAME

TILE_SHAPE = (3, 24, 32)  # z, y, x
TILE_VALUES = (100, 200, 300, 400)
OME_METADATA = {'axes': 'ZYX', 'PhysicalSizeX': 1.625, 'PhysicalSizeY': 1.625, 'PhysicalSizeZ': 3.0}


def _overlaps_of_the_microscope(path):
    return {'overlap': {'X': 6.4, 'Y': 3.2}}


@pytest.fixture()
def tif_channel(experiment, channel_editor, tmp_path, monkeypatch) -> str:
    """2 x 2 tif tiles, each filled with its own value, never converted to npy"""
    folder = tmp_path / RAW_FOLDER_NAME / 'tiles'
    folder.mkdir(parents=True)
    tile_values = iter(TILE_VALUES)
    for y in range(2):
        for x in range(2):
            tifffile.imwrite(folder / f'tile[{y:02d} x {x:02d}].ome.tif',
                             np.full(TILE_SHAPE, next(tile_values), dtype=np.uint16), metadata=OME_METADATA)
    channel_editor.add('tif', 'nuclei')
    experiment.apply_ui_patch({'sample': {'channels': {'tif': {'path': str(folder / 'tile[<Y,2> x <X,2>].ome.tif')}}}})
    experiment.get_worker('stitching').setup_if_needed()
    monkeypatch.setattr(stitching_orchestrator, 'parse_ome_info', _overlaps_of_the_microscope)
    return 'tif'


def test_the_overlay_preview_of_tif_tiles_shows_every_tile(experiment, tif_channel):
    assert not experiment.sample_manager.has_npy(tif_channel)

    overlay = experiment.get_worker('stitching').stitch_overlay(tif_channel, color=False)

    assert set(np.unique(overlay)) >= set(TILE_VALUES)
