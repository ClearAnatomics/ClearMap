"""
A pre-stitched channel is imported by :meth:`StitchingProcessor.copy_or_stack`: linked when the file already has the
format of the stitched asset (no copy of a big file), converted otherwise. A link only gives the file another name:
a tif linked as ``*_stitched.npy`` is a tif that every npy reader refuses (the memmap says "the magic string is
not correct").

Only the two path lookups of the worker are faked here, the file, the link and the conversion are the real ones.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from ClearMap.pipeline_orchestrators import stitching_orchestrator
from ClearMap.pipeline_orchestrators.stitching_orchestrator import StitchingProcessor

TIF_SHAPE_ZYX = (6, 10, 12)
OME = {'axes': 'ZYX', 'PhysicalSizeX': 1.625, 'PhysicalSizeY': 1.625, 'PhysicalSizeZ': 3.0}
NPY_MAGIC = b'\x93NUMPY'


def _import_pre_stitched_channel(raw_name: str, stitched_name: str, folder: Path):
    """Write a (big)tiff as *raw_name* and import it as the stitched asset *stitched_name* of a channel"""
    data = np.arange(np.prod(TIF_SHAPE_ZYX), dtype=np.uint16).reshape(TIF_SHAPE_ZYX)
    raw_path = folder / 'raw' / raw_name
    raw_path.parent.mkdir()
    tifffile.imwrite(raw_path, data, bigtiff=True, metadata=OME)  # The header of the file of the bug report
    stitched_path = folder / 'workspace' / stitched_name  # Its folder does not exist yet, like in a new experiment

    raw_asset = SimpleNamespace(path=raw_path, is_regular_file=True, exists=lambda: True)
    worker = SimpleNamespace(get=lambda *args, **kwargs: raw_asset, get_path=lambda *args, **kwargs: stitched_path)
    StitchingProcessor.copy_or_stack(worker, 'vessels')
    return data, raw_path, stitched_path


def test_a_pre_stitched_tif_is_converted_when_the_stitched_asset_is_an_npy(tmp_path):
    data, raw_path, stitched_path = _import_pre_stitched_channel('vessels.ome.tif', 'vessels_stitched.npy', tmp_path)

    assert stitched_path.read_bytes().startswith(NPY_MAGIC)
    npy = np.lib.format.open_memmap(stitched_path, mode='r')  # What every reader of the asset does
    assert np.array_equal(np.asarray(npy), data.T)  # ClearMap stores x, y, z
    assert not stitched_path.samefile(raw_path)  # The tif is left alone: nothing was written through a link


@pytest.mark.parametrize('raw_name, stitched_name', [('vessels.tif', 'vessels_stitched.tif'),
                                                      ('vessels.ome.tif', 'vessels_stitched.tif'),
                                                      ('vessels.tiff', 'vessels_stitched.tif'),
                                                      ('vessels.TIF', 'vessels_stitched.tiff')])
def test_a_pre_stitched_tif_is_linked_not_copied_when_the_stitched_asset_is_a_tif(tmp_path, raw_name, stitched_name):
    data, raw_path, stitched_path = _import_pre_stitched_channel(raw_name, stitched_name, tmp_path)

    assert stitched_path.samefile(raw_path)  # Same format: a link, zero extra space
    assert np.array_equal(tifffile.imread(stitched_path), data)


def test_the_extensions_which_are_one_format_come_from_the_table_of_equivalents(tmp_path, monkeypatch):
    monkeypatch.setattr(stitching_orchestrator, 'EQUIVALENT_EXTENSIONS', (('.tif', '.tiff'), ('.jpg', '.jpeg')))

    _, raw_path, stitched_path = _import_pre_stitched_channel('vessels.jpeg', 'vessels_stitched.jpg', tmp_path)

    assert stitched_path.samefile(raw_path)  # Linked, so no conversion was attempted between the two spellings
