"""
The cell detection of a block keeps the cells centered in its valid region, but the cells centered in the overlap
with its neighbours (the halo) still seed the shape detection: a cell at the border of the valid region stops where
its neighbour starts, as when the whole image is one block, instead of flooding the neighbour's territory.
"""
import numpy as np
import pytest

import ClearMap.IO.IO as clearmap_io
import ClearMap.ParallelProcessing.Block as block
from ClearMap.ImageProcessing.Experts import Cells

ALL = (slice(None),) * 3
A, B = (10, 7, 7), (17, 7, 7)  # Two touching cells along x
VALID_A_ONLY = (slice(0, 14), slice(None), slice(None))  # The valid region ends between them: B is in the halo


def _image():
    grid = np.indices((30, 15, 15)).astype(float)
    def blob(center):
        return 1000 * np.exp(-sum((g - c) ** 2 for g, c in zip(grid, center)) / (2 * 2.5 ** 2))
    return (100 + blob(A) + blob(B)).astype(np.uint16)


def _detect(valid_slicing, shape_detection=True):
    parameter = dict(illumination_correction=None, background_correction=None, equalization=None, dog_filter=None,
                     maxima_detection=dict(h_max=None, shape=5, threshold=200, valid=True, save=False),
                     shape_detection=dict(threshold=200, save=False) if shape_detection else None,
                     intensity_detection=dict(method='sum', shape=3, measure=['source']) if shape_detection else None)
    source = block.Block(source=clearmap_io.as_source(_image()), slicing=ALL, valid_slicing=valid_slicing)
    return Cells.detect_cells_block(source, parameter=parameter, n_threads=1).sort_values('x')


def test_a_cell_beside_a_halo_cell_has_the_shape_it_has_in_one_block():
    whole = _detect(ALL)
    assert whole[['x', 'y', 'z']].to_numpy().tolist() == [list(A), list(B)]

    border = _detect(VALID_A_ONLY)

    assert border[['x', 'y', 'z']].to_numpy().tolist() == [list(A)]  # B belongs to the neighbouring block
    assert border['size'].iloc[0] == whole['size'].iloc[0]
    assert border['source'].iloc[0] == pytest.approx(whole['source'].iloc[0])


def test_the_halo_cells_are_dropped_without_shape_detection():
    border = _detect(VALID_A_ONLY, shape_detection=False)

    assert border[['x', 'y', 'z']].to_numpy().tolist() == [list(A)]


def test_the_blocks_can_share_their_parameter():
    parameter = dict(illumination_correction=None, background_correction=None, equalization=None, dog_filter=None,
                     maxima_detection=dict(h_max=None, shape=5, threshold=200, valid=True, save=False),
                     shape_detection=dict(threshold=200, save=False), intensity_detection=None)
    source = block.Block(source=clearmap_io.as_source(_image()), slicing=ALL, valid_slicing=VALID_A_ONLY)

    # As without subprocess (processes=0): the second block used to keep its halo cells
    for _ in range(2):
        cells = Cells.detect_cells_block(source, parameter=parameter, n_threads=1)
        assert cells[['x', 'y', 'z']].to_numpy().tolist() == [list(A)]
