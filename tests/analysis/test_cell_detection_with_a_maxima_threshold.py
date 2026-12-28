"""
With a maxima threshold above the shape detection threshold, the cells grow down to the shape detection threshold but
the maxima between the two are not cells of their own. Without it, lowering the shape detection threshold to get whole
cells also detects the dim maxima.
"""
import numpy as np

from ClearMap.IO import dispatch
import ClearMap.ParallelProcessing.Block as block
from ClearMap.ImageProcessing.Experts import Cells

ALL = (slice(None),) * 3


def _detect(maxima_threshold, shape_threshold):
    image = np.full((30, 15, 15), 10, dtype=np.uint16)
    image[3:10, 3:10, 3:10] = 300  # A cell with a dim rim
    image[5:8, 5:8, 5:8] = 1000
    image[20:23, 6:9, 6:9] = 250  # A dim spot
    parameter = dict(illumination_correction=None, background_correction=None, equalization=None, dog_filter=None,
                     maxima_detection=dict(h_max=None, shape=5, threshold=maxima_threshold, valid=True, save=False),
                     shape_detection=dict(threshold=shape_threshold, save=False), intensity_detection=None)
    cells = Cells.detect_cells_block(block.Block(source=dispatch.as_source(image), slicing=ALL, valid_slicing=ALL),
                                     parameter=parameter, n_threads=1)
    return sorted(cells['size'].tolist())


def test_one_threshold_cuts_the_cell_or_detects_the_dim_spot():
    assert _detect(maxima_threshold=0, shape_threshold=600) == [27]  # Only the core of the cell
    assert _detect(maxima_threshold=0, shape_threshold=100) == [27, 343]  # The whole cell, and the spot


def test_a_maxima_threshold_gives_the_whole_cell_without_the_dim_spot():
    assert _detect(maxima_threshold=600, shape_threshold=100) == [343]
