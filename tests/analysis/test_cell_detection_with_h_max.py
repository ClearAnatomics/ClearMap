"""
The cell detection of a block with an h-max transform (maxima_detection.h_max, #46) finds the centers of its maxima:
a block is not an array of intensities. The centers are fractional, and the shapes grow from the pixels they fall in.
"""
import numpy as np

import ClearMap.IO.IO as clearmap_io
import ClearMap.ParallelProcessing.Block as block
from ClearMap.ImageProcessing.Experts import Cells

ALL = (slice(None),) * 3


def test_the_cells_of_a_block_are_found_with_an_h_max_transform():
    image = np.full((15, 15, 15), 100, dtype=np.uint16)
    image[3:6, 3:6, 3:6] = 1000
    image[10:13, 10:13, 10:13] = 800
    parameter = dict(illumination_correction=None, background_correction=None, equalization=None, dog_filter=None,
                     maxima_detection=dict(h_max=50, shape=5, threshold=200, valid=True, save=False),
                     shape_detection=None, intensity_detection=None)

    cells = Cells.detect_cells_block(block.Block(source=clearmap_io.as_source(image), slicing=ALL, valid_slicing=ALL),
                                     parameter=parameter, n_threads=1)

    np.testing.assert_array_equal(np.sort(cells[['x', 'y', 'z']].to_numpy(), axis=0), [[4, 4, 4], [11, 11, 11]])


def test_the_shapes_of_the_cells_grow_from_fractional_centers_with_an_h_max_transform():
    image = np.full((15, 15, 15), 100, dtype=np.uint16)
    image[3:7, 3:7, 3:7] = 1000  # An even width: its center is at 4.5
    image[10:13, 10:13, 10:13] = 800
    parameter = dict(illumination_correction=None, background_correction=None, equalization=None, dog_filter=None,
                     maxima_detection=dict(h_max=50, shape=5, threshold=200, valid=True, save=False),
                     shape_detection=dict(threshold=200, save=False), intensity_detection=None)

    cells = Cells.detect_cells_block(block.Block(source=clearmap_io.as_source(image), slicing=ALL, valid_slicing=ALL),
                                     parameter=parameter, n_threads=1)

    cells = cells.sort_values('x')
    np.testing.assert_array_equal(cells[['x', 'y', 'z']].to_numpy(), [[4.5, 4.5, 4.5], [11, 11, 11]])
    np.testing.assert_array_equal(cells['size'].to_numpy(), [64, 27])


def test_a_maximum_below_the_shape_threshold_is_not_a_cell_with_an_h_max_transform():
    image = np.full((30, 15, 15), 100, dtype=np.uint16)
    image[3:6, 6:9, 6:9] = 1000
    image[20:23, 6:9, 6:9] = 400  # A maximum, below the shape threshold
    parameter = dict(illumination_correction=None, background_correction=None, equalization=None, dog_filter=None,
                     maxima_detection=dict(h_max=50, shape=5, threshold=200, valid=True, save=False),
                     shape_detection=dict(threshold=600, save=False),
                     intensity_detection=dict(method='max', shape=3, measure=['source']))

    cells = Cells.detect_cells_block(block.Block(source=clearmap_io.as_source(image), slicing=ALL, valid_slicing=ALL),
                                     parameter=parameter, n_threads=1)

    np.testing.assert_array_equal(cells[['x', 'y', 'z', 'size', 'source']].to_numpy(), [[4, 7, 7, 27, 1000]])
