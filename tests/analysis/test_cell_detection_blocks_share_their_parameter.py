"""
Without subprocess (processes=0), the blocks of the cell detection share one parameter dictionary: a block must not change
it, or the next blocks keep the cells centered in their overlap and report them a second time.
"""
import copy

import numpy as np

import ClearMap.ParallelProcessing.Block as block
from ClearMap.ImageProcessing.Experts import Cells
from ClearMap.IO import dispatch

ALL = slice(None)
A, B = (10, 7, 7), (17, 7, 7)


def _image():
    image = np.full((30, 15, 15), 100, dtype=np.uint16)
    image[A] = image[B] = 1000
    return image


def _parameter():
    return dict(illumination_correction=None, background_correction=None, equalization=None, dog_filter=None,
                maxima_detection=dict(h_max=None, shape=5, threshold=200, valid=True, save=False),
                shape_detection=dict(threshold=200, save=False), intensity_detection=None)


def test_a_block_does_not_change_the_parameter_it_is_given():
    parameter = _parameter()
    source = block.Block(source=dispatch.as_source(_image()), slicing=(ALL,) * 3,
                         valid_slicing=(slice(0, 14), ALL, ALL))  # B is in the overlap

    for _ in range(2):
        cells = Cells.detect_cells_block(source, parameter=parameter, n_threads=1)
        assert cells[['x', 'y', 'z']].to_numpy().tolist() == [list(A)]

    assert parameter == _parameter()


def test_the_cells_are_reported_once_without_subprocess(tmp_path):
    image = np.full((15, 15, 60), 100, dtype=np.uint16, order='F')
    planes = list(range(3, 58, 4))
    image[7, 7, planes] = 1000
    np.save(tmp_path / 'image.npy', image)

    cells = Cells.detect_cells(str(tmp_path / 'image.npy'), sink=None, cell_detection_parameter=copy.deepcopy(_parameter()),
                               processing_parameter=dict(processes=0, size_min=10, size_max=16, overlap=5, axes=[2],
                                                         optimization=False, verbose=False))

    assert sorted(cells['z']) == planes
