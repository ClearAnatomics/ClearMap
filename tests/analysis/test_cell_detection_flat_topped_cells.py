"""
A cell with a flat top (saturated, or with tied values) is reported once, at the center of that top, wherever the blocks
are cut.
"""
import numpy as np
import pytest

import ClearMap.ParallelProcessing.Block as block
from ClearMap.Analysis.Measurements import maxima_detection
from ClearMap.ImageProcessing.Experts import Cells
from ClearMap.IO import dispatch

ALL = slice(None)


def _ball(center, radius, shape):
    return sum((g - c) ** 2 for g, c in zip(np.indices(shape), center)) <= radius ** 2


def _detect(image, crop=ALL, valid=ALL, with_shapes=True):
    parameter = dict(illumination_correction=None, background_correction=None, equalization=None, dog_filter=None,
                     maxima_detection=dict(h_max=None, shape=5, threshold=200, valid=True, save=False),
                     shape_detection=dict(threshold=200, save=False) if with_shapes else None,
                     intensity_detection=None)
    source = block.Block(source=dispatch.as_source(image), slicing=(crop, ALL, ALL), valid_slicing=(valid, ALL, ALL))
    return Cells.detect_cells_block(source, parameter=parameter, n_threads=1)


def _centers(*args, **kwargs):
    return _detect(*args, **kwargs)[['x', 'y', 'z']].to_numpy().tolist()


def test_the_representative_of_a_region_is_its_center():
    labels = np.zeros((25, 12, 12), dtype=int)
    labels[_ball((5, 6, 5), 3, labels.shape)] = 2
    labels[_ball((16, 5, 6), 4, labels.shape)] = 1

    points = np.vstack(maxima_detection.label_representatives(labels)).T

    np.testing.assert_array_equal(points, [[16, 5, 6], [5, 6, 5]])  # By increasing label


def test_the_representative_lies_in_a_region_that_does_not_hold_its_center_of_mass():
    ring = np.zeros((11, 11, 3), dtype=int)
    ring[1:10, 1:10, 1] = 1
    ring[2:9, 2:9, 1] = 0

    point = maxima_detection.label_representatives(ring)

    assert len(point[0]) == 1 and ring[point][0] == 1


def test_the_representative_is_the_same_element_wherever_the_region_lies():
    # Random regions, with many elements as close to the center of mass: a cell at the border of two blocks is kept once
    # only if both pick the same one
    rng = np.random.default_rng(0)
    for _ in range(100):
        region = rng.random((3, 4, 3)) < 0.6
        picked = set()
        for offset in [(0, 0, 0), (1, 2, 3), (17, 5, 11)]:
            labels = np.zeros((25, 15, 20), dtype=int)
            labels[tuple(slice(o, o + n) for o, n in zip(offset, region.shape))] = region
            point = np.ravel(maxima_detection.label_representatives(labels))
            picked.add(tuple((point - offset).tolist()))
        assert len(picked) == 1


def test_a_flat_topped_cell_is_found_at_its_center_and_by_one_block_only():
    center = (10, 7, 7)
    image = np.full((30, 15, 15), 100, dtype=np.uint16)
    image[_ball(center, 4, image.shape)] = 1000

    assert _centers(image) == [list(center)]
    for border in range(6, 15):  # Two blocks whose valid regions meet anywhere in the cell
        assert _centers(image, valid=slice(0, border)) + _centers(image, valid=slice(border, None)) == [list(center)]


@pytest.mark.parametrize('with_shapes', [False, True])
@pytest.mark.parametrize('start, stop', [(50, 111), (60, 131), (0, 168)])
def test_a_flat_top_longer_than_the_overlap_is_found_by_one_block_only(start, stop, with_shapes):
    image = np.zeros((168, 15, 15), dtype=np.uint16)
    image[start:stop, 7, 7] = 1000

    whole = _centers(image, with_shapes=with_shapes)
    left = _centers(image, slice(0, 100), slice(0, 84), with_shapes)
    right = _centers(image, slice(68, 168), slice(16, 100), with_shapes)

    assert whole == [[(start + stop - 1) // 2, 7, 7]]
    assert left + right == whole


@pytest.mark.parametrize('overlap', [5, 8])
def test_flat_topped_cells_are_the_same_in_blocks_and_in_one_block(overlap, tmp_path):
    image = np.full((60, 60, 60), 100, dtype=np.uint16, order='F')
    for i, x in enumerate((10, 30, 50)):
        for j, y in enumerate((10, 30, 50)):
            image[_ball((x, y, 12 + 4 * (3 * i + j)), 7, image.shape)] = 1000
    np.save(tmp_path / 'image.npy', image)

    def detect(**blocks):
        parameter = dict(illumination_correction=None, background_correction=None, equalization=None, dog_filter=None,
                         maxima_detection=dict(h_max=None, shape=5, threshold=200, valid=True, save=False),
                         shape_detection=dict(threshold=200, save=False), intensity_detection=None)
        cells = Cells.detect_cells(str(tmp_path / 'image.npy'), sink=None, cell_detection_parameter=parameter,
                                   processing_parameter=dict(processes=0, axes=[2], optimization=False, verbose=False,
                                                             **blocks))
        return cells.sort_values(['x', 'y'])[['x', 'y', 'z', 'size']].to_numpy()

    cells = detect(size_min=50, size_max=100, overlap=0)
    in_blocks = detect(size_min=10, size_max=16, overlap=overlap)

    assert cells[:, 2].tolist() == [12 + 4 * k for k in range(9)]
    np.testing.assert_array_equal(in_blocks, cells)
