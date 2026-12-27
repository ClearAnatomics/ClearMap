"""
skeletonize_index removes the points of the binary in place, through a flat array. A slice of a larger array can only be
flattened to a copy: the points were removed from the copy, and the slice was returned unchanged.
"""
import numpy as np
import pytest
from scipy import ndimage

from ClearMap.ImageProcessing.Skeletonization import PK12, Skeletonization

SHAPE = (24, 25, 26)
LARGER_SHAPE = (30, 60, 32)

SLICINGS = {'inside': np.s_[3:27, 2:27, 4:30],
            'steps': np.s_[3:27, 1:51:2, 4:30],
            'reversed': np.s_[26:2:-1, 26:1:-1, 29:3:-1]}

all_layouts = pytest.mark.parametrize('order', ['C', 'F'])
all_slicings = pytest.mark.parametrize('slicing', SLICINGS.values(), ids=SLICINGS.keys())


def _binary():
    smooth = ndimage.gaussian_filter(np.random.default_rng(0).random(SHAPE), 2)
    binary = smooth > np.quantile(smooth, 0.6)
    binary[[0, -1]] = binary[:, [0, -1]] = binary[:, :, [0, -1]] = False
    return binary


def _larger_array(order, slicing):
    larger = np.ones(LARGER_SHAPE, dtype=bool, order=order)
    larger[slicing] = _binary()
    return larger


@all_layouts
@all_slicings
@pytest.mark.parametrize('delete_border', [False, True])
def test_a_slice_is_skeletonized_in_place_as_its_copy(order, slicing, delete_border):
    larger = _larger_array(order, slicing)
    expected = PK12.skeletonize_index(_binary(), n_processes=1, verbose=False)
    expected_larger = larger.copy()
    expected_larger[slicing] = expected
    binary = larger[slicing]

    skeleton = PK12.skeletonize_index(binary, delete_border=delete_border, n_processes=1, verbose=False)

    assert skeleton is binary
    assert 0 < expected.sum() < _binary().sum()
    np.testing.assert_array_equal(larger, expected_larger)


@all_layouts
@all_slicings
def test_the_points_removals_and_radii_of_a_slice_are_those_of_its_copy(order, slicing):
    parameters = dict(return_points=True, removals=True, radii=True, n_processes=1, verbose=False)
    expected = PK12.skeletonize_index(_binary(), **parameters)

    result = PK12.skeletonize_index(_larger_array(order, slicing)[slicing], **parameters)

    for array, expected_array in zip(result, expected, strict=True):
        np.testing.assert_array_equal(array, expected_array)


@all_layouts
def test_a_contiguous_binary_is_skeletonized_in_place(order):
    binary = np.asarray(_binary(), order=order)

    skeleton = PK12.skeletonize_index(binary, n_processes=1, verbose=False)

    assert skeleton is binary
    np.testing.assert_array_equal(binary, PK12.skeletonize_index(_binary(), n_processes=1, verbose=False))


@pytest.mark.parametrize('in_place', [False, True])
def test_skeletonize_changes_a_slice_only_in_place(in_place):
    larger = _larger_array('C', SLICINGS['inside'])
    before = larger.copy()

    skeleton = Skeletonization.skeletonize(larger[SLICINGS['inside']], in_place=in_place, n_processes=1, verbose=False)

    np.testing.assert_array_equal(skeleton.array, PK12.skeletonize_index(_binary(), n_processes=1, verbose=False))
    assert np.array_equal(larger, before) != in_place
