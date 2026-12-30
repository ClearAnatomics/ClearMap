"""
The convolutions at flat indices read a flat array with the strides of the source. A non-contiguous source (most
slices) is flattened to a copy: the strides must be those of the copy, not of the array the slice is taken from.
"""
import numpy as np
import pytest
from scipy import ndimage

import ClearMap.ParallelProcessing.DataProcessing.ConvolvePointList as cpl

SHAPE = (21, 20, 30)
KERNEL = np.arange(27).reshape(3, 3, 3)

SLICINGS = {'whole': np.s_[:, :, :],
            'first_axis': np.s_[3:15],  # Contiguous in C order only
            'last_axis': np.s_[:, :, 4:14],  # Contiguous in F order only
            'all_axes': np.s_[2:19, 1:18, 4:14],
            'steps': np.s_[::2, :, ::3],
            'every_other_of_the_last_axis': np.s_[:, :, ::2],  # numpy flattens it (C order) without a copy
            'reversed': np.s_[::-1, ::-1, ::-1]}

all_layouts = pytest.mark.parametrize('order', ['C', 'F'])
all_slicings = pytest.mark.parametrize('slicing', SLICINGS.values(), ids=SLICINGS.keys())
with_and_without_border_check = pytest.mark.parametrize('check_border', [True, False])


def _binary(order):
    return np.asarray(np.random.default_rng(0).random(SHAPE) > 0.5, order=order)


def _flat_indices_inside(shape, order):
    """The flat indices of the pixels which are not on the border: a flat index wraps around it."""
    is_inside = np.zeros(shape, dtype=bool)
    is_inside[1:-1, 1:-1, 1:-1] = True
    return np.flatnonzero(is_inside.reshape(-1, order=order))


def _order_of_the_flat_indices(source):
    return 'F' if np.isfortran(source) else 'C'


def _convolve_by_scipy(source, indices):
    convolved = ndimage.correlate(source.astype(int), KERNEL, mode='constant')
    return convolved.reshape(-1, order=_order_of_the_flat_indices(source))[indices]


@all_layouts
@all_slicings
@with_and_without_border_check
def test_a_slice_is_convolved_at_flat_indices_as_by_scipy(order, slicing, check_border):
    source = _binary(order)[slicing]
    indices = _flat_indices_inside(source.shape, _order_of_the_flat_indices(source))

    convolved = cpl.convolve_3d_indices(source, KERNEL, indices, check_border=check_border, processes=1)

    np.testing.assert_array_equal(convolved, _convolve_by_scipy(source, indices))


@all_layouts
@all_slicings
@with_and_without_border_check
def test_the_convolution_of_a_slice_is_compared_to_the_maximal_value(order, slicing, check_border):
    source = _binary(order)[slicing]
    indices = _flat_indices_inside(source.shape, _order_of_the_flat_indices(source))
    expected = _convolve_by_scipy(source, indices)
    max_value = np.median(expected)

    is_smaller = cpl.convolve_3d_indices_if_smaller_than(source, KERNEL, indices, max_value, check_border=check_border,
                                                         processes=1)

    np.testing.assert_array_equal(is_smaller, expected < max_value)


@with_and_without_border_check
def test_convolve_3d_ignores_explicit_view_strides_for_a_slice(check_border):
    source = _binary('C')[:, :, ::2]
    indices = np.array([np.ravel_multi_index((10, 10, 7), source.shape)])
    strides = np.array(source.strides) // source.itemsize

    convolved = cpl.convolve_3d(source, KERNEL, indices=indices, strides=strides,
                                check_border=check_border, processes=1)

    np.testing.assert_array_equal(convolved, _convolve_by_scipy(source, indices))


def test_a_flat_source_is_convolved_with_the_strides_given():
    source = _binary('C')
    indices = _flat_indices_inside(SHAPE, 'C')
    strides = [SHAPE[1] * SHAPE[2], SHAPE[2], 1]

    convolved = cpl.convolve_3d(source.reshape(-1), KERNEL, indices=indices, strides=strides, processes=1)

    np.testing.assert_array_equal(convolved, _convolve_by_scipy(source, indices))


def test_a_flat_source_without_strides_is_refused():
    with pytest.raises(ValueError, match='strides'):
        cpl.convolve_3d_indices(_binary('C').reshape(-1), KERNEL, np.array([700]), processes=1)


@all_layouts
def test_a_contiguous_source_is_not_copied(order):
    source = _binary(order)

    flat, _ = cpl._flatten(source)

    assert np.shares_memory(flat, source)
