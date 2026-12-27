"""
The compiled code reads a flat buffer with the strides of the source, without checking any bound. The buffer of a
non-contiguous source (most slices) is a contiguous copy: the strides must be those of the copy, not of the array the
slice is taken from.
"""
import numpy as np
import pytest
from scipy import ndimage

import ClearMap.Analysis.Measurements.MeasureExpression as measure_expression
import ClearMap.ImageProcessing.Topology.Topology3d as topology
import ClearMap.ParallelProcessing.DataProcessing.ArrayProcessing as ap
import ClearMap.ParallelProcessing.DataProcessing.MeasurePointList as mpl
from ClearMap.IO import dispatch

SHAPE = (21, 20, 30)
RADIUS = 3
METHODS = {'max': np.max, 'min': np.min, 'mean': np.mean, 'sum': np.sum}

SLICINGS = {'whole': np.s_[:, :, :],
            'first_axis': np.s_[3:15],  # Contiguous in C order only
            'last_axis': np.s_[:, :, 4:14],  # Contiguous in F order only
            'all_axes': np.s_[2:19, 1:18, 4:14],
            'steps': np.s_[::2, :, ::3],
            'every_other_of_the_last_axis': np.s_[:, :, ::2],  # numpy flattens it (C order) without a copy
            'reversed': np.s_[::-1, ::-1, ::-1]}

all_layouts = pytest.mark.parametrize('order', ['C', 'F'])
all_slicings = pytest.mark.parametrize('slicing', SLICINGS.values(), ids=SLICINGS.keys())


def _image(order, dtype=np.uint16):
    return np.asarray(np.random.default_rng(0).integers(0, 60000, SHAPE, dtype=np.uint16), dtype=dtype, order=order)


def _points(shape):
    """Random points, and the corners, where the ball is cut by the border."""
    inside = np.random.default_rng(1).integers(0, shape, (40, 3))
    corners = np.array(list(np.ndindex(2, 2, 2))) * (np.array(shape) - 1)
    return np.vstack([inside, corners])


def _measure_by_brute_force(image, points, function):
    grid = np.indices(image.shape)
    return [function(image[np.sum((grid - point[:, None, None, None]) ** 2, axis=0) <= RADIUS ** 2])
            for point in points]


@all_layouts
@all_slicings
@pytest.mark.parametrize('method', METHODS)
def test_the_expression_measured_in_a_slice_is_that_of_a_brute_force_search(order, slicing, method):
    image = _image(order)[slicing]
    points = _points(image.shape)

    measured = measure_expression.measure_expression(image, points, RADIUS, method=method, n_processes=1).array

    np.testing.assert_allclose(measured, _measure_by_brute_force(image, points, METHODS[method]))


@all_layouts
@all_slicings
def test_the_first_smaller_pixel_found_in_a_slice_is_that_of_a_brute_force_search(order, slicing):
    image = _image(order)[slicing]
    points = _points(image.shape)
    search, _ = measure_expression.search_indices([RADIUS], ndim=3)
    threshold = 10000

    found = mpl.find_smaller_than_value(image, points, search, threshold, processes=1).array

    for point, index in zip(points, found):
        inside = np.all((point + search >= 0) & (point + search < image.shape), axis=1)
        is_smaller = np.zeros(len(search), dtype=bool)
        is_smaller[inside] = image[tuple((point + search[inside]).T)] < threshold
        assert index == (np.argmax(is_smaller) if is_smaller.any() else len(search))


@all_layouts
@pytest.mark.parametrize('slicing', [SLICINGS['whole'], SLICINGS['last_axis']], ids=['whole', 'last_axis'])
def test_a_slice_of_a_memory_map_is_measured_at_the_right_positions(order, slicing, tmp_path):
    np.save(tmp_path / 'image.npy', _image(order))
    source = dispatch.as_source(str(tmp_path / 'image.npy'), mode='r', slicing=slicing)
    image = _image(order)[slicing]
    points = _points(image.shape)

    measured = measure_expression.measure_expression(source, points, RADIUS, method='max', n_processes=1).array

    np.testing.assert_array_equal(measured, _measure_by_brute_force(image, points, np.max))


@all_layouts
@all_slicings
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_a_slice_is_correlated_as_by_scipy(order, slicing, axis):
    image = _image(order, dtype=float)[slicing]
    kernel = np.array([1., 2., 4.])

    correlated = ap.correlate1d(image, kernel, axis=axis, processes=1).array

    np.testing.assert_allclose(correlated, ndimage.correlate1d(image, kernel, axis=axis, mode='constant'))


@all_layouts
@all_slicings
def test_the_topology_index_of_a_slice_is_that_of_a_correlation_by_scipy(order, slicing):
    binary = (_image(order) > 30000)[slicing]
    kernel = topology.index_kernel(dtype=float)

    index = topology.index_from_binary(binary, processes=1).array

    np.testing.assert_array_equal(index, ndimage.correlate(binary.astype(float), kernel, mode='constant'))


@all_layouts
@all_slicings
def test_a_slice_is_written_to_a_file(order, slicing, tmp_path):
    image = _image(order)[slicing]

    ap.write(str(tmp_path / 'image.npy'), image, processes=1)

    np.testing.assert_array_equal(np.load(tmp_path / 'image.npy'), image)


@all_layouts
@all_slicings
def test_the_strides_and_order_are_those_of_the_flat_buffer(order, slicing):
    image = _image(order)[slicing]

    _, flat, shape, strides, flat_order = ap.initialize_source(image, as_1d=True, return_shape=True,
                                                               return_strides=True, return_order=True)

    assert flat.flags.c_contiguous and tuple(shape) == image.shape
    np.testing.assert_array_equal(flat[np.tensordot(strides, np.indices(image.shape), axes=1)], image)
    np.testing.assert_array_equal(flat.reshape(image.shape, order=flat_order), image)


@all_layouts
def test_a_contiguous_source_is_not_copied(order, tmp_path):
    image = _image(order)
    np.save(tmp_path / 'image.npy', image)
    memory_map = dispatch.as_source(str(tmp_path / 'image.npy'), mode='r')
    contiguous_slice = image[3:15] if order == 'C' else image[:, :, 4:14]

    for source in (image, contiguous_slice, image > 30000, memory_map):
        source, flat, strides = ap.initialize_source(source, as_1d=True, return_strides=True)
        assert np.shares_memory(flat, source.as_buffer())
        assert tuple(strides) == source.element_strides


@pytest.mark.parametrize('slicing', [np.s_[:, :, 4:14], np.s_[:, :, ::2], np.s_[::-1, ::-1, ::-1]])
def test_a_non_contiguous_sink_is_refused(slicing):
    image = _image('C', dtype=float)[slicing]
    parent = np.zeros(SHAPE)

    with pytest.raises(ValueError, match='contiguous'):
        ap.correlate1d(image, np.ones(3), sink=parent[slicing], processes=1)

    assert not parent.any()
