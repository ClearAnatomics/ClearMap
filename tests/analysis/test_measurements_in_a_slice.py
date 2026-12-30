"""
The compiled code reads and writes flat buffers with the strides of the source and of the sink, without checking any
bound. The strides must be those of the flat buffer, also for a slice of a larger array. See also
tests/image_processing/test_non_contiguous_sources.py.
"""
import numpy as np
import pytest

import ClearMap.Analysis.Measurements.MeasureExpression as measure_expression
import ClearMap.ParallelProcessing.DataProcessing.ArrayProcessing as ap
import ClearMap.ParallelProcessing.DataProcessing.MeasurePointList as mpl
from ClearMap.IO import dispatch

SHAPE = (21, 20, 30)
RADIUS = 3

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


@pytest.mark.parametrize('slicing', [np.s_[:, :, 4:14], np.s_[:, :, ::2], np.s_[::-1, ::-1, ::-1]])
def test_a_non_contiguous_sink_is_refused(slicing):
    image = _image('C', dtype=float)[slicing]
    parent = np.zeros(SHAPE)

    with pytest.raises(ValueError, match='contiguous'):
        ap.correlate1d(image, np.ones(3), sink=parent[slicing], processes=1)

    assert not parent.any()
