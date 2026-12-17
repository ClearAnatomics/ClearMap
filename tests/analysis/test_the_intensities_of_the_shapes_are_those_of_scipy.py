"""
find_intensity measures each shape of the cell detection (sum, mean, max or min of an image over the voxels of a
label), on the labelled voxels only. Its values are those of scipy.ndimage.sum, mean, maximum and minimum, which would
read the whole block, and sort it for the maximum and the minimum (#P0033).
"""
import tracemalloc

import numpy as np
import pytest
import scipy.ndimage

from ClearMap.Analysis.Measurements import shape_detection
from ClearMap.Utils.exceptions import ClearMapValueError

SHAPES_SHAPE = (40, 30, 20)
MAX_LABEL = 59
EMPTY_LABEL = 7
LABEL_ABOVE_MAX_LABEL = MAX_LABEL + 5
SCIPY_MEASURES = {'sum': scipy.ndimage.sum, 'mean': scipy.ndimage.mean,
                  'max': scipy.ndimage.maximum, 'min': scipy.ndimage.minimum}


def _shapes():
    rng = np.random.default_rng(0)
    shapes = rng.integers(0, MAX_LABEL + 1, SHAPES_SHAPE).astype(np.int32)
    shapes[shapes == EMPTY_LABEL] = 0
    shapes[0, 0, :3] = LABEL_ABOVE_MAX_LABEL  # Above max_label: not measured
    return shapes


def _images():
    rng = np.random.default_rng(1)
    return {'uint16': rng.integers(0, 65535, SHAPES_SHAPE).astype(np.uint16),
            'float64, negative': rng.normal(-5, 3, SHAPES_SHAPE),  # A DoG filtered image can be negative
            'float32': rng.normal(0, 3, SHAPES_SHAPE).astype(np.float32),
            'int16, negative': rng.integers(-30000, 30000, SHAPES_SHAPE).astype(np.int16),
            'not contiguous': rng.integers(0, 65535, SHAPES_SHAPE[::-1]).astype(np.uint16).T}


def _scipy_measure(method, image, shapes):
    return np.asarray(SCIPY_MEASURES[method](image, labels=shapes, index=np.arange(1, MAX_LABEL + 1)))


@pytest.mark.filterwarnings('ignore:invalid value encountered in divide')  # The mean of the empty label
@pytest.mark.parametrize('method', sorted(SCIPY_MEASURES))
@pytest.mark.parametrize('image_name', sorted(_images()))
def test_each_measure_is_that_of_scipy_to_the_last_bit(method, image_name):
    image, shapes = _images()[image_name], _shapes()

    intensities = shape_detection.find_intensity(image, shapes, max_label=MAX_LABEL, method=method)

    expected = _scipy_measure(method, image, shapes)
    np.testing.assert_array_equal(intensities, expected)  # NaN where scipy has NaN (the mean of the empty label)
    assert intensities.dtype == expected.dtype


@pytest.mark.parametrize('method', ['max', 'min'])
@pytest.mark.parametrize('nan_voxel', [0, 3, -1])
def test_nan_give_the_extremes_scipy_gives(method, nan_voxel):
    """scipy sorts the values, NaN last: a NaN makes the maximum NaN, the minimum skips it unless it is all there is"""
    image, shapes = _images()['float64, negative'], _shapes()
    image[tuple(np.argwhere(shapes == 5)[nan_voxel])] = np.nan
    image[shapes == 9] = np.nan  # A shape of NaN only

    with np.errstate(invalid='ignore'):
        intensities = shape_detection.find_intensity(image, shapes, max_label=MAX_LABEL, method=method)

    np.testing.assert_array_equal(intensities, _scipy_measure(method, image, shapes))


@pytest.mark.parametrize('method', ['max', 'min'])
def test_infinite_values_give_the_extremes_scipy_gives(method):
    """An extreme is never a starting value: a shape of -inf only has -inf as maximum, one of +inf +inf as minimum"""
    image, shapes = _images()['float64, negative'], _shapes()
    image[shapes == 5] = -np.inf
    image[shapes == 6] = np.inf
    image[tuple(np.argwhere(shapes == 8)[0])] = np.inf

    intensities = shape_detection.find_intensity(image, shapes, max_label=MAX_LABEL, method=method)

    np.testing.assert_array_equal(intensities, _scipy_measure(method, image, shapes))


def test_without_shapes_there_is_no_intensity():
    image, shapes = _images()['uint16'], np.zeros(SHAPES_SHAPE, dtype=np.int32)

    assert len(shape_detection.find_intensity(image, shapes, method='max')) == 0


def test_an_unknown_method_is_refused_with_the_known_ones():
    with pytest.raises(ClearMapValueError, match="'median'.*'max'"):
        shape_detection.find_intensity(_images()['uint16'], _shapes(), max_label=MAX_LABEL, method='median')


def test_measuring_the_maximum_allocates_less_than_the_image_when_shapes_are_a_few_percent_of_it():
    rng = np.random.default_rng(2)
    image = rng.integers(0, 65535, (100, 100, 40)).astype(np.uint16)
    shapes = np.zeros(image.shape, dtype=np.int32)
    shapes.flat[rng.choice(shapes.size, shapes.size // 50, replace=False)] = rng.integers(1, 300, shapes.size // 50)
    tracemalloc.start()
    try:
        shape_detection.find_intensity(image, shapes, max_label=299, method='max')
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak < image.nbytes  # scipy.ndimage.maximum would sort the whole image: 7 times its size
