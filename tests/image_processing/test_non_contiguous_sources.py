"""
The array processing flattens its source for the Cython code. A non-contiguous source (a slice of a larger image) is
repacked on the way, so its strides and order must be those of the repacked data, not those of the larger image.
"""
import numpy as np
import pytest
import scipy.ndimage as ndi

import ClearMap.ParallelProcessing.Block as block
import ClearMap.ParallelProcessing.DataProcessing.ArrayProcessing as ap
from ClearMap.Analysis.Measurements import MeasureExpression
from ClearMap.ImageProcessing.Topology import Topology3d
from ClearMap.IO import dispatch
from ClearMap.Utils.exceptions import IncompatibleSource

ALL = slice(None)
SLICINGS = {'all': (ALL, ALL, ALL), 'z': (ALL, ALL, slice(4, 14)), 'x': (slice(3, 15), ALL, ALL),
            'xyz': (slice(2, 14), slice(3, 16), slice(4, 14)), 'step': (ALL, slice(None, None, 2), ALL),
            'reversed': (slice(None, None, -1), ALL, ALL)}


@pytest.fixture(params=['C', 'F'])
def image(request):
    return np.asarray(np.random.default_rng(0).integers(0, 1000, (17, 18, 19), dtype=np.uint16), order=request.param)


@pytest.fixture(params=SLICINGS.values(), ids=SLICINGS.keys())
def slicing(request):
    return request.param


@pytest.fixture
def view(image, slicing):
    return image[slicing]


def _strided(flat, shape, strides):
    """What the Cython code reads at each position"""
    return flat[np.tensordot(strides, np.indices(shape), axes=1)]


def test_the_strides_and_the_order_are_those_of_the_flat_buffer(view):
    _, flat, shape, strides, order = ap.initialize_source(view, as_1d=True, return_shape=True, return_strides=True,
                                                          return_order=True)

    np.testing.assert_array_equal(_strided(flat, shape, strides), view)
    np.testing.assert_array_equal(flat.reshape(shape, order=order), view)


def test_the_strides_of_a_block_are_those_of_the_flat_buffer(image, slicing):
    source = block.Block(source=dispatch.as_source(image), slicing=slicing)

    _, flat, shape, strides = ap.initialize_source(source, as_1d=True, return_shape=True, return_strides=True)

    np.testing.assert_array_equal(_strided(flat, shape, strides), image[slicing])


def test_a_contiguous_source_is_not_copied(image):
    _, flat = ap.initialize_source(image, as_1d=True)

    assert np.shares_memory(flat, image)


@pytest.mark.parametrize('method', ['max', 'min', 'mean', 'sum'])
def test_measure_expression(view, method):
    points = np.array([[0, 0, 0], [5, 5, 5], [9, 7, 3], [7, 8, 9]])
    radius = 3
    grid = np.indices(view.shape)
    balls = [view[sum((g - p) ** 2 for g, p in zip(grid, point)) <= radius ** 2] for point in points]

    expression = MeasureExpression.measure_expression(view, points, radius, method=method, n_processes=1)

    np.testing.assert_allclose(expression.array, [getattr(np, method)(ball) for ball in balls])


@pytest.mark.parametrize('axis', [0, 1, 2])
def test_correlate1d(view, axis):
    kernel = np.array([1., 2., 4.])

    result = ap.correlate1d(view, kernel, axis=axis, processes=1)

    np.testing.assert_allclose(result.array, ndi.correlate1d(view.astype(float), kernel, axis=axis, mode='constant'))


def test_index_from_binary(image, slicing):
    binary = (image > 500)[slicing]  # Not view > 500, which is contiguous

    result = Topology3d.index_from_binary(binary, processes=1)
    expected = ndi.correlate(binary.astype(np.int64), Topology3d.index_kernel(dtype=np.int64), mode='constant')

    np.testing.assert_array_equal(result.array, expected)


@pytest.mark.parametrize('to_file', [False, True], ids=['array', 'file'])
def test_apply_lut(view, to_file, tmp_path):
    lut = np.arange(1000, dtype=np.uint16)[::-1].copy()

    result = ap.apply_lut(view, lut, sink=str(tmp_path / 'sink.npy') if to_file else None, processes=1)

    np.testing.assert_array_equal(result.array, lut[view])


def test_apply_lut_refuses_a_sink_of_another_order():
    source = np.zeros((7, 8, 9), dtype=np.uint16)[:, ::2]  # Flattened in C order
    sink = np.zeros(source.shape, dtype=np.uint16, order='F')

    with pytest.raises(IncompatibleSource, match='order'):
        ap.apply_lut(source, np.zeros(1, dtype=np.uint16), sink=sink, processes=1)


def test_write(view, tmp_path):
    path = str(tmp_path / 'written.npy')

    ap.write(path, view, processes=1)

    np.testing.assert_array_equal(np.load(path), view)
