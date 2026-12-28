"""
Without cell shapes (shape_detection=None, or a corrupted block), the intensity of a cell is measured in a ball around
its center, of radius intensity_detection["shape"].
"""
import numpy as np
import pytest

import ClearMap.IO.IO as clearmap_io
import ClearMap.ParallelProcessing.Block as block
from ClearMap.ImageProcessing.Experts import Cells
from ClearMap.Utils.exceptions import ClearMapValueError

ALL = (slice(None),) * 3
CENTERS = [[5, 5, 5], [15, 14, 6]]


def _detect_cells(image, slicing=ALL, **parameter):
    parameter = {**dict(illumination_correction=None, background_correction=None, equalization=None, dog_filter=None,
                        maxima_detection=dict(h_max=None, shape=5, threshold=200, valid=True, save=False),
                        shape_detection=None,
                        intensity_detection=dict(method='max', shape=3, measure=['source'])), **parameter}
    source = block.Block(source=clearmap_io.as_source(image), slicing=slicing, valid_slicing=ALL)
    return Cells.detect_cells_block(source, parameter=parameter, n_threads=1)


def _two_cells(order='C'):
    image = np.full((21, 20, 12), 100, dtype=np.uint16, order=order)
    for center, level in zip(CENTERS, (1000, 800)):
        image[tuple(center)] = level
    return image


def test_the_intensity_of_the_cells_is_measured_without_shapes():
    cells = _detect_cells(_two_cells()).sort_values('x')

    np.testing.assert_array_equal(cells[['x', 'y', 'z']].to_numpy(), CENTERS)
    np.testing.assert_array_equal(cells['source'].to_numpy(), [1000, 800])


def test_the_intensity_is_measured_in_a_ball_of_the_given_radius():
    cells = _detect_cells(_two_cells(), intensity_detection=dict(method='mean', shape=(2, 2, 2), measure=['source']))

    n_pixels = 33  # In a ball of radius 2
    np.testing.assert_allclose(np.sort(cells['source']), [100 + 700 / n_pixels, 100 + 900 / n_pixels])


@pytest.mark.parametrize('options, n_pixels', [
    (dict(shape=None), 123),  # Default radius 3
    (dict(shape=0), 1),
    (dict(shape=2, save=None), 33),
])
def test_intensity_options_without_shapes(options, n_pixels):
    cells = _detect_cells(_two_cells(), intensity_detection=dict(method='mean', measure=['source'], **options))
    np.testing.assert_allclose(np.sort(cells['source']), [100 + 700 / n_pixels, 100 + 900 / n_pixels])


@pytest.mark.parametrize('order', ['C', 'F'])
@pytest.mark.parametrize('slicing', [(slice(None), slice(None), slice(2, 10)), (slice(2, 19), slice(1, 18), slice(2, 10))])
def test_the_intensity_is_measured_in_a_block_of_a_larger_image(order, slicing):
    cells = _detect_cells(_two_cells(order), slicing=slicing).sort_values('x')

    np.testing.assert_array_equal(cells[['x', 'y', 'z']].to_numpy(), CENTERS)
    np.testing.assert_array_equal(cells['source'].to_numpy(), [1000, 800])


@pytest.mark.parametrize('h_max', [None, 50])
def test_a_block_without_cells_gives_an_empty_table(h_max):
    cells = _detect_cells(np.full((21, 20, 12), 100, dtype=np.uint16),
                          maxima_detection=dict(h_max=h_max, shape=5, threshold=200, valid=True, save=False))

    assert list(cells.columns) == ['x', 'y', 'z', 'source']
    assert len(cells) == 0


def test_a_corrupted_block_gives_an_empty_table(monkeypatch):
    def refuse(*args, **kwargs):
        raise ClearMapValueError('An uint array with 0 values will lead to inconsistent results, '
                                 'consider a histogram transform or dtype conversion.')
    monkeypatch.setattr(Cells.sd, 'detect_shape', refuse)

    with pytest.warns(UserWarning, match='corrupted data'):
        cells = _detect_cells(_two_cells(), shape_detection=dict(threshold=200, save=False))

    assert set(cells.columns) == {'x', 'y', 'z', 'size', 'source'}
    assert len(cells) == 0
