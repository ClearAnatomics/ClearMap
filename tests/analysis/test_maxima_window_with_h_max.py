"""
With an h-max transform (maxima_detection.h_max, #46), the window of the maxima detection compares the peaks of the
transform with each other only: the transform lowers each peak by h_max but not the slopes around it, so a dim cell
next to a brighter one is not lost under its slope, while of two peaks closer than the window only the higher is kept.
"""
import numpy as np
import pytest

from ClearMap.Analysis.Measurements import maxima_detection


def _blobs(shape, *blobs):
    grid = np.indices(shape).astype(float)
    return sum(amplitude * np.exp(-sum((g - c) ** 2 for g, c in zip(grid, center)) / (2 * sigma ** 2))
               for center, amplitude, sigma in blobs)


BRIGHT, DIM = (4, 4, 4), (12, 4, 4)


def _dim_cell_beside_a_brighter_slope():
    """A dim cell (peak 250) whose window holds a brighter cell's slope (about 240) but not its peak"""
    return _blobs((31, 9, 9), (BRIGHT, 739, 2), (DIM, 250, 1.5))


@pytest.mark.parametrize('dtype', [np.float32, np.uint16])
def test_h_max_keeps_a_dim_cell_whose_window_holds_a_brighter_slope(dtype):
    image = _dim_cell_beside_a_brighter_slope().astype(dtype)
    assert 235 < image[7, 4, 4] < 245  # The bright slope, in the dim cell's window, under the dim peak

    without = maxima_detection.find_maxima(image, h_max=None, shape=11, threshold=100)
    with_h_max = maxima_detection.find_maxima(image, h_max=20, shape=11, threshold=100)

    # h_max lowers the dim peak to about 230, under the slope: it is still a maximum
    assert without[DIM] and without[BRIGHT]
    assert with_h_max[DIM] and with_h_max[BRIGHT]


def test_h_max_window_still_keeps_only_the_higher_of_two_close_peaks():
    image = _blobs((21, 9, 9), ((7, 4, 4), 1000, 1), ((11, 4, 4), 600, 1))  # Both well above h_max, 4 apart

    assert not maxima_detection.find_maxima(image, h_max=20, shape=11, threshold=100)[11, 4, 4]
    assert maxima_detection.find_maxima(image, h_max=20, shape=11, threshold=100)[7, 4, 4]
    assert maxima_detection.find_maxima(image, h_max=20, shape=5, threshold=100)[11, 4, 4]  # Out of a smaller window


def test_the_peaks_are_regional_maxima_and_a_slope_is_not_one():
    image = _dim_cell_beside_a_brighter_slope()

    peaks = maxima_detection.local_max_of_peaks(image, shape=None)

    assert peaks[BRIGHT] and peaks[DIM]
    assert peaks.sum() == 2


def test_a_peak_on_the_border_of_the_block_is_a_peak():
    image = _blobs((9, 9, 9), ((0, 4, 4), 500, 1.5))

    assert maxima_detection.find_maxima(image, h_max=20, shape=5, threshold=100)[0, 4, 4]


def test_without_h_max_the_maxima_are_those_of_the_window_as_before():
    image = _dim_cell_beside_a_brighter_slope()

    np.testing.assert_array_equal(maxima_detection.find_maxima(image, h_max=None, shape=11, threshold=100),
                                  maxima_detection.local_max(image, shape=11) & (image >= 100))


def test_a_ledge_on_the_slope_of_a_brighter_cell_is_not_a_maximum():
    # A step on the slope of a bright cell: flat, but it touches higher pixels, so it is no peak
    profile = np.concatenate([np.linspace(1000, 640, 10), np.full(11, 600.), np.linspace(560, 0, 10)])
    image = np.broadcast_to(profile[:, None, None], (len(profile), 3, 3)).copy()
    assert maxima_detection.local_max(maxima_detection.h_max_transform(image, 20), shape=5)[15, 1, 1]  # Before

    maxima = maxima_detection.find_maxima(image, h_max=20, shape=5, threshold=100)

    assert maxima[0, 1, 1] and not maxima[10:21].any()
