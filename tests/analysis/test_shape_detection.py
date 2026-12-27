"""
The shape detection seeds its watershed with the pixels of the seeds: the centers of the maxima found with an h-max
transform are fractional, and fall in the pixel their integer part gives.
"""
import numpy as np

import ClearMap.Analysis.Measurements.shape_detection as shape_detection


def test_integer_seeds_are_their_own_pixels():
    seeds = np.array([[1, 2, 3], [4, 5, 6]])

    np.testing.assert_array_equal(shape_detection.seed_pixels(seeds), seeds)


def test_fractional_seeds_are_truncated_to_their_pixel():
    pixels = shape_detection.seed_pixels(np.array([[4.0, 4.5, 4.99], [11.0, 0.2, 7.7]]))

    assert np.issubdtype(pixels.dtype, np.integer)
    np.testing.assert_array_equal(pixels, [[4, 4, 4], [11, 0, 7]])


def test_shapes_grow_from_fractional_seeds():
    image = np.full((15, 15, 15), 100, dtype=np.uint16)
    image[3:7, 3:7, 3:7] = 1000
    image[10:13, 10:13, 10:13] = 800
    seeds = np.array([[4.5, 4.5, 4.5], [11.0, 11.0, 11.0]])  # Centers of mass, as h_max gives them

    shapes, sizes = shape_detection.detect_shape(image, seeds, threshold=200, return_sizes=True)

    assert shapes[4, 4, 4] == 1 and shapes[11, 11, 11] == 2
    np.testing.assert_array_equal(sizes, [64, 27])


def test_a_seed_below_the_threshold_has_size_zero():
    image = np.full((15, 15, 15), 100, dtype=np.uint16)
    image[3:6, 3:6, 3:6] = 1000
    seeds = np.array([[4, 4, 4], [11, 11, 11]])  # The last one in the background

    shapes, sizes = shape_detection.detect_shape(image, seeds, threshold=200, return_sizes=True)

    np.testing.assert_array_equal(sizes, [27, 0])
    assert shapes.max() == 1
