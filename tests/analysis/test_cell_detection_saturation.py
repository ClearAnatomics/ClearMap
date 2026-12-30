"""
With maxima_detection.saturation, a small group of saturated pixels is one cell, at its center. Without it, the background
correction makes the flat top of a saturated cell uneven, and the cell is found off its center, sometimes twice.
"""
import numpy as np
import pytest
from scipy import ndimage

import ClearMap.IO.IO as clearmap_io
import ClearMap.ParallelProcessing.Block as block
from ClearMap.Analysis.Measurements import maxima_detection as md
from ClearMap.ImageProcessing.Experts import Cells

ALL = (slice(None),) * 3
CENTER = (20, 15, 10)
SATURATION = 5000


def _image(centers=(CENTER,), radius=1.8, shape=(41, 31, 21)):
    """Saturated balls on a background with a slope and one level per plane, which the background correction removes"""
    grid = np.indices(shape)
    image = 100 + 5 * grid[0] + 40 * (grid[2] % 3)
    for center in centers:
        distance = np.sqrt(sum((g - c) ** 2 for g, c in zip(grid, center)))
        image = np.maximum(image, np.clip(9000 - 4000 * distance / radius, 0, SATURATION))
    return image.astype(np.uint16)


def _detect(image, slicing=ALL, valid=ALL, **maxima):
    parameter = dict(illumination_correction=None, background_correction=dict(shape=(10, 10), form='Disk', save=False),
                     equalization=None, dog_filter=None,
                     maxima_detection=dict(h_max=None, shape=5, threshold=0, valid=True, save=False) | maxima,
                     shape_detection=dict(threshold=500, save=False),
                     intensity_detection=dict(method='max', shape=3, measure=['source']))
    source = block.Block(source=clearmap_io.as_source(image), slicing=slicing, valid_slicing=valid)
    cells = Cells.detect_cells_block(source, parameter=parameter, n_threads=1)
    return cells[['x', 'y', 'z']].to_numpy().tolist()


@pytest.mark.parametrize('h_max', [None, 50])
def test_a_saturated_cell_is_found_once_at_its_center(h_max):
    image = _image()

    assert _detect(image, h_max=h_max) != [list(CENTER)]  # What the setting is for
    np.testing.assert_allclose(_detect(image, h_max=h_max, saturation=SATURATION), [CENTER], atol=0.5)


def test_an_image_without_saturated_pixels_gives_the_same_cells():
    image = _image()

    assert _detect(image, saturation=SATURATION + 1) == _detect(image)


def test_a_large_group_is_left_as_it_is():
    image = _image()
    size = int((image == SATURATION).sum())

    assert _detect(image, saturation=SATURATION, saturated_size_max=size - 1) == _detect(image)
    assert _detect(image, saturation=SATURATION, saturated_size_max=size) == [list(CENTER)]
    assert _detect(image, saturation=SATURATION, saturated_size_max=None) == [list(CENTER)]


def test_two_blocks_find_a_saturated_cell_once_wherever_their_border_is():
    image = _image()

    for border in range(14, 27):
        left = _detect(image, slicing=(slice(0, border + 8), *ALL[1:]), valid=(slice(0, border), *ALL[1:]),
                       saturation=SATURATION)
        start = border - 8
        right = _detect(image, slicing=(slice(start, None), *ALL[1:]), valid=(slice(8, None), *ALL[1:]),
                        saturation=SATURATION)
        assert left + right == [list(CENTER)], border


def test_two_blocks_find_a_cell_longer_than_half_their_overlap_once():
    image = _image()
    image[14:27, 15, 10] = SATURATION  # 13 pixels long, the blocks overlap by 8

    whole = _detect(image, saturation=SATURATION, saturated_size_max=60)
    assert len(whole) == 1
    for border in range(12, 30):
        left = _detect(image, slicing=(slice(0, border + 4), *ALL[1:]), valid=(slice(0, border), *ALL[1:]),
                       saturation=SATURATION, saturated_size_max=60)
        right = _detect(image, slicing=(slice(border - 4, None), *ALL[1:]), valid=(slice(4, None), *ALL[1:]),
                        saturation=SATURATION, saturated_size_max=60)
        assert left + right == whole, border


def test_saturated_pixels_beside_a_brighter_group_are_not_another_cell():
    source = np.zeros((15, 9, 9), dtype=np.uint16)
    source[4:7, 3:6, 3:6] = source[8, 4, 4] = 10
    image = np.where(source, 50, 0)
    image[5, 4, 4], image[8, 4, 4] = 60, 55

    maxima = md.find_maxima(md.flatten_saturated(image, source, 10), shape=5, threshold=1)

    np.testing.assert_array_equal(maxima > 0, ndimage.label(source)[0] == 1)


def test_the_groups_cut_by_the_array_and_the_input_are_left_as_they_are():
    source = np.zeros((9, 9, 9), dtype=np.uint16)
    source[0:2, 4, 4] = source[5:7, 4, 4] = 10
    image = np.random.default_rng(0).integers(1, 9, source.shape).astype(np.uint16)
    before = image.copy()

    flat = md.flatten_saturated(image, source, 10, cut_faces=[(0, 0)])

    np.testing.assert_array_equal(image, before)
    changed = np.zeros(source.shape, dtype=bool)
    changed[5:7, 4, 4] = True
    np.testing.assert_array_equal(flat[~changed], image[~changed])
    assert (flat[changed] == image[changed].max()).all()
    assert md.flatten_saturated(image, source, 11) is image
