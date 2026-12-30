"""
The cell detection of a block keeps the cells centered in its valid region, but the cells centered in the overlap
with its neighbours (the halo) still seed the shape detection: a cell at the border of the valid region stops where
its neighbour starts, as when the whole image is one block, instead of flooding the neighbour's territory.
"""
import numpy as np
import pytest

import ClearMap.IO.IO as clearmap_io
import ClearMap.ParallelProcessing.Block as block
from ClearMap.ImageProcessing.Experts import Cells

ALL = (slice(None),) * 3
A, B = (10, 7, 7), (17, 7, 7)  # Two touching cells along x
VALID_A_ONLY = (slice(0, 14), slice(None), slice(None))  # The valid region ends between them: B is in the halo


def _image():
    grid = np.indices((30, 15, 15)).astype(float)
    def blob(center):
        return 1000 * np.exp(-sum((g - c) ** 2 for g, c in zip(grid, center)) / (2 * 2.5 ** 2))
    return (100 + blob(A) + blob(B)).astype(np.uint16)


def _detect(valid_slicing, shape_detection=True, *, binary=False, save=False):
    parameter = dict(illumination_correction=None, background_correction=None, equalization=None, dog_filter=None,
                     maxima_detection=dict(h_max=None, shape=5, threshold=200, valid=True, save=False),
                     shape_detection=dict(threshold=200, save=save, as_binary_mask=binary,
                                          watershed_line=not binary) if shape_detection else None,
                     intensity_detection=dict(method='sum', shape=3, measure=['source']) if shape_detection else None)
    source = block.Block(source=clearmap_io.as_source(_image()), slicing=ALL, valid_slicing=valid_slicing)
    return Cells.detect_cells_block(source, parameter=parameter, n_threads=1).sort_values('x')


def test_a_cell_beside_a_halo_cell_has_the_shape_it_has_in_one_block():
    whole = _detect(ALL)
    assert whole[['x', 'y', 'z']].to_numpy().tolist() == [list(A), list(B)]

    border = _detect(VALID_A_ONLY)

    assert border[['x', 'y', 'z']].to_numpy().tolist() == [list(A)]  # B belongs to the neighbouring block
    assert border['size'].iloc[0] == whole['size'].iloc[0]
    assert border['source'].iloc[0] == pytest.approx(whole['source'].iloc[0])


def test_the_halo_cells_are_dropped_without_shape_detection():
    border = _detect(VALID_A_ONLY, shape_detection=False)

    assert border[['x', 'y', 'z']].to_numpy().tolist() == [list(A)]


def test_a_flat_topped_cell_is_found_at_its_center_and_by_one_block_only():
    center = (10, 7, 7)
    image = np.full((30, 15, 15), 100, dtype=np.uint16)
    image[sum((g - c) ** 2 for g, c in zip(np.indices(image.shape), center)) <= 4 ** 2] = 1000  # e.g. saturated
    parameter = dict(illumination_correction=None, background_correction=None, equalization=None, dog_filter=None,
                     maxima_detection=dict(h_max=None, shape=5, threshold=200, valid=True, save=False),
                     shape_detection=dict(threshold=200, save=False), intensity_detection=None)

    def detect(valid_x):
        source = block.Block(source=clearmap_io.as_source(image), slicing=ALL,
                             valid_slicing=(valid_x, slice(None), slice(None)))
        return Cells.detect_cells_block(source, parameter=parameter, n_threads=1)[['x', 'y', 'z']].to_numpy().tolist()

    assert detect(slice(None)) == [list(center)]
    for border in range(6, 15):  # Two blocks whose valid regions meet anywhere in the cell
        assert detect(slice(0, border)) + detect(slice(border, None)) == [list(center)]


def test_the_blocks_can_share_their_parameter():
    parameter = dict(illumination_correction=None, background_correction=None, equalization=None, dog_filter=None,
                     maxima_detection=dict(h_max=None, shape=5, threshold=200, valid=True, save=False),
                     shape_detection=dict(threshold=200, save=False), intensity_detection=None)
    source = block.Block(source=clearmap_io.as_source(_image()), slicing=ALL, valid_slicing=VALID_A_ONLY)

    # As without subprocess (processes=0): the second block used to keep its halo cells
    for _ in range(2):
        cells = Cells.detect_cells_block(source, parameter=parameter, n_threads=1)
        assert cells[['x', 'y', 'z']].to_numpy().tolist() == [list(A)]


@pytest.mark.parametrize('with_shapes', [False, True])
@pytest.mark.parametrize('start, stop', [(50, 111), (60, 131), (0, 168)])
def test_wide_plateau_has_one_center_across_cropped_blocks(start, stop, with_shapes):
    image = np.zeros((168, 15, 15), dtype=np.uint16)
    image[start:stop, 7, 7] = 1000
    parameter = dict(illumination_correction=None, background_correction=None, equalization=None, dog_filter=None,
                     maxima_detection=dict(h_max=None, shape=5, threshold=200, valid=True, save=False),
                     shape_detection=dict(threshold=200, save=False) if with_shapes else None,
                     intensity_detection=None)

    def detect(crop, valid):
        source = block.Block(source=clearmap_io.as_source(image), slicing=(crop, *ALL[1:]),
                             valid_slicing=(valid, *ALL[1:]))
        return Cells.detect_cells_block(source, parameter=parameter, n_threads=1)[['x', 'y', 'z']].values.tolist()

    whole = detect(slice(None), slice(None))
    assert whole == [[(start + stop - 1) // 2, 7, 7]]
    left = detect(slice(0, 100), slice(0, 84))
    right = detect(slice(68, 168), slice(16, 100))
    assert left + right == whole


@pytest.mark.parametrize('valid_slicing, center', [(VALID_A_ONLY, A), ((slice(14, None), *ALL[1:]), B)])
def test_binary_mask_preserves_each_cells_intensity(valid_slicing, center):
    whole = _detect(ALL)
    border = _detect(valid_slicing, binary=True)
    assert border['x'].tolist() == [center[0]]
    assert border['source'].iloc[0] == pytest.approx(whole.loc[whole.x == center[0], 'source'].iloc[0])


def test_binary_mask_saves_foreground_without_label_ids(tmp_path):
    path = tmp_path / 'mask.npy'
    np.save(path, np.zeros(_image().shape, dtype=np.uint16))
    cells = _detect(ALL, binary=True, save=str(path))
    mask = np.load(path)
    assert mask[A] == mask[B] == 1
    whole = _detect(ALL)
    assert set(np.unique(mask)) == {0, 1}
    assert mask.sum() == whole['size'].sum()
    np.testing.assert_array_equal(cells['size'], whole['size'])
