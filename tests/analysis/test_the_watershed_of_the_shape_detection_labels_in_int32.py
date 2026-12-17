"""
scikit-image < 0.21 cast the markers of its watershed to int32. From 0.21 the labels keep the dtype of the markers, and
the seeds of the shape detection were int64 (``np.arange``): every array of the watershed which holds labels was twice
as big, and the peak memory of a block of the cell detection about 1.45 times higher (#P0033). The seeds are int32,
whatever scikit-image does with them; the shapes found are the same.
"""
import numpy as np
import pytest
import skimage.segmentation

from ClearMap.Analysis.Measurements import shape_detection

CELL_LEVEL = 1000
BACKGROUND_LEVEL = 100
THRESHOLD = 500
CELL_CENTERS = np.array([[5, 5, 4], [14, 14, 4], [5, 14, 4]])


def _image_with_cells():
    image = np.full((20, 20, 9), BACKGROUND_LEVEL, dtype=np.uint16)
    for x, y, z in CELL_CENTERS:
        image[x - 2:x + 3, y - 2:y + 3, z - 2:z + 3] = CELL_LEVEL
        image[x, y, z] = CELL_LEVEL + 50  # The maximum at the center
    return image


@pytest.fixture()
def markers_of_the_watershed(monkeypatch):
    """The markers each watershed call received (detect_shape asks skimage.morphology first, older versions have it)"""
    received = []

    def recording_watershed(image, markers, *args, real_watershed=skimage.segmentation.watershed, **kwargs):
        received.append(np.asarray(markers))
        return real_watershed(image, markers, *args, **kwargs)
    monkeypatch.setattr(skimage.segmentation, 'watershed', recording_watershed)
    monkeypatch.delattr(skimage.morphology, 'watershed', raising=False)
    return received


def test_the_watershed_receives_int32_markers(markers_of_the_watershed):
    shape_detection.detect_shape(_image_with_cells(), CELL_CENTERS, threshold=THRESHOLD)

    assert [markers.dtype for markers in markers_of_the_watershed] == [np.int32]


def test_the_watershed_receives_int32_markers_for_labelled_seeds(markers_of_the_watershed):
    seeds = shape_detection.labeled_pixels_from_centers(CELL_CENTERS, np.arange(1, 4, dtype=np.int64), (20, 20, 9))

    shape_detection.detect_shape(_image_with_cells(), seeds, threshold=THRESHOLD, seeds_as_labels=True)

    assert [markers.dtype for markers in markers_of_the_watershed] == [np.int32]


def test_the_shapes_are_those_of_a_watershed_with_int64_seeds():
    image = _image_with_cells()
    int64_seeds = shape_detection.labeled_pixels_from_centers(CELL_CENTERS, np.arange(1, 4, dtype=np.int64),
                                                              image.shape)
    expected = skimage.segmentation.watershed(-image, int64_seeds, mask=image > THRESHOLD, watershed_line=True)

    shapes, sizes = shape_detection.detect_shape(image, CELL_CENTERS, threshold=THRESHOLD, return_sizes=True)

    np.testing.assert_array_equal(shapes, expected)
    assert list(sizes) == [125, 125, 125]  # The 5 x 5 x 5 cells, each its own shape
