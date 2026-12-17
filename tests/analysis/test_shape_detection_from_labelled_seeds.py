"""
detect_shape takes its seeds as centers, or as an image of their labels (seeds_as_labels). The labels were handed to
the watershed as the Source opened on them, which scikit-image takes for a number of seeds to place: it failed.
"""
import numpy as np

from ClearMap.Analysis.Measurements import shape_detection

CELL_LEVEL = 1000
BACKGROUND_LEVEL = 100
THRESHOLD = 500
CELL_CENTERS = np.array([[5, 5, 4], [14, 14, 4], [5, 14, 4]])


def _image_with_cells():
    image = np.full((20, 20, 9), BACKGROUND_LEVEL, dtype=np.uint16)
    for x, y, z in CELL_CENTERS:
        image[x - 2:x + 3, y - 2:y + 3, z - 2:z + 3] = CELL_LEVEL
    return image


def test_labelled_seeds_give_the_shapes_of_their_centers():
    image = _image_with_cells()
    labels = shape_detection.labeled_pixels_from_centers(CELL_CENTERS, np.arange(1, len(CELL_CENTERS) + 1), image.shape)

    from_labels = shape_detection.detect_shape(image, labels, threshold=THRESHOLD, seeds_as_labels=True)

    np.testing.assert_array_equal(from_labels, shape_detection.detect_shape(image, CELL_CENTERS, threshold=THRESHOLD))
