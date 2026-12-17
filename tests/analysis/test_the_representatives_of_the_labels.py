"""
label_representatives gives one voxel per label (the first one, in C order), for the centers of the maxima of the
cell detection. It is called on the labels of a whole block: it should not need several copies of the block.
"""
import tracemalloc

import numpy as np
import pytest

from ClearMap.Analysis.Measurements import maxima_detection

LABELS_SHAPE = (60, 50, 40)
N_LABELLED_VOXELS = 300


def _labels(order='C'):
    rng = np.random.default_rng(0)
    labels = np.zeros(LABELS_SHAPE, dtype=np.int32, order=order)
    labels.flat[rng.choice(labels.size, N_LABELLED_VOXELS, replace=False)] = rng.integers(1, 120, N_LABELLED_VOXELS)
    return labels


def _first_voxel_of_each_label(labels, eliminate_zero_label):
    """The definition: the first index of each label in the flattened labels"""
    values, indices = np.unique(labels.ravel(), return_index=True)
    if eliminate_zero_label:
        indices = indices[values != 0]
    return np.unravel_index(indices, labels.shape)


@pytest.mark.parametrize('order', ['C', 'F'])
@pytest.mark.parametrize('eliminate_zero_label', [True, False])
def test_each_label_is_represented_by_its_first_voxel(order, eliminate_zero_label):
    labels = _labels(order)

    representatives = maxima_detection.label_representatives(labels, eliminate_zero_label=eliminate_zero_label)

    expected = _first_voxel_of_each_label(labels, eliminate_zero_label)
    for coordinates, expected_coordinates in zip(representatives, expected):
        np.testing.assert_array_equal(coordinates, expected_coordinates)


def test_finding_the_representatives_allocates_less_than_the_labels():
    labels = _labels()
    tracemalloc.start()
    try:
        maxima_detection.label_representatives(labels)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak < labels.nbytes  # Sorting all the voxels took 4.5 times their size
