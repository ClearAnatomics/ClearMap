"""
find_size counts the voxels of each label of the shapes of the cell detection, in a whole block: it should not need
copies of the block for that.
"""
import tracemalloc

import numpy as np
import pytest
import scipy.ndimage

from ClearMap.Analysis.Measurements import shape_detection

SHAPES_SHAPE = (60, 50, 40)
N_SHAPES = 120


def _shapes():
    rng = np.random.default_rng(0)
    return rng.integers(0, N_SHAPES + 1, SHAPES_SHAPE).astype(np.int32)


def test_the_size_of_a_shape_is_its_number_of_voxels():
    shapes = _shapes()

    sizes = shape_detection.find_size(shapes, max_label=N_SHAPES)

    expected = scipy.ndimage.sum(np.ones(shapes.shape), labels=shapes, index=np.arange(1, N_SHAPES + 1))
    np.testing.assert_array_equal(sizes, expected)
    assert sizes.dtype == np.int64  # Counts, not measures: a physical volume is computed from them later


def test_the_labels_of_a_1d_array_are_counted_too():
    shapes = _shapes()

    sizes = shape_detection.find_size(shapes.ravel(), max_label=N_SHAPES)

    np.testing.assert_array_equal(sizes, shape_detection.find_size(shapes, max_label=N_SHAPES))


def test_the_sizes_of_the_labels_up_to_max_label_only_are_given():
    sizes = shape_detection.find_size(_shapes(), max_label=10)

    assert len(sizes) == 10


def test_counting_the_sizes_allocates_a_chunk_not_a_copy_of_the_shapes(monkeypatch):
    # raising=False: a misspelt name keeps the default chunk, all of these shapes, and fails the test
    monkeypatch.setattr(shape_detection, 'LABEL_COUNTING_CHUNK_VOXELS', 2 * 50 * 40, raising=False)  # Two planes
    shapes = _shapes()
    tracemalloc.start()
    try:
        shape_detection.find_size(shapes, max_label=N_SHAPES)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak < shapes.nbytes / 4  # scipy.ndimage.sum of ones would take 4.25 times the shapes, one np.bincount 2


@pytest.mark.parametrize('chunk_voxels', [1, 7 * 50 * 40, 10 ** 9])  # max_label + 1 voxels, several planes, all
@pytest.mark.parametrize('order', ['C', 'F'])
def test_the_voxels_of_each_label_are_counted_whatever_the_chunks(monkeypatch, chunk_voxels, order):
    monkeypatch.setattr(shape_detection, 'LABEL_COUNTING_CHUNK_VOXELS', chunk_voxels)
    shapes = np.asarray(_shapes(), order=order)

    counts = shape_detection.count_voxels_by_label(shapes, max_label=N_SHAPES - 20)  # The labels above are ignored

    np.testing.assert_array_equal(counts, np.bincount(shapes.ravel(), minlength=N_SHAPES + 1)[:N_SHAPES - 19])


def test_a_chunk_counts_at_least_as_many_voxels_as_there_are_labels(monkeypatch):
    """Each np.bincount makes max_label + 1 counts: with more labels than voxels in a chunk, that would cost the most"""
    monkeypatch.setattr(shape_detection, 'LABEL_COUNTING_CHUNK_VOXELS', 1)  # One plane per chunk, if the labels allow
    counted_voxels = []
    real_bincount = np.bincount

    def recording_bincount(labels, *args, **kwargs):
        counted_voxels.append(labels.size)
        return real_bincount(labels, *args, **kwargs)
    monkeypatch.setattr(np, 'bincount', recording_bincount)
    many_labels = 50 * 40 * 25  # 25 planes of the shapes

    shape_detection.count_voxels_by_label(_shapes(), max_label=many_labels)

    assert min(counted_voxels[:-1]) >= many_labels + 1  # The last chunk holds what is left
