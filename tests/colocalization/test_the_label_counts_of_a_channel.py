"""
A channel counts the voxels of its labels for the sizes of its blobs, the sizes inside a mask (the overlap rates) and
the overlaps with the labels of another channel. They are counted with count_voxels_by_label, a chunk of planes at a
time: one np.bincount of the whole flattened labels would copy them twice (the flattening, then int64).
"""
import numpy as np
import pandas as pd
import pytest

from ClearMap.Analysis.colocalization.colocalization_channel_mask_components import (
    ColocalizationChannelMaskComponents as Channel, bilabel_bincount)

COORDINATE_NAMES = ['x', 'y', 'z']
SHAPE = (30, 20, 10)


@pytest.fixture
def channel():
    """Three blobs, one of them not in the dataframe (its label is counted, its size is not reported)"""
    binary = np.zeros(SHAPE, dtype='uint8')
    binary[2:8, 2:8, 2:6] = 1
    binary[12:20, 3:9, 1:9] = 1
    binary[24:28, 12:18, 3:5] = 1
    points = pd.DataFrame([(24, 12, 3), (2, 2, 2)], columns=COORDINATE_NAMES)
    return Channel(binary, points, coord_names=COORDINATE_NAMES)


def test_the_sizes_are_the_voxel_counts_of_the_labels_in_the_order_of_the_dataframe(channel):
    labels = channel.labels()

    expected = np.bincount(labels.flatten())[channel.index_label_correspondence]
    np.testing.assert_array_equal(channel.sizes, expected)
    assert list(channel.sizes) == [4 * 6 * 2, 6 * 6 * 4]


@pytest.mark.parametrize('mask_values', [(0, 1), (0, 3)], ids=['mask of 0 and 1', 'mask of 0 and 3'])
def test_the_masked_sizes_are_the_voxel_counts_of_the_masked_labels(channel, mask_values):
    mask = np.where(np.indices(SHAPE)[2] < 4, *mask_values[::-1]).astype('uint8')
    labels = channel.labels()

    masked_sizes = channel.masked_sizes(mask)

    expected = np.bincount((mask * labels).flatten(), minlength=channel.sizes.size + 1)
    np.testing.assert_array_equal(masked_sizes, expected[channel.index_label_correspondence])


def test_the_overlaps_of_two_labellings_are_the_counts_of_their_pairs():
    rng = np.random.default_rng(0)
    labels_1 = rng.integers(0, 6, SHAPE)
    labels_2 = rng.integers(0, 4, SHAPE)

    counts = bilabel_bincount(labels_1, labels_2)

    expected = np.zeros((6, 4), dtype=np.int64)
    np.add.at(expected, (labels_1.ravel(), labels_2.ravel()), 1)
    np.testing.assert_array_equal(counts, expected)
