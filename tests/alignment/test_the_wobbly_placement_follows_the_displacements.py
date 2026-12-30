"""
The wobbly placement places the tiles of each slice by the displacements the wobbly alignment measured between them.
Without them, every slice keeps its rigid position: the shift along the tiling axis, which the projection of the rigid
alignment cannot see, and the drift from slice to slice are lost.
"""
import numpy as np
import pytest

from ClearMap.Alignment.Stitching import stitching_rigid, stitching_wobbly
from ClearMap.Alignment.Stitching.stitching_wobbly import WobblyAlignment

RIGID_POSITIONS = np.array([[0, 0], [69, -4], [-2, 60]])  # What the rigid alignment placed: x, y of 3 tiles
PAIRS = np.array([[0, 1], [0, 2]])  # Tile 0 with its neighbours along x (1) and along y (2)
MEASURED_DISPLACEMENTS = np.array([[75, -4], [-3, 66]])


def components_of_pairs(alignment_pairs, n_sources, source_to_index=None):
    """The connected components of the tiles linked by pairs, as get_connected_components (without a graph library)"""
    component_of = list(range(n_sources))

    def root(i):
        while component_of[i] != i:
            i = component_of[i]
        return i
    for pre, post in alignment_pairs:
        component_of[root(pre)] = root(post)
    roots = sorted({root(i) for i in range(n_sources)})
    return np.array([roots.index(root(i)) for i in range(n_sources)]), len(roots)


@pytest.fixture(autouse=True)
def graph_library_in_python(monkeypatch):
    monkeypatch.setattr(stitching_rigid, 'get_connected_components', components_of_pairs)


def test_a_slice_is_placed_by_the_displacements_of_its_pairs():
    positions, components = stitching_wobbly._place_slice(MEASURED_DISPLACEMENTS,
                                                          qualities=np.array([1., 1.]),
                                                          status=np.full(2, WobblyAlignment.ALIGNED),
                                                          positions=RIGID_POSITIONS, alignment_pairs=PAIRS,
                                                          min_quality=-np.inf)

    assert positions.tolist() == [[0, 0], [75, -4], [-3, 66]]


def test_each_component_holds_the_displacements_of_its_pairs():
    pairs = np.array([[0, 1], [2, 3]])  # Two components
    displacements = np.array([[75, -4], [70, 2]])

    _, component_pairs, component_displacements = stitching_wobbly._connected_components(
        np.zeros((4, 2)), pairs, displacements)

    assert [[p.tolist() for p in c] for c in component_pairs] == [[[0, 1]], [[2, 3]]]
    assert [[d.tolist() for d in c] for c in component_displacements] == [[[75, -4]], [[70, 2]]]
