"""
Stitching tiles cut from one volume with known offsets gives back those offsets: the rigid alignment finds the offsets
across the tiling axis and along z (its projection along the tiling axis cannot see the offset along it), the wobbly
alignment and placement the offset along the tiling axis, slice by slice. The calls and parameters are those of the
stitching orchestrator with the default config.
"""
import numpy as np
import pytest
from scipy import ndimage

from ClearMap.Alignment.Stitching import layout_graph_utils, stitching_rigid, stitching_wobbly
from ClearMap.ParallelProcessing import SharedMemoryArray

TILE_SHAPE = (100, 90, 60)  # x, y, z
OVERLAPS = (30, 30)
MARGIN = 20  # Around the tiles in the volume they are cut from, for their offsets
TRUE_OFFSETS = {(0, 0): (0, 0, 0), (1, 0): (5, -4, 2), (0, 1): (-3, 6, -1), (1, 1): (4, 3, 1)}  # x, y, z
MAX_PLACEMENT_ERROR = 2  # Pixels: the placement rounds and smooths the positions over the slices


def components_of_pairs(alignments, n_sources, source_to_index=None):
    """As get_connected_components, without a graph library: alignments with pre/post, or index pairs"""
    component_of = list(range(n_sources))

    def root(i):
        while component_of[i] != i:
            i = component_of[i]
        return i
    for alignment in alignments:
        if source_to_index is not None:
            pre, post = source_to_index[alignment.pre], source_to_index[alignment.post]
        else:
            pre, post = alignment
        component_of[root(pre)] = root(post)
    roots = sorted({root(i) for i in range(n_sources)})
    return np.array([roots.index(root(i)) for i in range(n_sources)]), len(roots)


def displacement_graph(alignments, n_sources, source_to_index):
    """As connect_sources, without a graph library: the neighbours of each source, with the displacement to them"""
    neighbours = {i: [] for i in range(n_sources)}
    for alignment in alignments:
        pre, post = source_to_index[alignment.pre], source_to_index[alignment.post]
        neighbours[pre].append((post, np.array(alignment.displacement)))
        neighbours[post].append((pre, -np.array(alignment.displacement)))
    return neighbours, None


def positions_along_the_graph(neighbours, fixed_source, source_to_index, n_sources, ndim, displacements):
    """As get_positions_from_tree, without a graph library: the positions reached from the fixed source"""
    start = source_to_index[fixed_source] if fixed_source is not None else 0
    positions = {start: np.zeros(ndim, int)}
    to_visit = [start]
    while to_visit:
        i = to_visit.pop()
        for j, displacement in neighbours[i]:
            if j not in positions:
                positions[j] = positions[i] + displacement
                to_visit.append(j)
    return np.array([positions.get(i, np.zeros(ndim, int)) for i in range(n_sources)])


class EdgeList:
    """As the graph of get_graph, without a graph library: vertices and edges, for graph_to_connected_components"""
    def __init__(self, n_vertices, directed=False):
        self.n_vertices = n_vertices
        self.edges = []

    def add_edge(self, i, j):
        self.edges.append((int(i), int(j)))


def components_of_edge_list(graph):
    return components_of_pairs(graph.edges, graph.n_vertices)


@pytest.fixture(autouse=True)
def graph_library_in_python(monkeypatch):
    monkeypatch.setattr(layout_graph_utils, 'get_graph', EdgeList)
    monkeypatch.setattr(layout_graph_utils, 'graph_to_connected_components', components_of_edge_list)
    monkeypatch.setattr(stitching_rigid, 'get_connected_components', components_of_pairs)
    monkeypatch.setattr(stitching_rigid, 'connect_sources', displacement_graph)
    monkeypatch.setattr(stitching_rigid, 'get_positions_from_tree', positions_along_the_graph)


@pytest.fixture
def tiles(tmp_path):
    """The expression of the tiles, and the origin of each tile in the volume they are cut from"""
    rng = np.random.default_rng(1)
    nx, ny, nz = TILE_SHAPE
    volume_shape = (2 * nx - OVERLAPS[0] + 2 * MARGIN, 2 * ny - OVERLAPS[1] + 2 * MARGIN, nz + 2 * MARGIN)
    volume = ndimage.gaussian_filter(rng.random(volume_shape) ** 8, sigma=2)  # Sparse blobs
    volume = (300 + 9000 * volume / volume.max()).astype(np.uint16)
    origins = {}
    for (ix, iy), (ox, oy, oz) in TRUE_OFFSETS.items():
        origin = np.array((MARGIN + ix * (nx - OVERLAPS[0]) + ox, MARGIN + iy * (ny - OVERLAPS[1]) + oy, MARGIN + oz))
        x0, y0, z0 = origin
        tile = volume[x0:x0 + nx, y0:y0 + ny, z0:z0 + nz]
        np.save(tmp_path / f'tile_{ix:02d}_{iy:02d}.npy', np.asfortranarray(tile))
        origins[(ix, iy)] = origin
    return str(tmp_path / 'tile_<X,2>_<Y,2>.npy'), origins


def stitch_rigid_then_wobbly(expression):
    """As StitchingProcessor.align_channel_rigid then stitch_channel_wobbly, with the default config"""
    layout = stitching_wobbly.WobblyLayout(expression=expression, tile_axes=('X', 'Y'), overlaps=list(OVERLAPS))
    stitching_rigid.align_layout_rigid_mip(layout, depth=[*OVERLAPS, None],
                                           max_shifts=[[-30, 30], [-30, 30], [-20, 20]], ranges=[None, None, None],
                                           background=(0, 100), clip=25000, processes=0)
    layout.place(method='optimization', min_quality=-np.inf, lower_to_origin=True)
    stitching_wobbly.align_layout(layout, axis_range=(None, None, 3), max_shifts=[[-30, 30], [-15, 15], [0, 0]],
                                  axis_mip=None,
                                  stack_validation_params=dict(method='foreground', valid_range=[200, None], size=None),
                                  prepare=dict(method='normalization', clip=None, normalize=True),
                                  slice_validation_params=dict(method='foreground', valid_range=[200, 20000],
                                                               size=1500),
                                  prepare_slice=None, find_shifts=dict(method='tracing', cutoff=3 * np.sqrt(2)),
                                  processes=0)
    stitching_wobbly.place_layout(layout, min_quality=-np.inf, method='optimization',
                                  smooth=dict(method='window', window='bartlett', window_length=100, binary=None),
                                  smooth_optimized=dict(method='window', window='bartlett', window_length=20,
                                                        binary=10),
                                  fix_isolated=False, lower_to_origin=True, processes=0)
    return layout


def test_the_tiles_are_placed_at_their_offsets_in_every_slice(tiles):
    try:
        SharedMemoryArray.zeros(1)
    except AttributeError:
        pytest.skip('SharedMemoryArray needs NumPy 1 here (the wobbly placement allocates its arrays with it)')
    expression, origins = tiles

    layout = stitch_rigid_then_wobbly(expression)

    sources = {tuple(source.tile_position): source for source in layout.sources}
    reference_positions = np.asarray(sources[(0, 0)].positions)
    errors = {}
    for tile, source in sources.items():
        expected = (origins[tile] - origins[(0, 0)])[:2]
        relative = np.asarray(source.positions)[:, :2] - reference_positions[:, :2]  # x, y in each slice
        errors[tile] = int(np.abs(relative - expected).max())
    assert max(errors.values()) <= MAX_PLACEMENT_ERROR, errors
