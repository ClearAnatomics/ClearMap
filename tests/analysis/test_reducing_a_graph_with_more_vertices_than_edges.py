"""
reduce_graph accumulates each chain twice: its edges (edge properties) and its vertices (vertex properties). Both
looked up the end vertices of the chain's edges, to orient the edge geometry, with the ids they were given: the
vertices of a chain were looked up as edges. A graph with more vertices than edges (a forest, e.g. a cleaned graph with
many pieces) failed with "IndexError: index 69020106 is out of bounds for axis 0 with size 69003893" (#P0021).
"""
from types import SimpleNamespace

import numpy as np

from ClearMap.Analysis.graphs.graph_processing import PropertyAggregator

# Two separate chains, 0-1-2 and 3-4-5: 6 vertices, 4 edges
EDGE_CONNECTIVITY = np.array([[0, 1], [1, 2], [3, 4], [4, 5]])


def graph_without_properties():
    return SimpleNamespace(edge_properties=[], vertex_properties=[], edge_geometry_property_names=[],
                           edge_connectivity=lambda: EDGE_CONNECTIVITY)


def test_the_vertices_of_a_chain_are_accumulated_whatever_their_ids():
    vertex_aggregator = PropertyAggregator(graph_without_properties(), {}, kind='vertex')

    vertex_aggregator.accumulate([3, 4, 5])  # Vertices 4 and 5: no edge has these ids

    assert [list(chain) for chain in vertex_aggregator.chain_indices] == [[3, 4, 5]]


def test_the_edges_of_a_chain_keep_their_directions_for_the_edge_geometry():
    edge_aggregator = PropertyAggregator(graph_without_properties(), {}, kind='edge')

    edge_aggregator.accumulate([2, 3])  # 3->4 then 4->5: no flip

    assert [list(directions) for directions in edge_aggregator.chain_edges_direction] == [[False, False, False]]
