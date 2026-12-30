"""
The progress of the cell detection has at least one step, also for a sample thinner than the overlap of the blocks.
"""
from types import SimpleNamespace

from ClearMap.pipeline_orchestrators.cell_map import CellDetector


def test_the_number_of_blocks_is_at_least_one():
    blocks = {'size_min': 18, 'size_max': 24, 'overlap': 12}
    config = {'performance': {'channels': {'cfos': {'detection': {'block_processing': blocks}}}}}
    detector = SimpleNamespace(cfg_coordinator=SimpleNamespace(get_config_view=lambda name: config),
                               config_name='cell_map', channel='cfos')

    assert [CellDetector._get_n_blocks(detector, n) for n in (1, 12, 24, 36)] == [1, 1, 1, 2]
