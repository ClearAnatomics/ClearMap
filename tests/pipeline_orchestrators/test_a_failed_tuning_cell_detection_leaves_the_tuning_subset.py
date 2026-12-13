"""
A tuning cell detection switches the workspace to its tuning subset (debug). It switched back only once the detection
had started, so a tuning run which failed before (e.g. no tuning subset) left the workspace in debug, and the next
steps read the files of the tuning subset.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

from ClearMap.Utils.exceptions import MissingRequirementException
from ClearMap.pipeline_orchestrators.cell_map import CellDetector

CHANNEL = 'fos'


class FakeAsset:
    path = 'debug_cells_fos.npy'

    def delete(self, missing_ok=False):
        pass


class MissingAsset:
    path = Path('debug_stitched_fos.npy')
    is_expression = False

    def exists(self):
        return False


class FakeWorkspace:
    """In debug or not, without the stitched image"""
    debug = False

    def get(self, asset_type, channel, **kwargs):
        return MissingAsset()


class FakeCellDetector:
    """What run_cell_detection uses of a CellDetector, up to the check of the stitched image"""
    run_cell_detection = CellDetector.run_cell_detection
    _detect_cells = CellDetector._detect_cells

    def __init__(self):
        self.channel = CHANNEL
        self.workspace = FakeWorkspace()
        detection = {'background_correction': {'diameter': [7, 7]}, 'maxima_detection': {'shape': 5, 'h_max': None},
                     'shape_detection': {'threshold': 700}}
        self.config = {'detection': detection}
        block_processing = {'n_processes': 1, 'size_min': 10, 'size_max': 50, 'overlap': 5}
        performance = {'channels': {CHANNEL: {'detection': {'block_processing': block_processing}}}}
        self.cfg_coordinator = SimpleNamespace(get_config_view=lambda name: {'performance': performance})
        self.config_name = 'cell_map'

    def get(self, asset_type, channel, asset_sub_type=None, **kwargs):
        if asset_type == 'stitched':
            return MissingAsset()
        return FakeAsset()


def test_a_tuning_cell_detection_which_fails_before_detecting_leaves_the_workspace_out_of_debug():
    detector = FakeCellDetector()

    with pytest.raises(MissingRequirementException):
        detector.run_cell_detection(tuning=True)

    assert not detector.workspace.debug
