"""
When the process pool of the cell detection breaks, the detection was either canceled (the Abort button) or crashed
(a worker died, e.g. killed for lack of memory). Both printed "Cell detection canceled" and returned without error, so
the steps after it ran without the cells (the same pattern as #P0016 in the stitching). A crash now raises an error
naming the step; a cancel stays a cancel.
"""
from concurrent.futures.process import BrokenProcessPool
from types import SimpleNamespace

import pytest

from ClearMap.ImageProcessing.Experts import Cells as cell_detection
from ClearMap.Utils.exceptions import WorkerProcessDiedError
from ClearMap.Utils.utilities import CancelToken
from ClearMap.pipeline_orchestrators.cell_map import CellDetector
from ClearMap.pipeline_orchestrators.generic_orchestrators import PipelineOrchestrator

CHANNEL = 'fos'


class FakeAsset:
    path = 'cells.npy'

    def exists(self):
        return True

    def delete(self, missing_ok=False):
        pass

    def shape(self):
        return 100, 100, 100


class FakeWorkspace:
    """Its stitched image exists"""
    debug = False

    def get(self, asset_type, channel, **kwargs):
        return FakeAsset()


class FakeCellDetector:
    """What run_cell_detection uses of a CellDetector"""
    run_cell_detection = CellDetector.run_cell_detection
    _detect_cells = CellDetector._detect_cells
    stopped = PipelineOrchestrator.stopped
    _stop_after_broken_pool = PipelineOrchestrator._stop_after_broken_pool
    cell_detection_re = 'Processing block'

    def __init__(self):
        self.channel = CHANNEL
        self.cancel_token = CancelToken()
        self.workspace = FakeWorkspace()
        detection = {'background_correction': {'diameter': [7, 7]}, 'maxima_detection': {'shape': 5, 'h_max': None},
                     'shape_detection': {'threshold': 700}}
        self.config = {'detection': detection}
        block_processing = {'n_processes': 1, 'size_min': 10, 'size_max': 50, 'overlap': 5}
        performance = {'channels': {CHANNEL: {'detection': {'block_processing': block_processing}}}}
        self.cfg_coordinator = SimpleNamespace(get_config_view=lambda name: {'performance': performance})
        self.config_name = 'cell_map'

    def get(self, *args, **kwargs):
        return FakeAsset()

    def get_path(self, *args, **kwargs):
        return 'stitched.npy'

    def _get_n_blocks(self, dim_size):
        return 2

    def prepare_watcher_for_substep(self, *args, **kwargs):
        pass

    def update_watcher_main_progress(self):
        pass


def break_the_pool(monkeypatch, *, aborted_detector=None):
    """The detection's pool breaks; with a detector, the Abort button was pressed first"""
    def broken_pool(*args, **kwargs):
        if aborted_detector is not None:
            aborted_detector.stopped = True
        raise BrokenProcessPool('A process in the process pool was terminated abruptly')
    monkeypatch.setattr(cell_detection, 'detect_cells', broken_pool)


def test_a_cell_detection_whose_worker_died_raises_an_error_naming_it(monkeypatch):
    detector = FakeCellDetector()
    break_the_pool(monkeypatch)

    with pytest.raises(WorkerProcessDiedError, match=f'The cell detection of channel "{CHANNEL}" stopped: one of its '
                                                     f'worker processes died'):
        detector.run_cell_detection()


def test_a_cell_detection_canceled_with_the_abort_button_returns_without_error(monkeypatch, capsys):
    detector = FakeCellDetector()
    break_the_pool(monkeypatch, aborted_detector=detector)

    detector.run_cell_detection()

    assert f'Cell detection of channel "{CHANNEL}" canceled' in capsys.readouterr().out
