"""
The cell detection of a sample uses the saturation settings of its config, and none for a config older than them.
"""
from types import SimpleNamespace

import pytest

from ClearMap.pipeline_orchestrators import cell_map


@pytest.mark.parametrize('settings, expected', [
    ({'saturation': 65535, 'saturated_size_max': 50}, (65535, 50)),
    ({'saturation': 65535, 'saturated_size_max': None}, (65535, None)),
    ({}, (None, 30)),
])
def test_the_settings_of_the_config_are_those_of_the_detection(monkeypatch, settings, expected):
    detection = {'background_correction': {'diameter': [7, 7]}, 'shape_detection': {'threshold': 700},
                 'maxima_detection': {'shape': 5, 'h_max': None, **settings}}
    blocks = {'n_processes': 1, 'size_min': 18, 'size_max': 24, 'overlap': 12}
    config = {'performance': {'channels': {'fos': {'detection': {'block_processing': blocks}}}}}
    asset = SimpleNamespace(path='cells.npy', shape=lambda: (30, 30, 30), delete=lambda missing_ok: None)
    detector = SimpleNamespace(channel='fos', config={'detection': detection}, config_name='cell_map',
                               cfg_coordinator=SimpleNamespace(get_config_view=lambda name: config),
                               get=lambda *args, **kwargs: asset, get_path=lambda *args, **kwargs: 'stitched.npy',
                               _get_n_blocks=lambda n: 1, prepare_watcher_for_substep=lambda *args: None,
                               cell_detection_re=None, cancel_token=None, update_watcher_main_progress=lambda: None)
    used = {}
    monkeypatch.setattr(cell_map.cell_detection, 'detect_cells', lambda *args, **kwargs: used.update(kwargs))

    cell_map.CellDetector._detect_cells.__wrapped__(detector, tuning=False, save_maxima=False, save_shape=False,
                                                    save_as_binary_mask=False)

    maxima = used['cell_detection_parameter']['maxima_detection']
    assert (maxima['saturation'], maxima['saturated_size_max']) == expected
