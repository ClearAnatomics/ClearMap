"""
The maxima threshold of the config (detection.maxima_detection.threshold) is the one of the cell detection. Without it
(null, or a config made before the setting existed), the detection keeps its own default.
"""
import pytest

from ClearMap.ImageProcessing.Experts import Cells as cell_detection

from .test_a_crashed_cell_detection_is_not_a_cancel import FakeCellDetector

DEFAULT = cell_detection.default_cell_detection_parameter['maxima_detection']['threshold']


@pytest.mark.parametrize('settings, expected', [({'threshold': 600}, 600), ({'threshold': 0}, 0),
                                                ({'threshold': None}, DEFAULT), ({}, DEFAULT)])
def test_the_maxima_threshold_of_the_config_is_the_one_of_the_detection(monkeypatch, settings, expected):
    parameters = []

    def detect_cells(*args, cell_detection_parameter, **kwargs):
        parameters.append(cell_detection_parameter)
    monkeypatch.setattr(cell_detection, 'detect_cells', detect_cells)
    detector = FakeCellDetector()
    detector.config['detection']['maxima_detection'].update(settings)

    detector._detect_cells(tuning=False, save_maxima=False, save_shape=False, save_as_binary_mask=False)

    assert parameters[0]['maxima_detection']['threshold'] == expected
    assert parameters[0]['shape_detection']['threshold'] == 700  # Its own setting
