"""
The optional compound widgets of the cell map tab (a check box and its spin boxes, e.g. the relative cut): unticking
the check box reads as the disabled value, None, from the callbacks that write the config.
"""
import os
import types

import pytest

pytest.importorskip('PyQt5')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt5 import uic
from PyQt5.QtWidgets import QApplication, QFrame, QWidget

from ClearMap.gui import widget_monkeypatch_callbacks as callbacks

UI_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'ClearMap', 'gui', 'creator')


@pytest.fixture(scope='module')
def tab():
    app = QApplication.instance() or QApplication([])
    widget = uic.loadUi(os.path.join(UI_DIR, 'cell_map_tab.ui'), QWidget())
    for frame in widget.findChildren(QFrame):  # As ClearMap.gui.run_gui patches the compound widgets
        if frame.objectName().lower().endswith('let'):
            for name, function in dict(controlsEnabled=callbacks.controls_enabled, getCheckBox=callbacks.get_check_box,
                                       enableControls=callbacks.enable_controls,
                                       disableControls=callbacks.disable_controls, getValue=callbacks.get_value,
                                       setValue=callbacks.set_value,
                                       valueChangedConnect=callbacks.connect_value_changed).items():
                setattr(frame, name, types.MethodType(function, frame))
    yield widget
    del app


@pytest.mark.parametrize('name, value', [('relativeCutSinglet', 0.4),
                                         ('relativeCutSigmaTriplet', [0.5, 0.5, 0.2]),
                                         ('cellFilterThresholdIntensityDoublet', [100, 2000])])
def test_unticking_reads_as_none_in_the_change_callback(tab, name, value):
    frame = getattr(tab, name)
    seen = []
    frame.valueChangedConnect(lambda *_: seen.append(frame.getValue()))

    frame.setValue(value)
    assert frame.getValue() == pytest.approx(value)
    frame.disableControls()

    assert seen[-1] is None
    assert frame.getValue() is None


def test_a_relative_cut_from_the_config_shows_ticked(tab):
    tab.relativeCutSinglet.setValue(None)
    assert not tab.doubleSpinBox_1.isEnabled()

    tab.relativeCutSinglet.setValue(0.5)

    assert tab.doubleSpinBox_1.isEnabled() and tab.relativeCutSinglet.getValue() == pytest.approx(0.5)
