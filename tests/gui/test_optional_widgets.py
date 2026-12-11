"""
The optional compound widgets of the cell map tab (a check box and its spin boxes, e.g. the relative cut): unticking
the check box reads as the disabled value, None, from the callbacks that write the config. The relative cut's
settings survive a save and a reload of the sample config.
"""
import os
import shutil
import types

import pytest

pytest.importorskip('PyQt5')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt5 import uic
from PyQt5.QtWidgets import QApplication, QFrame, QWidget

from ClearMap.gui import widget_monkeypatch_callbacks as callbacks

UI_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'ClearMap', 'gui', 'creator')
CFG_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'ClearMap', 'config')


def load_tab():
    widget = uic.loadUi(os.path.join(UI_DIR, 'cell_map_tab.ui'), QWidget())
    for frame in widget.findChildren(QFrame):  # As ClearMap.gui.run_gui patches the compound widgets
        if frame.objectName().lower().endswith('let'):
            for name, function in dict(controlsEnabled=callbacks.controls_enabled, getCheckBox=callbacks.get_check_box,
                                       enableControls=callbacks.enable_controls,
                                       disableControls=callbacks.disable_controls, getValue=callbacks.get_value,
                                       setValue=callbacks.set_value,
                                       valueChangedConnect=callbacks.connect_value_changed).items():
                setattr(frame, name, types.MethodType(function, frame))
    return widget


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def tab(app):
    return load_tab()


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


def test_smoothing_is_greyed_out_while_the_cut_is_off_and_keeps_its_values(tab):
    tab.relativeCutSigmaTriplet.setValue([1.0, 1.0, 0.4])
    tab.relativeCutSinglet.setValue(None)
    assert not tab.relativeCutSigmaTriplet.isEnabled()
    assert tab.relativeCutSigmaTriplet.getValue() == pytest.approx([1.0, 1.0, 0.4])

    tab.relativeCutSinglet.setValue(0.5)
    assert tab.relativeCutSigmaTriplet.isEnabled()


# Loading and saving the sample config through the cell map tab's parameters

DEFAULT_CFG = os.path.join(CFG_DIR, 'default_cell_map_params.cfg')


def _read(path):
    configobj = pytest.importorskip('configobj')
    return configobj.ConfigObj(path, encoding='UTF8', indent_type='    ', unrepr=True, file_error=True)


def _open(cfg_path):
    """The cell map tab's parameters on a sample config, as the GUI opens it"""
    params_module = pytest.importorskip('ClearMap.gui.params')
    tab = load_tab()
    tab.relativeCutSigmaTriplet.setValue([0.5, 0.7, 0.2])  # Unequal axes left from a previous sample
    params = params_module.CellMapParams(tab)
    params._config, params._default_config = _read(cfg_path), _read(DEFAULT_CFG)
    params.cfg_to_ui()
    return tab, params


@pytest.fixture
def sample_cfg(app, tmp_path):
    """A sample config with the given shape detection settings"""
    path = str(tmp_path / 'cell_map_params.cfg')
    def write(**shape_detection):
        shutil.copy(DEFAULT_CFG, path)
        cfg = _read(path)
        cfg['detection']['shape_detection'].update(shape_detection)
        cfg.write()
        return path
    return write


def test_a_scalar_sigma_loads_on_every_axis_and_is_saved_as_three(sample_cfg):
    path = sample_cfg(relative_cut=0.5, relative_cut_sigma=1.0)

    tab, params = _open(path)
    assert params.relative_cut_sigma == pytest.approx([1.0, 1.0, 1.0])
    params.ui_to_cfg()

    assert _read(path)['detection']['shape_detection']['relative_cut_sigma'] == pytest.approx([1.0, 1.0, 1.0])
    reopened, _ = _open(path)
    assert reopened.relativeCutSigmaTriplet.getValue() == pytest.approx([1.0, 1.0, 1.0])


def test_values_round_trip_without_rounding(sample_cfg):
    path = sample_cfg(relative_cut=0.125, relative_cut_sigma=[0.125, 0.375, 50.0])

    _open(path)[1].ui_to_cfg()

    saved = _read(path)['detection']['shape_detection']
    assert saved['relative_cut'] == pytest.approx(0.125, abs=1e-12)
    assert saved['relative_cut_sigma'] == pytest.approx([0.125, 0.375, 50.0], abs=1e-12)


def test_the_cut_off_saves_none(sample_cfg):
    path = sample_cfg(relative_cut=None, relative_cut_sigma=None)

    _open(path)[1].ui_to_cfg()

    saved = _read(path)['detection']['shape_detection']
    assert saved['relative_cut'] is None and saved['relative_cut_sigma'] is None
