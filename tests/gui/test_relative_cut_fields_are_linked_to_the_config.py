"""
The relative cut of the shape detection (detection.shape_detection.relative_cut and relative_cut_sigma of the channel)
has its fields on the cell detection page: a fraction, and a smoothing sigma per axis, each with a check box. Unticking
reads as None, the cut off, and the smoothing is greyed out while the cut is off. A scalar sigma in the config, which the detector applies to every axis, shows on every axis.
"""
import os

import pytest

from test_channel_page_writes_no_config import CHANNEL_NAME, _collection, patches  # noqa: F401  (fixture)

from ClearMap.gui.params import CellMapParams

UI_FILE = os.path.join(os.path.dirname(__file__), '..', '..', 'ClearMap', 'gui', 'creator', 'cell_map_params.ui')


def _links(patches):  # noqa: F811
    collection = _collection(CellMapParams, patches, sample_params=None)
    collection.add_channel(CHANNEL_NAME)
    return collection.channel_params[CHANNEL_NAME].params_dict


def test_the_relative_cut_fields_are_the_shape_detection_settings_of_the_channel(patches):  # noqa: F811
    links = _links(patches)

    assert links['relative_cut'].keys == ['detection', 'shape_detection', 'relative_cut']
    assert links['relative_cut_sigma'].keys == ['detection', 'shape_detection', 'relative_cut_sigma']
    assert links['relative_cut'].default is None  # Off in the config of a sample made before the cut existed
    assert links['relative_cut_sigma'].default is None


def test_a_scalar_sigma_shows_on_every_axis(patches):  # noqa: F811
    to_ui = _links(patches)['relative_cut_sigma'].cast_to_ui

    assert to_ui(0.5) == [0.5, 0.5, 0.5]
    assert to_ui([0.5, 0.5, 0.2]) == [0.5, 0.5, 0.2]


@pytest.fixture(scope='module')
def page():
    pytest.importorskip('PyQt5')
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt5 import uic
    from PyQt5.QtWidgets import QApplication, QFrame, QWidget
    from ClearMap.gui.widget_monkeypatch_callbacks import ensure_compound_box_patched

    app = QApplication.instance() or QApplication([])  # noqa: F841  (kept alive for the widgets)
    widget = uic.loadUi(UI_FILE, QWidget())
    for frame in widget.findChildren(QFrame):
        ensure_compound_box_patched(frame)
    return widget


@pytest.mark.parametrize('name, value', [('relativeCutSinglet', 0.4), ('relativeCutSigmaTriplet', [0.5, 0.5, 0.2])])
def test_unticking_a_relative_cut_field_reads_as_none(page, name, value):
    frame = getattr(page, name)

    frame.setValue(value)
    assert frame.getValue() == pytest.approx(value)
    frame.disableControls()

    assert frame.getValue() is None


def test_a_relative_cut_from_the_config_shows_ticked(page):
    page.relativeCutSinglet.setValue(None)
    assert not page.relativeCutSpinBox_1.isEnabled()

    page.relativeCutSinglet.setValue(0.5)

    assert page.relativeCutSpinBox_1.isEnabled() and page.relativeCutSinglet.getValue() == pytest.approx(0.5)


def test_smoothing_is_greyed_out_while_the_cut_is_off_and_keeps_its_values(page):
    page.relativeCutSigmaTriplet.setValue([1.0, 1.0, 0.4])
    page.relativeCutSinglet.setValue(None)
    assert not page.relativeCutSigmaTriplet.isEnabled()
    assert page.relativeCutSigmaTriplet.getValue() == pytest.approx([1.0, 1.0, 0.4])

    page.relativeCutSinglet.setValue(0.5)
    assert page.relativeCutSigmaTriplet.isEnabled()
