"""
The relative cut of the shape detection (detection.shape_detection.relative_cut and relative_cut_sigma of the channel)
has its fields on the cell detection page: a fraction, and a smoothing sigma per axis, each with a check box. Unticking
reads as None, the cut off, and the smoothing is greyed out while the cut is off. A scalar sigma in the config, which the detector applies to every axis, shows on every axis.
"""
import os

import pytest

from test_channel_page_writes_no_config import CHANNEL_NAME, _collection, patches  # noqa: F401  (fixture)

from ClearMap.gui.params import CellMapParams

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
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    try:
        import ClearMap.gui  # noqa: F401  Chooses the Qt binding (gui/qt_binding) before qtpy is imported
        from qtpy.QtWidgets import QApplication, QWidget
    except Exception as error:  # No Qt binding installed
        pytest.skip(f'No Qt: {error!r}')
    from ClearMap.gui.gui_utils_base import load_ui_into

    app = QApplication.instance() or QApplication([])  # noqa: F841  (kept alive for the widgets)
    widget = QWidget()
    load_ui_into(widget, 'cell_map_params')  # The compound boxes are NumberListBox, promoted in the designer file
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
