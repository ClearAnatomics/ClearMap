"""
The maxima threshold (detection.maxima_detection.threshold of the channel) has its field on the cell detection page: a
value with a check box. Unticked reads as None, the threshold off.
"""
import os

import pytest

from test_channel_page_writes_no_config import CHANNEL_NAME, _collection, patches  # noqa: F401  (fixture)

from ClearMap.gui.params import CellMapParams


def test_the_field_is_the_maxima_threshold_of_the_channel(patches):  # noqa: F811
    collection = _collection(CellMapParams, patches, sample_params=None)
    collection.add_channel(CHANNEL_NAME)

    link = collection.channel_params[CHANNEL_NAME].params_dict['maxima_threshold']

    assert link.keys == ['detection', 'maxima_detection', 'threshold']
    assert link.default is None and link.missing_ok  # Off in the config of a sample made before the setting existed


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
    load_ui_into(widget, 'cell_map_params')
    return widget


def test_the_field_is_unticked_at_first(page):
    assert page.maximaThresholdSinglet.getValue() is None
    assert not page.maximaThresholdSpinBox_1.isEnabled()


def test_a_threshold_from_the_config_shows_ticked_and_unticking_reads_as_none(page):
    page.maximaThresholdSinglet.setValue(600)
    assert page.maximaThresholdSinglet.getValue() == 600
    assert page.maximaThresholdSpinBox_1.isEnabled()

    page.maximaThresholdCheckBox.setChecked(False)

    assert page.maximaThresholdSinglet.getValue() is None
    assert not page.maximaThresholdSpinBox_1.isEnabled()
