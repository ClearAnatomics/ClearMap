"""
Every input widget of the preferences dialog is linked to a key of the machine config (PreferencesParams), so what the
user sets there is saved and read. A widget left in the dialog without its key shows values and accepts edits that
nothing reads nor saves, as the performance settings did once they moved to the experiments.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

from ClearMap.gui import params
from ClearMap.gui.params import PreferencesParams

PREFERENCES_DIALOG_FILE = Path(params.__file__).parent / 'creator' / 'preferences_editor.ui'
INPUT_WIDGET_CLASSES = ('QLineEdit', 'QPlainTextEdit', 'QTextEdit', 'QSpinBox', 'QDoubleSpinBox', 'QComboBox',
                        'QFontComboBox', 'QCheckBox', 'QRadioButton', 'QSlider')
APPLIED_WITHOUT_A_KEY = {'fontComboBox'}  # Applied to the window at once (preferences.py), not saved


class TabNamingItsWidgets:
    """The dialog, as build_params_dict sees it: each widget is its name"""
    def __getattr__(self, widget_name):
        return widget_name


class LinkRecorder:
    """Stands for ParamLink: records the widget of each link"""
    widgets_linked = set()

    def __init__(self, keys, widget, **kwargs):
        self.widgets_linked.add(widget)


def input_widgets_of_the_dialog() -> set[str]:
    root = ET.parse(PREFERENCES_DIALOG_FILE).getroot()
    return {widget.get('name') for widget in root.iter('widget') if widget.get('class') in INPUT_WIDGET_CLASSES}


def widgets_linked_to_a_key(monkeypatch) -> set[str]:
    monkeypatch.setattr(params, 'ParamLink', LinkRecorder)
    monkeypatch.setattr(LinkRecorder, 'widgets_linked', set())
    preferences = object.__new__(PreferencesParams)  # Only build_params_dict is needed, without a dialog
    object.__setattr__(preferences, 'tab', TabNamingItsWidgets())
    preferences.build_params_dict()
    return LinkRecorder.widgets_linked


def test_every_input_widget_of_the_preferences_dialog_is_linked_to_a_key(monkeypatch):
    not_linked = input_widgets_of_the_dialog() - widgets_linked_to_a_key(monkeypatch) - APPLIED_WITHOUT_A_KEY

    assert not_linked == set()


def test_every_widget_linked_to_a_key_is_in_the_preferences_dialog(monkeypatch):
    assert widgets_linked_to_a_key(monkeypatch) <= input_widgets_of_the_dialog()
