"""The comparisons checked in the group analysis tab are saved; one unchecked leaves the config.
A change of the groups keeps the comparisons checked."""
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from ClearMap.Utils.event_bus import EventBus
from ClearMap.Utils.events import UiBatchGroupsChanged
from ClearMap.config.config_adjusters.patch_ops import deep_merge
from ClearMap.gui import params, params_interfaces, widgets
from ClearMap.gui.params import GroupAnalysisParams
from ClearMap.gui.params_interfaces import QComboBox, QWidget
from tests.gui.test_line_edits_are_read_as_text import FakeCheckBox, FakeLineEdit
from tests.gui.test_line_edits_are_read_as_text import qt_application  # noqa: F401 (fixture)
from tests.gui.test_results_folder_is_null_when_not_set import FakeGroupsAdapter
from tests.gui.test_select_landmarks_button import FakeSignal

GROUPS = {'CTRL': ['/data/ctrl_1'], 'TEST': ['/data/test_1']}
CTRL_VS_TEST = 'CTRL vs TEST'


class FakeNamedGroupsAdapter(FakeGroupsAdapter):
    @property
    def group_names(self):
        return list(self.groups)


class FakeComparisonCheckBox:
    """A comparison check box. As Qt does, it emits toggled only when its state changes"""
    def __init__(self, text):
        self._text = text
        self._checked = False
        self.toggled = FakeSignal()

    def text(self):
        return self._text

    def isChecked(self):
        return self._checked

    def setChecked(self, checked):
        if checked != self._checked:
            self._checked = checked
            self.toggled.emit(checked)


class FakeComparisonsLayout:
    """The layout of the comparisons, which keeps what the tab puts in it"""
    def __init__(self):
        self.items = []

    def addWidget(self, widget):
        self.items.append(widget)

    def addLayout(self, layout):
        self.items.append(layout)

    def addStretch(self):
        pass

    def count(self):
        return len(self.items)

    def takeAt(self, index):
        if index < len(self.items):
            self.items.pop(index)
        return None  # No layout item: clear_layout has no widget to delete

    def parentWidget(self):
        return None

    def check_box(self, label):
        return next(item for item in self.items if isinstance(item, FakeComparisonCheckBox) and item.text() == label)


@dataclass
class GroupAnalysisTab:
    config: dict
    comparisons: FakeComparisonsLayout
    bus: EventBus
    patches: list = field(default_factory=list)

    def apply_patch(self, patch):
        self.patches.append(patch)
        deep_merge(self.config, patch)


def widget_is_alive(widget):
    return widget is not None


def open_group_analysis(monkeypatch, comparisons):
    """The tab, showing a config whose groups are GROUPS. Its patches are applied to the config"""
    monkeypatch.setattr(params_interfaces, '_is_alive', widget_is_alive)
    monkeypatch.setattr(params, 'GroupsWidgetAdapter', FakeNamedGroupsAdapter)
    monkeypatch.setattr(widgets, 'QCheckBox', FakeComparisonCheckBox)
    ui = SimpleNamespace(sampleFoldersToolBox=object(), sampleFoldersPageLayout=None, addGroupPushButton=None,
                         removeGroupPushButton=None, resultsFolderLineEdit=FakeLineEdit(),
                         computeSdAndEffectSizeCheckBox=FakeCheckBox(), densitySuffixComboBox=QComboBox(),
                         batchPipelineNameComboBox=QComboBox(), densitySuffixContainerWidget=QWidget(),
                         comparisonsVerticalLayout=FakeComparisonsLayout())
    config = {'group_analysis': {'paths': {'results_folder': None}, 'groups': dict(GROUPS),
                                 'comparisons': comparisons}}
    tab = GroupAnalysisTab(config=config, comparisons=ui.comparisonsVerticalLayout, bus=EventBus())
    analysis = GroupAnalysisParams(ui, event_bus=tab.bus, get_view=config.copy, apply_patch=tab.apply_patch)
    analysis.cfg_to_ui()
    return tab


def test_a_comparison_checked_is_saved(monkeypatch, qt_application):
    tab = open_group_analysis(monkeypatch, comparisons={})

    tab.comparisons.check_box(CTRL_VS_TEST).setChecked(True)

    assert tab.config['group_analysis']['comparisons'] == {'a': ['CTRL', 'TEST']}


def test_a_comparison_unchecked_leaves_the_config(monkeypatch, qt_application):
    tab = open_group_analysis(monkeypatch, comparisons={'a': ['CTRL', 'TEST']})

    tab.comparisons.check_box(CTRL_VS_TEST).setChecked(False)

    assert tab.config['group_analysis']['comparisons'] == {}


def test_showing_the_comparisons_of_the_config_writes_nothing(monkeypatch, qt_application):
    tab = open_group_analysis(monkeypatch, comparisons={'a': ['CTRL', 'TEST']})

    assert tab.comparisons.check_box(CTRL_VS_TEST).isChecked()
    assert tab.patches == []


def test_a_change_of_the_groups_keeps_the_comparisons_checked(monkeypatch, qt_application):
    tab = open_group_analysis(monkeypatch, comparisons={})
    tab.comparisons.check_box(CTRL_VS_TEST).setChecked(True)

    tab.bus.publish(UiBatchGroupsChanged(dict(GROUPS)))  # e.g. a sample added to a group

    assert tab.comparisons.check_box(CTRL_VS_TEST).isChecked()
