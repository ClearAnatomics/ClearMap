"""
The ranges dragged in the ortho viewer (the slicing of the debug subset, of the graph...) are saved in the config at the
end of the drag. Setting the spin boxes of the ranges saves nothing by itself: a compound box saves when the user
finishes editing it. Opening the viewer, which shows the ranges of the config, saves nothing.
"""
from types import SimpleNamespace

import numpy as np

from ClearMap.gui import widgets
from ClearMap.gui.widgets import OrthoViewer
from tests.gui.test_select_landmarks_button import FakeSignal

SHAPE = (100, 200, 300)


class FakeRegion:
    """A pyqtgraph LinearRegionItem (0.12): setRegion emits sigRegionChanged then sigRegionChangeFinished"""
    def __init__(self, values, **kwargs):
        self._region = tuple(values)
        self._blocked = False
        self.sigRegionChanged = FakeSignal()
        self.sigRegionChangeFinished = FakeSignal()

    def getRegion(self):
        return self._region

    def blockSignals(self, block):
        was_blocked, self._blocked = self._blocked, block
        return was_blocked

    def setRegion(self, values):
        self._region = tuple(values)
        if not self._blocked:
            self.sigRegionChanged.emit(self)
            self.sigRegionChangeFinished.emit(self)

    def drag_to(self, values):
        """The user drags an edge: changes while the mouse moves, then finished"""
        for step in (0.5, 1):
            self._region = tuple(np.array(self.getRegion()) + step * (np.array(values) - np.array(self.getRegion())))
            self.sigRegionChanged.emit(self)
        self._region = tuple(values)
        self.sigRegionChanged.emit(self)
        self.sigRegionChangeFinished.emit(self)


class FakeView:
    def addItem(self, item):
        pass


class FakeSlicingParams:
    """What the viewer uses of the params of a slicing (OrthoviewerSlicingMixin and UiParameter)"""
    def __init__(self):
        self.crops = {}
        self.saved = []

    def scale_axis(self, value, axis):
        return int(value)

    def __setattr__(self, name, value):
        if name.startswith('crop_'):
            self.crops[name] = list(value)
        else:
            object.__setattr__(self, name, value)

    def handle_widget_changed(self, *_, attr_name=''):
        self.saved.append((attr_name, self.crops[attr_name]))


def open_viewer(monkeypatch, ranges):
    monkeypatch.setattr(widgets.pg, 'LinearRegionItem', FakeRegion)
    viewer = OrthoViewer()
    params = FakeSlicingParams()
    viewer.setup(SimpleNamespace(shape=SHAPE), params, parent=object())
    viewer.dvs = [SimpleNamespace(view=FakeView()) for _ in SHAPE]
    viewer.add_regions()
    viewer.update_ranges(ranges)
    return viewer, params


def test_opening_the_viewer_shows_the_ranges_and_saves_nothing(monkeypatch):
    viewer, params = open_viewer(monkeypatch, ranges=[(0, 50), (10, 20), (5, 6)])

    assert params.crops == {'crop_x': [0, 50], 'crop_y': [10, 20], 'crop_z': [5, 6]}
    assert params.saved == []


def test_a_range_dragged_is_saved_once_at_the_end_of_the_drag(monkeypatch):
    viewer, params = open_viewer(monkeypatch, ranges=[(0, 50), (10, 20), (5, 6)])

    viewer.linear_regions[1].drag_to((30, 120))

    assert params.saved == [('crop_y', [30, 120])]
