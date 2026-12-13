"""
plot_regular_polygon tested `center_view` without having such a parameter: the name was the module function
center_view, always true, so the camera was always centred on the polygon, and center_view=False went to the visual.
"""
from types import SimpleNamespace

import pytest

Plot3d = pytest.importorskip('ClearMap.Visualization.Vispy.Plot3d')

CENTER = (1.0, 2.0)


def _the_given_view(view, title=None):
    return view


@pytest.fixture()
def view(monkeypatch):
    monkeypatch.setattr(Plot3d, 'initialize_view', _the_given_view)
    return SimpleNamespace(camera=SimpleNamespace(center=None), scene=None)


def test_the_view_is_not_centred_when_not_asked(view):
    Plot3d.plot_regular_polygon(CENTER, view=view, center_view=False)

    assert view.camera.center is None


def test_the_view_is_centred_on_the_polygon_by_default(view):
    Plot3d.plot_regular_polygon(CENTER, view=view)

    assert view.camera.center == CENTER
