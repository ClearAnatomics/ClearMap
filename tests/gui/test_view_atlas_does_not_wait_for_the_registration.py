"""
"View atlas" and the mini brain of a channel page did nothing (a warning in the console) until the registration
processor was set up, by the registration tab or a registration (#P0024). The atlas is now always asked of the
processor, which sets itself up or raises an error that the plot dialog shows; the mini brain needs no setup.
"""
from types import SimpleNamespace

from ClearMap.gui.tabs import SampleInfoTab


class FakeRegistrationProcessor:
    setup_complete = False  # Never set up: the registration did not run

    def plot_atlas(self, channel):
        pass

    def project_mini_brain(self, channel):
        return 'mask', 'projection'


class FakeSampleInfoTab:
    display_atlas = SampleInfoTab.display_atlas
    plot_mini_brain = SampleInfoTab.plot_mini_brain

    def __init__(self):
        self.aligner = FakeRegistrationProcessor()
        self.params = SimpleNamespace(get_channel_name=lambda index: 'auto')
        self.exp_controller = SimpleNamespace(get_worker=lambda pipeline: self.aligner)
        self.sample_manager = SimpleNamespace(update_workspace=lambda: None)  # Sets nothing up
        self.plotted = []
        self.mini_brain_label = SimpleNamespace(pixmap=None)

    def wrap_plot(self, plot_method, *args):
        self.plotted.append((plot_method, args))

    def get_channel_ui(self, channel):
        return SimpleNamespace(miniBrainLabel=SimpleNamespace(setPixmap=self._set_pixmap))

    def _set_pixmap(self, pixmap):
        self.mini_brain_label.pixmap = pixmap


def test_view_atlas_asks_the_atlas_of_the_processor_before_any_registration():
    tab = FakeSampleInfoTab()

    tab.display_atlas(SimpleNamespace(channel_index=0))

    assert tab.plotted == [(tab.aligner.plot_atlas, ('auto',))]


def test_the_mini_brain_is_drawn_before_any_registration(monkeypatch):
    monkeypatch.setattr('ClearMap.gui.tabs.np_to_qpixmap', lambda projection, mask: (projection, mask))
    tab = FakeSampleInfoTab()

    tab.plot_mini_brain(SimpleNamespace(channel_index=0))

    assert tab.mini_brain_label.pixmap == ('projection', 'mask')
