"""
The wizard of the file paths scans the raw data folder of the sample (see SampleManager.raw_data_folder), not the sample
folder, and skips the folders the workspace writes (SampleManager.workspace_folders). The raw data folder chosen in the
wizard is saved with the channels it found, in one patch.
"""
from pathlib import Path
from types import SimpleNamespace

from ClearMap.gui import tabs
from ClearMap.gui.tabs import SampleInfoTab

SAMPLE_FOLDER = Path('/data/sample')
RAW_DATA_FOLDER = Path('/mnt/read_only/raw')
WORKSPACE_FOLDERS = [SAMPLE_FOLDER / 'config_snapshots']


RAW_DATA_FOLDER_CHOSEN = 'raw'  # As the sample config holds it


class FakePatternDialog:
    """The wizard: records what it was asked to scan. Applied, it found no channel in RAW_DATA_FOLDER_CHOSEN"""
    opened = []
    applied = False
    raw_data_folder = RAW_DATA_FOLDER_CHOSEN

    def __init__(self, src_folder, params, **kwargs):
        self.opened.append(dict(kwargs, src_folder=src_folder))

    def exec(self):
        return self.applied

    def get_results(self):
        return []


class FakeGuiController:
    def begin_hydration(self):
        pass

    def end_hydration(self):
        pass


class FakeSampleTab:
    launch_pattern_wizard = SampleInfoTab.launch_pattern_wizard
    _apply_pattern_specs = SampleInfoTab._apply_pattern_specs

    def __init__(self):
        self.src_folder = SAMPLE_FOLDER
        self.params = SimpleNamespace(shared_sample_params=SimpleNamespace(default_tile_extension=['.ome.tif']),
                                      channels=[])
        self.sample_manager = SimpleNamespace(raw_data_folder=RAW_DATA_FOLDER, workspace_folders=WORKSPACE_FOLDERS)
        preferences = SimpleNamespace(params=SimpleNamespace(pattern_finder_min_n_files=10))
        self.patches = []
        self.main_window = SimpleNamespace(preference_editor=preferences, gui_controller=FakeGuiController(),
                                           experiment_controller=SimpleNamespace(apply_ui_patch=self.patches.append))

    def publish(self, event):
        pass


def test_the_wizard_scans_the_raw_data_folder_without_the_workspace_folders(monkeypatch):
    FakePatternDialog.opened = []
    monkeypatch.setattr(tabs, 'PatternDialog', FakePatternDialog)
    monkeypatch.setattr(FakePatternDialog, 'applied', False)

    FakeSampleTab().launch_pattern_wizard()

    opened, = FakePatternDialog.opened
    assert opened['src_folder'] == SAMPLE_FOLDER  # The paths of the patterns are relative to it
    assert opened['scan_folder'] == RAW_DATA_FOLDER
    assert opened['excluded_folders'] == WORKSPACE_FOLDERS


def test_the_raw_data_folder_chosen_is_saved_with_the_channels_found(monkeypatch):
    monkeypatch.setattr(tabs, 'PatternDialog', FakePatternDialog)
    monkeypatch.setattr(FakePatternDialog, 'applied', True)
    tab = FakeSampleTab()

    tab.launch_pattern_wizard()

    assert tab.patches == [{'sample': {'raw_data_folder': RAW_DATA_FOLDER_CHOSEN, 'channels': {}}}]


def test_a_cancelled_wizard_saves_nothing(monkeypatch):
    monkeypatch.setattr(tabs, 'PatternDialog', FakePatternDialog)
    monkeypatch.setattr(FakePatternDialog, 'applied', False)
    tab = FakeSampleTab()

    tab.launch_pattern_wizard()

    assert tab.patches == []
