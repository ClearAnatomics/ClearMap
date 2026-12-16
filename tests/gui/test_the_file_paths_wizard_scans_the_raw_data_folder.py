"""
The wizard of the file paths scans the raw data folder of the sample (see SampleManager.raw_data_folder), not the sample
folder, and skips the folders the workspace writes (SampleManager.workspace_folders).
"""
from pathlib import Path
from types import SimpleNamespace

from ClearMap.gui import tabs
from ClearMap.gui.tabs import SampleInfoTab

SAMPLE_FOLDER = Path('/data/sample')
RAW_DATA_FOLDER = Path('/mnt/read_only/raw')
WORKSPACE_FOLDERS = [SAMPLE_FOLDER / 'config_snapshots']


class FakePatternDialog:
    """The wizard, cancelled: records what it was asked to scan"""
    opened = []

    def __init__(self, src_folder, params, **kwargs):
        self.opened.append(dict(kwargs, src_folder=src_folder))

    def exec(self):
        return False


class FakeSampleTab:
    launch_pattern_wizard = SampleInfoTab.launch_pattern_wizard

    def __init__(self):
        self.src_folder = SAMPLE_FOLDER
        self.params = SimpleNamespace(shared_sample_params=SimpleNamespace(default_tile_extension=['.ome.tif']))
        self.sample_manager = SimpleNamespace(raw_data_folder=RAW_DATA_FOLDER, workspace_folders=WORKSPACE_FOLDERS)
        preferences = SimpleNamespace(params=SimpleNamespace(pattern_finder_min_n_files=10))
        self.main_window = SimpleNamespace(preference_editor=preferences)


def test_the_wizard_scans_the_raw_data_folder_without_the_workspace_folders(monkeypatch):
    FakePatternDialog.opened = []
    monkeypatch.setattr(tabs, 'PatternDialog', FakePatternDialog)

    FakeSampleTab().launch_pattern_wizard()

    opened, = FakePatternDialog.opened
    assert opened['src_folder'] == SAMPLE_FOLDER  # The paths of the patterns are relative to it
    assert opened['scan_folder'] == RAW_DATA_FOLDER
    assert opened['excluded_folders'] == WORKSPACE_FOLDERS
