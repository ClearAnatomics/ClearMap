"""
The global assets of a workspace (not of a channel) are the log files of the experiment folder: info.log, progress.log
and errors.html. GLOBAL_ASSETS_TYPES_CONFIG described them but no workspace created them, so they could not be asked
for (``workspace.get('info', channel=None)``) and the GUI wrote them at paths of its own. Their names are fixed: the GUI
writes them from the moment the folder is chosen, before the sample id is known, and the debug status does not apply.
"""
import pytest

from ClearMap.IO.assets_specs import TypeSpec
from ClearMap.IO.workspace2 import Workspace2

SAMPLE_ID = 'S1'
LOG_FILE_NAMES = {'info': 'info.log', 'progress': 'progress.log', 'error': 'errors.html'}


@pytest.mark.parametrize('sample_id', [None, '', SAMPLE_ID])
def test_a_workspace_has_the_log_files_in_its_folder_whatever_its_sample_id(tmp_path, sample_id):
    workspace = Workspace2(tmp_path, sample_id=sample_id)

    for asset_type, file_name in LOG_FILE_NAMES.items():
        assert workspace.get(asset_type, channel=None).path == tmp_path / file_name


def test_the_log_files_keep_their_names_when_the_sample_id_changes_and_in_debug(tmp_path):
    workspace = Workspace2(tmp_path, sample_id=SAMPLE_ID)
    workspace.set_sample_id('S2')
    workspace.debug = True

    assert workspace.get('info', channel=None).path == tmp_path / 'info.log'


def test_a_workspace_read_from_its_file_has_the_log_files(tmp_path):
    workspace_file = tmp_path / 'workspace.yml'
    Workspace2(tmp_path, sample_id=SAMPLE_ID).to_yaml(workspace_file)

    workspace = Workspace2.from_yaml(workspace_file)

    assert workspace.get('error', channel=None).path == tmp_path / 'errors.html'


def test_the_log_files_are_not_a_channel(tmp_path):
    workspace = Workspace2(tmp_path, sample_id=SAMPLE_ID)

    assert len(workspace) == 0
    assert list(workspace) == []


def test_a_fixed_file_name_is_kept_by_the_type_spec_file(tmp_path):
    type_spec = Workspace2(tmp_path).global_asset_types['info']

    assert TypeSpec.from_dict(type_spec.to_dict()).fixed_file_name
