"""
What runs is described from the code which runs, not from what was installed or meant to run: the version and folder
of the package imported, its commit and the Python which runs it. An older install started instead shows there.
"""
import platform
import sys
from pathlib import Path

import pytest

from ClearMap._version import __version__
from ClearMap.Utils import running_code
from ClearMap.Utils.git_info import CommitInfo, PACKAGE_DIRECTORY
from ClearMap.Utils.running_code import running_code_description, running_code_details, collapse_user

COMMIT = CommitInfo('0123456789abcdef', '2026-12-08', 'v3.1.x', n_files_changed=1)


@pytest.fixture(autouse=True)
def described_afresh():
    running_code_details.cache_clear()
    yield
    running_code_details.cache_clear()


def test_what_runs_is_the_version_commit_and_folder_of_the_package_imported_and_its_python(monkeypatch):
    monkeypatch.setattr(running_code, 'get_commit_info', {PACKAGE_DIRECTORY: COMMIT}.get)

    assert running_code_description() == (f'ClearMap {__version__}, commit {COMMIT}, '
                                           f'from {collapse_user(PACKAGE_DIRECTORY)}, '
                                           f'Python {platform.python_version()} at {collapse_user(sys.executable)}')


def test_a_commit_which_cannot_be_known_is_said_unknown(monkeypatch):
    monkeypatch.setattr(running_code, 'get_commit_info', {}.get)

    assert running_code_details().startswith('unknown commit, from ')


def test_what_runs_is_what_was_described_first_even_if_the_clone_moves_on(monkeypatch):
    monkeypatch.setattr(running_code, 'get_commit_info', {PACKAGE_DIRECTORY: COMMIT}.get)
    first = running_code_description()
    monkeypatch.setattr(running_code, 'get_commit_info', {}.get)  # e.g. a git pull while ClearMap runs

    assert running_code_description() == first


@pytest.fixture
def home_of_jdoe(monkeypatch, tmp_path):
    home = tmp_path / 'jdoe'
    for home_variable in ('HOME', 'USERPROFILE'):  # Path.home() reads HOME, or USERPROFILE on Windows
        monkeypatch.setenv(home_variable, str(home))
    return home


def test_the_home_folder_is_written_as_a_tilde_and_other_folders_as_they_are(home_of_jdoe, tmp_path):

    assert collapse_user(tmp_path / 'jdoe' / 'miniconda3' / 'bin' / 'python') == str(
        Path('~') / 'miniconda3' / 'bin' / 'python')
    assert collapse_user(tmp_path / 'opt' / 'python') == str(tmp_path / 'opt' / 'python')


def test_the_home_folder_is_written_as_a_tilde_in_every_path_of_a_text(home_of_jdoe):
    script = home_of_jdoe / 'miniforge3' / 'envs' / 'ClearMap' / 'app.py'
    experiment = home_of_jdoe / 'data' / 'brain_1'
    text = f'File "{script}", line 935, in _on_drop\nNo sample config in {experiment}'
    script_from_the_home = Path('~') / 'miniforge3' / 'envs' / 'ClearMap' / 'app.py'
    experiment_from_the_home = Path('~') / 'data' / 'brain_1'

    assert collapse_user(text) == (f'File "{script_from_the_home}", line 935, in _on_drop\n'
                                   f'No sample config in {experiment_from_the_home}')


def test_a_folder_whose_name_starts_like_the_home_folder_is_kept_as_it_is(home_of_jdoe):
    text = f'{home_of_jdoe}2/data and {home_of_jdoe}.old/data and {home_of_jdoe}_backup/data'

    assert collapse_user(text) == text
