"""
The technical details of the error dialog are what users copy into a bug report: the error and its traceback. They
start with which ClearMap runs (version, commit, folder, Python), unless the user unticks the box which asks to
include it.
"""
import importlib.util
from pathlib import Path

import pytest

from ClearMap.gui.exception_handler import ExceptionDialog, technical_details
from ClearMap.Utils.exceptions import ClearMapException
from ClearMap.Utils.running_code import running_code_description
from tests.gui.test_line_edits_are_read_as_text import qt_application  # noqa: F401 (fixture)

ERROR_MESSAGE = 'the stitched image has no tiles'


@pytest.fixture
def raised_error():
    try:
        raise ClearMapException(ERROR_MESSAGE)
    except ClearMapException as error:
        return error


def test_the_details_give_the_error_then_its_traceback(raised_error):
    details = technical_details(raised_error)

    assert details.startswith(f'ClearMapException: {ERROR_MESSAGE}\n\nTraceback')
    assert 'raised_error' in details  # The function which raised


def test_the_details_write_the_home_folder_as_a_tilde_in_the_error_and_in_the_traceback(monkeypatch, tmp_path):
    home = tmp_path / 'jdoe'
    for home_variable in ('HOME', 'USERPROFILE'):  # Path.home() reads HOME, or USERPROFILE on Windows
        monkeypatch.setenv(home_variable, str(home))
    experiment = home / 'data' / 'brain_1'
    module_in_the_home = home / 'miniforge3' / 'envs' / 'ClearMap' / 'opening.py'
    module_in_the_home.parent.mkdir(parents=True)
    module_in_the_home.write_text(f'def open_experiment():\n    raise FileNotFoundError("{experiment}")\n')
    spec = importlib.util.spec_from_file_location('opening', module_in_the_home)
    opening = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(opening)
    try:
        opening.open_experiment()
    except FileNotFoundError as error:
        details = technical_details(error)

    assert str(home) not in details
    assert details.startswith(f'FileNotFoundError: {Path("~") / "data" / "brain_1"}\n\nTraceback')
    assert str(Path('~') / 'miniforge3' / 'envs' / 'ClearMap' / 'opening.py') in details


def test_an_error_which_was_never_raised_has_no_traceback():
    assert technical_details(ClearMapException(ERROR_MESSAGE)) == f'ClearMapException: {ERROR_MESSAGE}\n\n'


def test_the_box_opens_ticked_and_the_details_start_with_which_clearmap_runs(raised_error, qt_application):
    dialog = ExceptionDialog(raised_error)

    assert dialog._include_what_runs.isChecked()
    assert dialog._details_text.toPlainText() == f'{running_code_description()}\n\n{technical_details(raised_error)}'


def test_unticked_the_details_are_the_error_and_its_traceback_only(raised_error, qt_application):
    dialog = ExceptionDialog(raised_error)

    dialog._include_what_runs.setChecked(False)

    assert dialog._details_text.toPlainText() == technical_details(raised_error)


def test_ticked_again_the_details_start_with_which_clearmap_runs_again(raised_error, qt_application):
    dialog = ExceptionDialog(raised_error)
    dialog._include_what_runs.setChecked(False)

    dialog._include_what_runs.setChecked(True)

    assert dialog._details_text.toPlainText() == f'{running_code_description()}\n\n{technical_details(raised_error)}'
