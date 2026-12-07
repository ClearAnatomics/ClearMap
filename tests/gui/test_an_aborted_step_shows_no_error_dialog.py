"""
A step stopped by the Abort button raises CanceledProcessing (a BrokenProcessPool): the steps run in a pool stop with
it at once. wrap_step showed it in an error dialog, as a failure. It is not one: no dialog, but the error still leaves
the step, so that a tab running several steps stops its sequence.
"""
from unittest.mock import MagicMock

import pytest

from ClearMap.gui import tabs_interfaces
from ClearMap.gui.tabs_interfaces import GenericTab
from ClearMap.Utils.exceptions import CanceledProcessing


class FakeMainWindow:
    def __init__(self):
        self.progress_watcher = MagicMock()

    def make_progress_dialog(self, *args, **kwargs):
        pass

    def wrap_in_thread(self, func, *args, **kwargs):
        return func(*args, **kwargs)

    def print_status_msg(self, msg):
        pass

    def log_progress(self, msg):
        pass


class FakeTab:
    wrap_step = GenericTab.wrap_step
    name = 'tab'

    def __init__(self):
        self.main_window = FakeMainWindow()


@pytest.fixture
def shown_dialogs(monkeypatch):
    shown = []

    def record_the_dialog(error, parent=None, context=''):
        shown.append(error)
        return 'dismiss'

    monkeypatch.setattr(tabs_interfaces, 'handle_exception', record_the_dialog)
    return shown


def _raise(error):
    raise error


def test_an_aborted_step_shows_no_error_dialog_and_stops_the_sequence(shown_dialogs):
    with pytest.raises(CanceledProcessing):
        FakeTab().wrap_step('Step', _raise, step_args=[CanceledProcessing('The tasks were canceled')])

    assert shown_dialogs == []


def test_a_failed_step_still_shows_its_error(shown_dialogs):
    error = RuntimeError('block 3 failed')
    with pytest.raises(RuntimeError):
        FakeTab().wrap_step('Step', _raise, step_args=[error])

    assert shown_dialogs == [error]
