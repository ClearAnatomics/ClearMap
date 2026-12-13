"""
The cancel token of a processor: the Abort button cancels it, and it stops what is registered while it runs.
It replaces the executor or process stored on the workspace for stop_process to find.
"""
from ClearMap.Utils.utilities import CancelToken, stop_on_cancel


class _Stoppable:
    def __init__(self):
        self.n_stops = 0

    def stop(self):
        self.n_stops += 1


def test_a_cancel_stops_what_runs_now():
    token, running = CancelToken(), _Stoppable()

    with token.stop_with(running.stop):
        token.cancel()

    assert token.canceled
    assert running.n_stops == 1


def test_what_starts_after_a_cancel_is_stopped_at_once():
    token, starting = CancelToken(), _Stoppable()
    token.cancel()  # Abort pressed between two steps

    with token.stop_with(starting.stop):
        assert starting.n_stops == 1


def test_what_has_finished_is_not_stopped_by_a_later_cancel():
    token, finished = CancelToken(), _Stoppable()
    with token.stop_with(finished.stop):
        pass

    token.cancel()

    assert finished.n_stops == 0


def test_a_reset_starts_a_new_run():
    token, running = CancelToken(), _Stoppable()
    token.cancel()
    token.reset()

    with token.stop_with(running.stop):
        pass

    assert not token.canceled
    assert running.n_stops == 0


def test_without_a_token_nothing_is_stopped():
    running = _Stoppable()

    with stop_on_cancel(None, running.stop):
        pass

    assert running.n_stops == 0
