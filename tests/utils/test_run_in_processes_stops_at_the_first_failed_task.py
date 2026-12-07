"""
A parallel step that fails, or that the user cancels, stops at once.

The steps ran their tasks with ``executor.map`` in a ``with CancelableProcessPoolExecutor(...)`` block. The error of a
task was raised once every other task had finished (hours for a stitching), and the Abort button could not stop the
step meanwhile: the thread running the step was already in the shutdown of the ``with`` block, and the shutdown of the
Abort button waited for it. ``run_in_processes`` stops the other tasks at the first error, and on a cancel of the
cancel token of the processor (Abort).
"""
import os
import re
import signal
import threading
import time
from concurrent.futures.process import BrokenProcessPool

import pytest

from ClearMap.Utils.exceptions import CanceledProcessing, ClearMapDeprecationError
from ClearMap.Utils.utilities import CancelToken, run_in_processes

N_PROCESSES = 4
N_TASKS = 16
TASK_DURATION = 3  # s. All the tasks take N_TASKS / N_PROCESSES * TASK_DURATION = 12 s
FAILING_TASK = 1
TIME_TO_STOP = 1.5  # s. Well under one task: the other tasks were stopped, not waited for


def _square(x):
    return x * x


def _fail_on_one_task(i):
    if i == FAILING_TASK:
        time.sleep(0.2)
        raise RuntimeError(f'block {i} failed')
    time.sleep(TASK_DURATION)
    return i


def _die_on_one_task(i):
    if i == FAILING_TASK:
        time.sleep(0.2)
        os.kill(os.getpid(), signal.SIGKILL)  # As the out of memory killer does
    time.sleep(TASK_DURATION)
    return i


def _slow_task(i):
    time.sleep(TASK_DURATION)
    return i


def test_the_results_come_back_in_the_order_of_the_items():
    assert run_in_processes(_square, range(20), processes=N_PROCESSES) == [x * x for x in range(20)]


def test_a_failed_task_stops_the_step_at_once_with_its_own_error():
    start = time.monotonic()
    with pytest.raises(RuntimeError, match=f'block {FAILING_TASK} failed') as error:
        run_in_processes(_fail_on_one_task, range(N_TASKS), processes=N_PROCESSES)

    assert time.monotonic() - start < TIME_TO_STOP
    assert f'Task {FAILING_TASK + 1} of {N_TASKS} failed' in '\n'.join(error.value.__notes__)


def test_a_dead_worker_stops_the_step_at_once_without_blaming_a_task():
    start = time.monotonic()
    with pytest.raises(BrokenProcessPool) as error:
        run_in_processes(_die_on_one_task, range(N_TASKS), processes=N_PROCESSES)

    assert time.monotonic() - start < TIME_TO_STOP
    assert not getattr(error.value, '__notes__', [])  # Every pending task fails with the dead worker


def test_the_abort_button_stops_the_running_tasks_at_once():
    token = CancelToken()

    def press_abort():
        time.sleep(0.5)
        token.cancel()  # What stop_process does

    threading.Thread(target=press_abort).start()
    start = time.monotonic()
    with pytest.raises(CanceledProcessing, match=re.escape('The tasks were canceled')):
        run_in_processes(_slow_task, range(N_TASKS), processes=N_PROCESSES, cancel_token=token)

    assert time.monotonic() - start < TIME_TO_STOP


def test_tasks_which_start_after_the_abort_button_are_stopped_at_once():
    token = CancelToken()
    token.cancel()  # Abort pressed between two steps

    start = time.monotonic()
    with pytest.raises(CanceledProcessing):
        run_in_processes(_slow_task, range(N_TASKS), processes=N_PROCESSES, cancel_token=token)

    assert time.monotonic() - start < TIME_TO_STOP


def test_the_workspace_is_refused_with_its_replacement():
    expected = "'workspace' argument was removed in ClearMap 3.1.5, use 'cancel_token'"
    with pytest.raises(ClearMapDeprecationError, match=expected):
        run_in_processes(_square, range(N_TASKS), processes=N_PROCESSES, workspace=object())
