"""
A parallel step that fails, or that the user cancels, stops at once.

The steps ran their tasks with ``executor.map`` in a ``with CancelableProcessPoolExecutor(...)`` block. The error of a
task was raised once every other task had finished (hours for a stitching), and the Abort button could not stop the
step meanwhile: the thread running the step was already in the shutdown of the ``with`` block, and the shutdown of the
Abort button waited for it. ``run_in_processes`` stops the other tasks at the first error, and on Abort.
"""
import os
import re
import signal
import threading
import time
from concurrent.futures.process import BrokenProcessPool

import pytest

from ClearMap.Utils.exceptions import CanceledProcessing
from ClearMap.Utils.utilities import run_in_processes

N_PROCESSES = 4
N_TASKS = 16
TASK_DURATION = 3  # s. All the tasks take N_TASKS / N_PROCESSES * TASK_DURATION = 12 s
FAILING_TASK = 1
TIME_TO_STOP = 1.5  # s. Well under one task: the other tasks were stopped, not waited for


class _Workspace:
    executor = None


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
    workspace = _Workspace()

    def press_abort():
        time.sleep(0.5)
        workspace.executor.cancel()  # What stop_process does

    threading.Thread(target=press_abort).start()
    start = time.monotonic()
    with pytest.raises(CanceledProcessing, match=re.escape('The tasks were canceled')):
        run_in_processes(_slow_task, range(N_TASKS), processes=N_PROCESSES, workspace=workspace)

    assert time.monotonic() - start < TIME_TO_STOP


@pytest.mark.parametrize('task', [_square, _fail_on_one_task], ids=['succeeded', 'failed'])
def test_the_workspace_holds_the_executor_only_while_the_tasks_run(task):
    workspace = _Workspace()
    try:
        run_in_processes(task, range(N_TASKS), processes=N_PROCESSES, workspace=workspace)
    except RuntimeError:
        pass

    assert workspace.executor is None
