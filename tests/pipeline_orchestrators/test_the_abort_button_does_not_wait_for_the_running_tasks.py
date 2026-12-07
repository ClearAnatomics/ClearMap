"""
The Abort button (``stop_process``) shut the pool of the step down with ``shutdown(cancel_futures=True)``, found on the
workspace: it waited for the running tasks (minutes for a pair of the wobbly stitching), with the GUI frozen. It now
cancels the cancel token of the processor, which kills the pool registered with it, without waiting. The step stops
in its own thread with CanceledProcessing.
"""
import threading
import time
from unittest.mock import MagicMock

from ClearMap.Utils.exceptions import CanceledProcessing
from ClearMap.Utils.utilities import run_in_processes
from ClearMap.pipeline_orchestrators.generic_orchestrators import PipelineOrchestrator

N_PROCESSES = 4
N_TASKS = 16
TASK_DURATION = 3  # s. All the tasks take N_TASKS / N_PROCESSES * TASK_DURATION = 12 s
TIME_TO_STOP = 1.5  # s. Well under one task


def _slow_task(i):
    time.sleep(TASK_DURATION)
    return i


class SlowOrchestrator(PipelineOrchestrator, abstract=True):
    # abstract: it belongs to no pipeline, so the orchestrator contract tests do not list it

    def __init__(self):
        super().__init__(MagicMock())
        self.step_error = None

    def run_slow_step(self):
        try:
            run_in_processes(_slow_task, range(N_TASKS), processes=N_PROCESSES, cancel_token=self.cancel_token)
        except BaseException as error:  # noqa: B036 Kept for the test
            self.step_error = error


def test_the_abort_button_returns_at_once_and_the_step_stops_canceled():
    orchestrator = SlowOrchestrator()
    step = threading.Thread(target=orchestrator.run_slow_step)
    step.start()
    time.sleep(0.5)  # The first tasks run

    start = time.monotonic()
    orchestrator.stop_process()
    assert time.monotonic() - start < TIME_TO_STOP

    step.join(TIME_TO_STOP)
    assert not step.is_alive()
    assert isinstance(orchestrator.step_error, CanceledProcessing)
    assert orchestrator.stopped


def test_a_new_run_after_an_abort_runs_its_tasks():
    orchestrator = SlowOrchestrator()
    orchestrator.stop_process()

    orchestrator.reset_stopped()

    assert run_in_processes(abs, [-1, -2], processes=2, cancel_token=orchestrator.cancel_token) == [1, 2]
