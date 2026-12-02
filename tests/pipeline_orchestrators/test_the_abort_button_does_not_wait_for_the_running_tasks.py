"""
The Abort button (``stop_process``) shut the pool of the step down with ``shutdown(cancel_futures=True)``: it waited
for the running tasks (minutes for a pair of the wobbly stitching), with the GUI frozen. And while the thread running
the step was in the shutdown of its ``with`` block, it waited for the whole step: the shutdowns are serialized.
It now cancels the pool, which kills the running tasks.
"""
import threading
import time
from concurrent.futures import wait
from types import SimpleNamespace

from ClearMap.pipeline_orchestrators.generic_orchestrators import PipelineOrchestrator
from ClearMap.Utils.utilities import CancelableProcessPoolExecutor

N_PROCESSES = 4
N_TASKS = 16
TASK_DURATION = 3  # s. All the tasks take N_TASKS / N_PROCESSES * TASK_DURATION = 12 s
TIME_TO_STOP = 1.5  # s. Well under one task


def _slow_task(i):
    time.sleep(TASK_DURATION)
    return i


def _orchestrator_with(executor):
    return SimpleNamespace(stopped=False, workspace=SimpleNamespace(executor=executor, process=None))


def test_the_abort_button_returns_at_once_and_stops_the_running_tasks():
    with CancelableProcessPoolExecutor(N_PROCESSES) as executor:
        futures = [executor.submit(_slow_task, i) for i in range(N_TASKS)]
        time.sleep(0.5)  # The first tasks run
        orchestrator = _orchestrator_with(executor)

        start = time.monotonic()
        PipelineOrchestrator.stop_process(orchestrator)
        assert time.monotonic() - start < TIME_TO_STOP

    assert not wait(futures, timeout=TIME_TO_STOP).not_done  # Killed or canceled, not run to their end
    assert orchestrator.stopped
    assert orchestrator.workspace.executor is None


def test_the_abort_button_stops_a_step_which_maps_in_a_with_block_at_once():
    workspace = SimpleNamespace(executor=None, process=None)
    step_finished = threading.Event()

    def run_step():  # As the steps of the stitching did
        try:
            with CancelableProcessPoolExecutor(N_PROCESSES) as executor:
                results = executor.map(_slow_task, range(N_TASKS))
                workspace.executor = executor
            list(results)
        except BaseException:  # noqa: B036 Canceled: the test only times the end of the step
            pass
        step_finished.set()

    threading.Thread(target=run_step).start()
    time.sleep(0.5)
    orchestrator = SimpleNamespace(stopped=False, workspace=workspace)

    start = time.monotonic()
    PipelineOrchestrator.stop_process(orchestrator)
    assert time.monotonic() - start < TIME_TO_STOP
    assert step_finished.wait(TIME_TO_STOP)
