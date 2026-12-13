"""
The block processing (binarization, cell detection...) and the conversion of files waited for every other task before
raising the error of a failed one, and the Abort button waited as long. A failed task now stops them at once, with
its own error.
"""
import time

import numpy as np
import pytest

from ClearMap.IO import conversion

N_PROCESSES = 2
N_TASKS = 8
TASK_DURATION = 2  # s. All the tasks take N_TASKS / N_PROCESSES * TASK_DURATION = 8 s
FAILING_TASK = 1
TIME_TO_STOP = 1.5  # s. Well under one task: the other tasks were stopped, not waited for
BLOCK_SIZE = 2
FAILING_BLOCK_VALUE = 1


def _fail_on_the_marked_block(block):
    if block.max() == FAILING_BLOCK_VALUE:
        time.sleep(0.2)
        raise RuntimeError('the marked block failed')
    time.sleep(TASK_DURATION)


def _fail_on_one_file(source, sink, i, **kwargs):
    if i == FAILING_TASK:
        time.sleep(0.2)
        raise RuntimeError(f'file {i} failed')
    time.sleep(TASK_DURATION)


def test_a_failed_block_stops_the_block_processing_at_once_with_its_error():
    block_processing = pytest.importorskip('ClearMap.ParallelProcessing.BlockProcessing')
    data = np.zeros((4, 4, N_TASKS * BLOCK_SIZE), dtype='uint8')
    data[..., FAILING_TASK * BLOCK_SIZE:(FAILING_TASK + 1) * BLOCK_SIZE] = FAILING_BLOCK_VALUE

    start = time.monotonic()
    with pytest.raises(RuntimeError, match='the marked block failed'):
        block_processing.process(_fail_on_the_marked_block, data, axes=[2], size_max=BLOCK_SIZE, size_min=BLOCK_SIZE,
                                 overlap=0, optimization=False, processes=N_PROCESSES)

    assert time.monotonic() - start < TIME_TO_STOP


def test_a_failed_file_stops_the_conversion_at_once_with_its_error(monkeypatch):
    monkeypatch.setattr(conversion, '_convert_files', _fail_on_one_file)  # Looked up when the conversion starts
    filenames = [f'tile_{i}.tif' for i in range(N_TASKS)]

    start = time.monotonic()
    with pytest.raises(RuntimeError, match=f'file {FAILING_TASK} failed'):
        conversion.convert_files(filenames, extension='npy', processes=N_PROCESSES)

    assert time.monotonic() - start < TIME_TO_STOP
