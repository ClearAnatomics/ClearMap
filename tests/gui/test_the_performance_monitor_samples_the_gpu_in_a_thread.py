"""
The performance monitor handed the GPU values over through files of the temporary folder: two ``*_clearmap_*.proc``
files per start of ClearMap, never removed (their descriptors were never closed either). And it started nvidia-smi
from a pool of one process: once a Ctrl+C in the terminal or the out of memory killer had killed that process, each
tick raised BrokenProcessPool, every second (the logs of 2026-11-16 and 2026-11-23). It now samples the GPU in a
thread and hands the values over by a queued signal, as it does for the CPU: no process to lose, no file.
The tests replace the signals: the fake Qt of the tests has no event loop to deliver a queued one.
"""
import os
import tempfile
import time
from types import SimpleNamespace

import pytest

from ClearMap.gui import widgets
from ClearMap.gui.widgets import PerfMonitor

FAST_PERIOD = 500  # ms
SLOW_PERIOD = 1000  # ms
TIME_TO_SAMPLE = 2  # s
GPU_PERCENT = 7
V_RAM_PERCENT = 4


def _wait_for(condition):
    deadline = time.monotonic() + TIME_TO_SAMPLE
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.05)
    return condition()


@pytest.fixture
def temporary_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    return tmp_path


def test_the_monitor_leaves_no_file_in_the_temporary_folder(temporary_folder, monkeypatch):
    sampled = []

    def sample():
        sampled.append(True)
        return GPU_PERCENT, V_RAM_PERCENT

    monkeypatch.setattr(widgets, 'gpu_usage', sample, raising=False)
    monitor = PerfMonitor(None, FAST_PERIOD, SLOW_PERIOD)

    monitor.update_gpu_values()
    _wait_for(lambda: sampled)

    assert list(temporary_folder.iterdir()) == []


def test_the_gpu_is_sampled_in_the_gui_process(monkeypatch):
    process_ids = []

    def record_the_process():
        process_ids.append(os.getpid())
        return GPU_PERCENT, V_RAM_PERCENT

    monkeypatch.setattr(widgets, 'gpu_usage', record_the_process, raising=False)
    monitor = PerfMonitor(None, FAST_PERIOD, SLOW_PERIOD)

    monitor.update_gpu_values()

    assert _wait_for(lambda: process_ids)
    assert process_ids == [os.getpid()]


def test_the_sampler_thread_hands_the_gpu_values_over_to_the_main_thread(monkeypatch):
    monkeypatch.setattr(widgets, 'gpu_usage', lambda: (GPU_PERCENT, V_RAM_PERCENT), raising=False)
    monitor = PerfMonitor(None, FAST_PERIOD, SLOW_PERIOD)
    handed_over = []
    monitor._gpu_sampled = SimpleNamespace(emit=lambda *values: handed_over.append(values))  # Qt queues it

    monitor.update_gpu_values()

    assert _wait_for(lambda: handed_over)
    assert handed_over == [(GPU_PERCENT, V_RAM_PERCENT)]


def test_a_new_gpu_sample_updates_the_bars_only_when_it_changed():
    monitor = PerfMonitor(None, FAST_PERIOD, SLOW_PERIOD)
    shown = []
    monitor.gpu_vals_changed = SimpleNamespace(emit=lambda *values: shown.append(values))

    for _ in range(2):
        monitor._apply_gpu_values(GPU_PERCENT, V_RAM_PERCENT)

    assert shown == [(GPU_PERCENT, V_RAM_PERCENT)]


def test_a_failed_gpu_sample_is_reported_once_and_does_not_stop_the_monitor(monkeypatch, capsys):
    def fail():
        raise RuntimeError('nvidia-smi failed')

    monkeypatch.setattr(widgets, 'gpu_usage', fail, raising=False)
    monitor = PerfMonitor(None, FAST_PERIOD, SLOW_PERIOD)

    for _ in range(3):
        monitor.update_gpu_values()
        assert _wait_for(lambda: not getattr(monitor, '_gpu_sample_pending', True))

    assert capsys.readouterr().out.count('GPU monitor: nvidia-smi failed') == 1
