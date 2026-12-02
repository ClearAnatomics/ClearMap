"""
The queries to the driver run nvidia-smi directly (no shell), so that a path with a space or a quote in it is
a path and not a broken command. They are tested with a real program named nvidia-smi found through the PATH.
"""
import os
import stat
import subprocess

import pytest

from ClearMap.Utils import nvidia_utils

FAKE_NVIDIA_SMI = """#!/bin/sh
echo "$@" > "$(dirname "$0")/arguments.txt"
echo "1024, 24576, 7"
"""


@pytest.fixture
def fake_nvidia_smi(tmp_path, monkeypatch):
    """A nvidia-smi which records its arguments and answers like a GPU with 1024 of 24576 MiB used"""
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    program = bin_dir / 'nvidia-smi'
    program.write_text(FAKE_NVIDIA_SMI)
    program.chmod(program.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv('PATH', f'{bin_dir}{os.pathsep}{os.environ["PATH"]}')
    return bin_dir


def _arguments_received(fake_dir):
    return (fake_dir / 'arguments.txt').read_text().split()


def test_a_query_asks_for_one_property_without_units_by_default(fake_nvidia_smi):
    nvidia_utils.smi_query('memory.free')

    assert _arguments_received(fake_nvidia_smi) == ['--query-gpu=memory.free', '--format=noheader,csv,nounits']


def test_a_query_keeps_the_units_when_asked(fake_nvidia_smi):
    nvidia_utils.smi_query('utilization.gpu', units=True)

    assert _arguments_received(fake_nvidia_smi) == ['--query-gpu=utilization.gpu', '--format=noheader,csv']


def test_the_gpu_usage_comes_from_one_query(fake_nvidia_smi):
    assert nvidia_utils.gpu_usage() == (7, 4)  # 1024 of 24576 MiB used: 4 %
    assert _arguments_received(fake_nvidia_smi) == ['--query-gpu=memory.used,memory.total,utilization.gpu',
                                                    '--format=noheader,csv,nounits']


def test_a_query_to_a_driver_which_does_not_answer_times_out(fake_nvidia_smi, monkeypatch):
    program = fake_nvidia_smi / 'nvidia-smi'
    program.write_text('#!/bin/sh\nsleep 30\n')  # A broken driver can hang instead of failing
    monkeypatch.setattr(nvidia_utils, 'NVIDIA_SMI_TIMEOUT_S', 0.5)

    with pytest.raises(subprocess.TimeoutExpired):
        nvidia_utils.smi_query('memory.free')
