"""
Elastix writes to sys.stdout when the operating system can write to it (a terminal, the log file of the GUI). Where
it cannot (io.StringIO, the stdout which an IDE such as Spyder puts in its place), elastix writes where this process
writes. In both cases it runs to its end and its exit code reaches the caller.
"""
import io
import sys

import pytest

from ClearMap.Alignment import Elastix as elastix

EXIT_CODE_OF_THE_FAKE_ELASTIX = 3


class StdoutWithoutFileno:
    """The write-only stream of a plain Python object: it has no fileno at all."""
    def write(self, text):
        return len(text)

    def flush(self):
        pass


@pytest.fixture()
def fake_elastix_command(tmp_path):
    executable = tmp_path / 'elastix'
    executable.write_text(f'#!{sys.executable}\nimport sys\nprint("elastix output")\n'
                          f'sys.exit({EXIT_CODE_OF_THE_FAKE_ELASTIX})\n')
    executable.chmod(0o755)
    return [str(executable)]


def test_a_stdout_which_is_a_file_is_the_output_of_elastix(tmp_path, monkeypatch):
    with open(tmp_path / 'log.txt', 'w') as log_file:
        monkeypatch.setattr(sys, 'stdout', log_file)
        assert elastix._stdout_if_it_is_a_file() is log_file


@pytest.mark.parametrize('stdout', [io.StringIO(), StdoutWithoutFileno()], ids=['fileno_raises', 'no_fileno'])
def test_a_stdout_which_is_not_a_file_is_not_the_output_of_elastix(stdout, monkeypatch):
    monkeypatch.setattr(sys, 'stdout', stdout)
    assert elastix._stdout_if_it_is_a_file() is None


@pytest.mark.parametrize('stdout', [io.StringIO(), StdoutWithoutFileno()], ids=['fileno_raises', 'no_fileno'])
def test_elastix_runs_to_its_end_and_returns_its_exit_code_when_stdout_is_not_a_file(stdout, fake_elastix_command,
                                                                                  monkeypatch):
    monkeypatch.setattr(sys, 'stdout', stdout)
    assert elastix._run_elastix(fake_elastix_command, cancel_token=None) == EXIT_CODE_OF_THE_FAKE_ELASTIX


def test_elastix_writes_to_stdout_when_it_is_a_file(tmp_path, fake_elastix_command, monkeypatch):
    log_path = tmp_path / 'log.txt'
    with open(log_path, 'w') as log_file:
        monkeypatch.setattr(sys, 'stdout', log_file)
        elastix._run_elastix(fake_elastix_command, cancel_token=None)
    assert 'elastix output' in log_path.read_text()


def test_a_missing_elastix_executable_raises_a_clear_error(tmp_path):
    with pytest.raises(elastix.ClearMapRuntimeError, match='failed executing'):
        elastix._run_elastix([str(tmp_path / 'no_such_elastix')], cancel_token=None)
