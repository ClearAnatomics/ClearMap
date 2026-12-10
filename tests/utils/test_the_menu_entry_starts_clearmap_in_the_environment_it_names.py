"""
The menu entry written by install_gui.sh runs start_gui.sh with the conda environment the installer created, which
start_gui.sh activates before it runs the clearmap-ui command of setup.py. Without an environment, or with one which
does not exist, it starts nothing and says why in its log: another install of ClearMap could start instead.
"""
import os
import stat
import subprocess
from pathlib import Path

import pytest

START_GUI_SCRIPT = Path(__file__).resolve().parents[2] / 'start_gui.sh'
STARTUP_LOG = Path('/tmp/clearmap_startup.log')  # Written by start_gui.sh
ENVIRONMENTS = ('base', 'ClearMap3.1', 'ClearMap3.1x')
# What `conda shell.bash hook` defines, recording the calls: the environments, activate and deactivate
CONDA_FUNCTION = """
conda() {
  case "$1" in
    env) printf '# conda environments:\\n#\\n'; for env in %s; do echo "$env  /opt/conda/envs/$env"; done ;;
    activate) echo "activate $2" >> "$CALLS"; export PATH="$STAND_INS:$PATH" ;;
    deactivate) echo 'deactivate' >> "$CALLS" ;;
  esac
}
""" % ' '.join(ENVIRONMENTS)


@pytest.fixture
def install(tmp_path):
    """The install folder of start_gui.sh (its conda_init.sh), and a clearmap-ui of the environment"""
    (tmp_path / 'conda_init.sh').write_text(CONDA_FUNCTION)
    stand_ins = tmp_path / 'env_bin'
    stand_ins.mkdir()
    command = stand_ins / 'clearmap-ui'
    command.write_text('#!/bin/bash\necho clearmap-ui >> "$CALLS"\n')
    command.chmod(command.stat().st_mode | stat.S_IXUSR)
    return tmp_path


def start_gui(install, *arguments):
    calls = install / 'calls.txt'
    calls.touch()
    environment = {**os.environ, 'CALLS': str(calls), 'STAND_INS': str(install / 'env_bin')}
    result = subprocess.run(['bash', str(START_GUI_SCRIPT), str(install), *arguments], env=environment,
                            capture_output=True, text=True, check=False)
    return result.returncode, calls.read_text().splitlines()


def test_the_menu_entry_starts_clearmap_ui_in_the_environment_it_names(install):
    assert start_gui(install, 'ClearMap3.1') == (0, ['activate ClearMap3.1', 'clearmap-ui', 'deactivate'])


def test_an_environment_which_does_not_exist_is_reported_without_starting_anything(install):
    assert start_gui(install, 'ClearMap3') == (1, [])  # A prefix of existing names is not one of them
    assert 'No conda environment named ClearMap3' in STARTUP_LOG.read_text()


def test_a_menu_entry_of_an_older_install_which_names_no_environment_says_to_install_again(install):
    assert start_gui(install) == (1, [])
    assert 'run install_gui.sh again' in STARTUP_LOG.read_text()
