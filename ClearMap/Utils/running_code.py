"""
Which ClearMap runs, for the About dialog, the error dialog, the console and the logs: the version and folder of the
ClearMap package Python imported, its commit, and the Python which runs it. It is read from the code which runs, not
from what was downloaded or meant to be installed: an older install, in another environment or started by an old menu
entry, shows here.

The home folder is written ~: the description is unambiguous on the machine and does not show the user name.
"""
import functools
import platform
import re
import sys
from pathlib import Path

from ClearMap._version import __version__
from ClearMap.Utils.git_info import PACKAGE_DIRECTORY, get_commit_info


@functools.cache  # What runs is what was imported at start-up: a git pull while ClearMap runs does not change it
def running_code_details() -> str:
    """The commit and folder of the ClearMap which runs, and the Python which runs it"""
    commit_info = get_commit_info(PACKAGE_DIRECTORY)
    commit = 'unknown commit' if commit_info is None else f'commit {commit_info}'
    return (f'{commit}, from {collapse_user(PACKAGE_DIRECTORY)}, '
            f'Python {platform.python_version()} at {collapse_user(sys.executable)}')


def running_code_description() -> str:
    """The version, commit and folder of the ClearMap which runs, and the Python which runs it"""
    return f'ClearMap {__version__}, {running_code_details()}'


def collapse_user(text) -> str:
    """The path, or every path in the text (e.g. a traceback), with the home folder written ~"""
    home = re.escape(str(Path.home()))
    home_folder_pattern = rf'{home}(?![\w.-])'  # Not followed by more of a folder name: /home/jdoe2 is not /home/jdoe
    return re.sub(home_folder_pattern, '~', str(text))
