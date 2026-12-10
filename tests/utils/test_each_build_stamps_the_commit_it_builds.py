"""
``python setup.py install`` builds ClearMap in ``build/lib``, which stays between installs, then copies it: each build
must write the commit it builds, not leave the stamp of an earlier one (the About dialog would show an old commit).
"""
import pytest
from setuptools import Distribution

from ClearMap.Utils.git_info import CommitInfo, PACKAGE_DIRECTORY, get_commit_info, write_commit_stamp
from conftest import SETUP_SCRIPT  # pytest puts this directory on the path

AN_EARLIER_COMMIT = CommitInfo('0123456789abcdef0123456789abcdef01234567', '2026-06-01', 'v3.1.x', tag='v3.1.4')


def test_a_build_replaces_the_stamp_left_by_an_earlier_build(setup_script, tmp_path, monkeypatch):
    commit_built = get_commit_info(PACKAGE_DIRECTORY)
    if commit_built is None:
        pytest.skip('ClearMap does not run from a git clone here: there is no commit to build')
    built_package = tmp_path / 'build' / 'lib' / 'ClearMap'
    built_package.mkdir(parents=True)
    write_commit_stamp(AN_EARLIER_COMMIT, built_package)
    monkeypatch.chdir(SETUP_SCRIPT.parent)  # build_py finds the packages from the folder of setup.py
    distribution = Distribution({'name': 'ClearMap', 'script_name': str(SETUP_SCRIPT), 'packages': ['ClearMap'],
                                 'cmdclass': {'build_py': setup_script.build_py_with_commit_stamp}})
    distribution.get_command_obj('build_py').build_lib = str(built_package.parent)

    distribution.run_command('build_py')

    assert get_commit_info(built_package) == commit_built
