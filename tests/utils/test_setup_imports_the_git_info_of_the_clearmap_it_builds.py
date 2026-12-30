"""
setup.py imports ClearMap.Utils.git_info to stamp the commit in the package it builds: the module of the ClearMap
being built, not of one already installed, and without writing a __pycache__ in the source tree.
Each test runs setup.py in a new Python: in this one, ClearMap is already imported.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

from conftest import SETUP_SCRIPT  # pytest puts this directory on the path

SOURCE_FILES = ('ClearMap/__init__.py', 'ClearMap/_version.py', 'ClearMap/Utils/__init__.py',
                'ClearMap/Utils/git_info.py')
IMPORT_GIT_INFO_WITH_SETUP = """
import importlib.util
spec = importlib.util.spec_from_file_location('clearmap_setup_script', {setup_path!r})
setup_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup_script)
print(setup_script.import_git_info().__file__)
"""


def copy_of_the_source_tree(destination: Path) -> Path:
    """setup.py and the modules git_info needs, as in the source tree"""
    destination.mkdir(parents=True)
    shutil.copy(SETUP_SCRIPT, destination / 'setup.py')
    for relative_path in SOURCE_FILES:
        (destination / relative_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(SETUP_SCRIPT.parent / relative_path, destination / relative_path)
    return destination


def an_installed_clearmap(site_folder: Path) -> Path:
    """An older ClearMap, installed: its git_info is another module"""
    for package_init in ('ClearMap/__init__.py', 'ClearMap/Utils/__init__.py'):
        (site_folder / package_init).parent.mkdir(parents=True, exist_ok=True)
        (site_folder / package_init).write_text('')
    (site_folder / 'ClearMap/Utils/git_info.py').write_text("INSTALLED = True\n")
    return site_folder


def import_git_info_with_setup(source: Path, *, cwd: Path, python_path: Path) -> Path:
    environment = {**os.environ, 'PYTHONPATH': os.pathsep.join([str(python_path), os.environ.get('PYTHONPATH', '')])}
    environment.pop('PYTHONDONTWRITEBYTECODE', None)  # Python would write the __pycache__ without the guard of setup.py
    program = IMPORT_GIT_INFO_WITH_SETUP.format(setup_path=str(source / 'setup.py'))
    result = subprocess.run([sys.executable, '-c', program], cwd=cwd, env=environment, capture_output=True, text=True,
                            check=True)
    return Path(result.stdout.strip().splitlines()[-1])


def test_setup_imports_the_git_info_of_the_clearmap_it_builds_not_of_one_installed(tmp_path):
    source = copy_of_the_source_tree(tmp_path / 'source')
    installed = an_installed_clearmap(tmp_path / 'site-packages')
    elsewhere = tmp_path / 'elsewhere'  # Not the folder of setup.py: it comes after the installed ClearMap on the path
    elsewhere.mkdir()

    git_info_file = import_git_info_with_setup(source, cwd=elsewhere, python_path=installed)

    assert git_info_file == source / 'ClearMap' / 'Utils' / 'git_info.py'


def test_setup_writes_no_pycache_in_the_source_tree(tmp_path):
    source = copy_of_the_source_tree(tmp_path / 'source')

    import_git_info_with_setup(source, cwd=source, python_path=tmp_path)

    assert list((source / 'ClearMap').rglob('__pycache__')) == []  # setup.py is run, not imported: never cached
