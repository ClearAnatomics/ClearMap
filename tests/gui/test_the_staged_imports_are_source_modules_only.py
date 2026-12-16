"""
The GUI stages only the ClearMap modules it finds as source files. A compiled module (a Cython .pyx) is imported by the
module which imports it, after that module set up its compilation (pyximport): staged on its own before it, the
compiled module cannot be found when it was not built in place, and the GUI fails to start.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

from ClearMap.gui import pretty_imports

APP_FILE = Path(pretty_imports.__file__).parent / 'app.py'
COMPILED_MODULE = 'ClearMap.ParallelProcessing.DataProcessing.ArrayProcessingCode'
MODULE_COMPILING_IT = 'ClearMap.ParallelProcessing.DataProcessing.ArrayProcessing'


@pytest.fixture()
def staged_modules(monkeypatch):
    """The modules staged when the GUI starts, none imported yet (an earlier test may have imported them)"""
    monkeypatch.setattr(pretty_imports, 'sys', SimpleNamespace(modules={}))
    return [task.module for task in pretty_imports.discover_import_tasks(APP_FILE)]


def test_a_compiled_module_is_not_staged_but_the_module_which_imports_it_is(staged_modules):
    modules = staged_modules

    assert COMPILED_MODULE not in modules
    assert MODULE_COMPILING_IT in modules


def test_every_staged_module_is_a_source_file(staged_modules):
    without_source = [module for module in staged_modules if pretty_imports._module_to_path(module) is None]

    assert without_source == []
