"""
The "Channel data import" dialog opened each time the path field of a channel lost focus, e.g. when the user switched
to the file explorer to copy the rest of the path (#P0025): every commit of a path reset the once-per-session guard and
prompted. The prompt now runs once the experiment is loaded only (end_hydration); Run stitching and the "Convert to
ClearMap format" button of a channel prepare the data later.

``ClearMap.gui.app`` builds the application when it is imported, so its source is read instead.
"""
import ast
from pathlib import Path

APP_SOURCE = Path(__file__).resolve().parents[2] / 'ClearMap' / 'gui' / 'app.py'
PROMPT_METHOD_NAME = '_trigger_raw_data_preparation'


def _methods_calling(tree, method_name):
    """The names of the functions of the tree which call self.<method_name>()"""
    callers = set()
    for function in ast.walk(tree):
        if isinstance(function, ast.FunctionDef):
            for node in ast.walk(function):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == method_name):
                    callers.add(function.name)
    return callers


def test_the_data_import_is_prompted_once_the_experiment_is_loaded_only():
    tree = ast.parse(APP_SOURCE.read_text(encoding='utf-8'))

    assert _methods_calling(tree, PROMPT_METHOD_NAME) == {'end_hydration'}
