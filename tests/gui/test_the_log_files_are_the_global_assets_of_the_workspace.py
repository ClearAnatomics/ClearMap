"""
The GUI writes its log files where the workspace says (its global assets), not at file names of its own: one place
names them (GLOBAL_ASSETS_TYPES_CONFIG). The group tab's results folder gets its logs the same way.

``ClearMap.gui.app`` builds the application when it is imported, so the sources are read instead.
"""
import ast
from pathlib import Path

GUI_FOLDER = Path(__file__).resolve().parents[2] / 'ClearMap' / 'gui'
LOG_ASSET_TYPES = {'info', 'progress', 'error'}
LOG_FILE_EXTENSIONS = ('.log', '.html')


def _function(module_name, function_name):
    tree = ast.parse((GUI_FOLDER / module_name).read_text(encoding='utf-8'))
    return next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == function_name)


def _global_assets_asked_for(function):
    """The asset types of the calls get(<type>, channel=None) in the function"""
    asked = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'get':
            keywords = {keyword.arg: keyword.value for keyword in node.keywords}
            channel = keywords.get('channel')
            if isinstance(channel, ast.Constant) and channel.value is None and node.args:
                asked.add(node.args[0].value)
    return asked


def _calls_to(function, method_name):
    return [node for node in ast.walk(function)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == method_name]


def _log_file_names(function):
    return [node.value for node in ast.walk(function)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
            and node.value.endswith(LOG_FILE_EXTENSIONS)]


def test_the_logs_are_opened_at_the_paths_of_the_global_assets():
    assert _global_assets_asked_for(_function('app.py', 'setup_loggers')) == LOG_ASSET_TYPES


def test_the_results_folder_of_a_group_gets_its_logs_from_the_same_place():
    setup_results_folder = _function('tabs_interfaces.py', 'setup_results_folder')

    assert len(_calls_to(setup_results_folder, 'setup_loggers')) == 1
    assert _log_file_names(setup_results_folder) == []


def test_the_gui_names_no_log_file_itself():
    assert _log_file_names(_function('app.py', 'setup_loggers')) == []
