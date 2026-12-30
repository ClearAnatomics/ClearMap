"""
The About dialog shows the commit that ``get_commit_info`` reports (the stamp of the installation, or git), not a
``commit_info.py`` written into the source tree by the installer: it shows ``running_code_details``, which asks
``get_commit_info`` (see ``tests/utils/test_what_runs_is_described.py``).

``ClearMap.gui.app`` builds the application when it is imported, so its source is read instead.
"""
import ast
from pathlib import Path

APP_SOURCE = Path(__file__).resolve().parents[2] / 'ClearMap' / 'gui' / 'app.py'
STALE_COMMIT_MODULE = 'commit_info'


def _imported_names(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            yield node.module or ''
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)


def test_the_about_dialog_does_not_import_a_file_written_at_install_time():
    tree = ast.parse(APP_SOURCE.read_text(encoding='utf-8'))

    stale = [name for name in _imported_names(tree) if name.split('.')[-1] == STALE_COMMIT_MODULE]

    assert not stale, f'app.py imports {stale}: ask ClearMap.Utils.running_code.running_code_details instead'


def test_the_about_dialog_shows_what_runs():
    tree = ast.parse(APP_SOURCE.read_text(encoding='utf-8'))
    about = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == 'display_about')

    imported = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                and node.module == 'ClearMap.Utils.running_code'
                and any(a.name == 'running_code_details' for a in node.names)]
    called = [node for node in ast.walk(about) if isinstance(node, ast.Call)
              and getattr(node.func, 'id', None) == 'running_code_details']

    assert imported and called
