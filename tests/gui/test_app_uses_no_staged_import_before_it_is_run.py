"""
The heavy imports of the GUI (between the ``### SLOW IMPORTS ###`` markers of app.py) run late, through
``run_staged_imports``, so that the splash screen shows their progress. A name they bind does not exist before: a
module-level statement which uses it earlier stops ClearMap at start-up with a NameError.
"""
import ast
from pathlib import Path

import ClearMap.gui

APP_SOURCE = Path(ClearMap.gui.__file__).parent / 'app.py'
STAGED_IMPORTS_START = '### SLOW IMPORTS ###'
STAGED_IMPORTS_END = '### END SLOW IMPORTS ###'


def _line_of(lines, marker):
    return next(number for number, line in enumerate(lines, start=1) if line.strip() == marker)


def test_no_name_of_the_staged_imports_is_used_before_they_are_run():
    source = APP_SOURCE.read_text(encoding='utf-8')
    lines = source.splitlines()
    tree = ast.parse(source)
    start, end = _line_of(lines, STAGED_IMPORTS_START), _line_of(lines, STAGED_IMPORTS_END)
    staged_names = {(alias.asname or alias.name).split('.')[0]
                    for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom)) and start < node.lineno < end
                    for alias in node.names}
    run_line = next(node.lineno for node in tree.body if isinstance(node, ast.Expr)
                    and isinstance(node.value, ast.Call) and getattr(node.value.func, 'id', '') == 'run_staged_imports')
    # The statements run before the staged imports; the bodies of functions run later, when they are called
    statements_before = [node for node in tree.body if node.lineno < run_line
                         and not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    used_before = {(node.id, node.lineno) for statement in statements_before for node in ast.walk(statement)
                   if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in staged_names}

    assert not used_before, f'Used before run_staged_imports (line {run_line}) imports them: {sorted(used_before)}'
