"""
A predicate method used without its call (``if path.exists:``) is the bound method, always true: the missing file is
never seen. Path.exists, Source.exists and Asset.exists are methods; ClearMap calls them. Two guards:
- by name: in ClearMap, `exists`, `is_file`, `is_dir` and their kind are always called;
- by type: mypy's truthy-function check, for any function or method in a truth test (e.g. ``if manager.has_npy:``),
  wherever the types are known.
"""
import ast
import subprocess
import sys
from pathlib import Path

import pytest

CLEARMAP_FOLDER = Path(__file__).resolve().parents[2] / 'ClearMap'
UNMAINTAINED_FOLDER_NAMES = ('_Todo', '_Old', 'External')
PREDICATE_METHOD_NAMES = {'exists', 'is_file', 'is_dir', 'is_symlink', 'is_absolute', 'is_mount',
                          'isfile', 'isdir', 'isabs', 'islink'}
TRUTHY_FUNCTION_ERROR_CODE = '[truthy-function]'


def _maintained_modules():
    return [path for path in sorted(CLEARMAP_FOLDER.rglob('*.py'))
            if not any(part in UNMAINTAINED_FOLDER_NAMES for part in path.parts)]


def _uncalled_predicates(path):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    return [f'{path.relative_to(CLEARMAP_FOLDER.parent)}:{node.lineno}: {ast.unparse(node)}'
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr in PREDICATE_METHOD_NAMES and id(node) not in called]


def test_clearmap_calls_its_predicate_methods():
    uncalled = [site for path in _maintained_modules() for site in _uncalled_predicates(path)]

    assert uncalled == [], 'Call these predicate methods (e.g. asset.exists()):\n' + '\n'.join(uncalled)


def test_no_function_is_tested_for_truth_without_its_call(request):
    pytest.importorskip('mypy')
    cache_folder = request.config.cache.mkdir('mypy')  # A first run takes about 20 s, the next ones less than 1 s

    unmaintained_folders = f'({"|".join(UNMAINTAINED_FOLDER_NAMES)})/'
    # In a process of its own: mypy in the test process changes when garbage is collected for the other tests
    mypy_run = subprocess.run([sys.executable, '-m', 'mypy', str(CLEARMAP_FOLDER), '--check-untyped-defs',
                               '--ignore-missing-imports', '--follow-imports=silent', '--no-error-summary',
                               '--cache-dir', str(cache_folder), '--exclude', unmaintained_folders],
                              capture_output=True, text=True, check=False)

    truthy_functions = [line for line in mypy_run.stdout.splitlines() if line.endswith(TRUTHY_FUNCTION_ERROR_CODE)]
    assert truthy_functions == [], 'Call these functions:\n' + '\n'.join(truthy_functions)
