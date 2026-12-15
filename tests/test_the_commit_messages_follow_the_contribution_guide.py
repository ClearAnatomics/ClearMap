"""
.githooks/commit-msg checks the commit messages of CONTRIBUTING.md, locally (core.hooksPath) and on every commit of a
pull request (.github/workflows/commit-messages.yml).
"""
import shutil
import subprocess
from pathlib import Path

import pytest

HOOK_PATH = Path(__file__).parents[1] / '.githooks' / 'commit-msg'
GOOD_SUBJECT = 'BUGFIX: group analysis; the error lists the density map of each sample'

pytestmark = pytest.mark.skipif(shutil.which('bash') is None, reason='the hook is a bash script')


def hook_accepts(message, tmp_path):
    message_file = tmp_path / 'COMMIT_EDITMSG'
    message_file.write_text(message, encoding='utf-8')
    return subprocess.run(['bash', str(HOOK_PATH), str(message_file)], capture_output=True).returncode == 0


@pytest.mark.parametrize('message', [
    GOOD_SUBJECT,
    f'{GOOD_SUBJECT}\n\nThe cause, the fix.\n',
    f'{GOOD_SUBJECT}\n# A comment of git, longer than the limit {"x" * 120}\n',
    "Merge branch 'v3.1.x' into v3.2.x",
    'Revert "BUGFIX: io; anything"',
    f'{GOOD_SUBJECT}\n\nCo-Authored-By: Claude <noreply@anthropic.com>',  # The person stays responsible
])
def test_the_hook_accepts(message, tmp_path):
    assert hook_accepts(message, tmp_path)


@pytest.mark.parametrize('message', [
    'Fix the error message',
    'FIX: group analysis; the error lists each map',  # Not a prefix
    'BUGFIX: the error lists each map',  # No area
    'BUGFIX: group analysis; the error lists each map → per sample',
    'BUGFIX: group analysis; ' + 'x' * 120,
    f'{GOOD_SUBJECT}\n\n{"x" * 121}',
    f'{GOOD_SUBJECT}\n\nClaude-Session: https://claude.ai/code/session_0',
])
def test_the_hook_refuses(message, tmp_path):
    assert not hook_accepts(message, tmp_path)
