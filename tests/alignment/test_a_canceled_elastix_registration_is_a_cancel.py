"""
The Abort button terminated elastix through the process stored on the workspace, and raised CanceledProcessing in the
GUI thread, the thread of the button. Elastix now registers with the cancel token of the processor: a cancel
terminates it, and the registration raises CanceledProcessing in its own thread, not ElastixFailedError for a result
which a cancel cut short.
"""
import sys
import threading
import time

import pytest

from ClearMap.Alignment import Elastix as elastix
from ClearMap.Utils.exceptions import CanceledProcessing, ClearMapDeprecationError
from ClearMap.Utils.utilities import CancelToken

REGISTRATION_DURATION = 30  # s
TIME_TO_STOP = 2  # s

SLOW_ELASTIX_SOURCE = f'''#!{sys.executable}
"""Fake elastix which takes its time"""
import time
time.sleep({REGISTRATION_DURATION})
'''


@pytest.fixture()
def slow_elastix(tmp_path, monkeypatch):
    executable = tmp_path / 'elastix'
    executable.write_text(SLOW_ELASTIX_SOURCE)
    executable.chmod(0o755)
    monkeypatch.setattr(elastix, 'elastix_binary', str(executable))
    monkeypatch.setattr(elastix, 'initialized', True)

    def run(**kwargs):
        return elastix.align(fixed_image=str(tmp_path / 'fos_resampled.tif'),
                             moving_image=str(tmp_path / 'auto_resampled.tif'),
                             parameter_files=[str(tmp_path / 'align_affine.txt')],
                             result_directory=str(tmp_path / 'auto_to_fos'), processes=1,
                             check_alignment_success=True, **kwargs)
    return run


def test_a_cancel_terminates_elastix_and_the_registration_stops_canceled(slow_elastix):
    token = CancelToken()
    threading.Timer(0.5, token.cancel).start()  # The Abort button, from its own thread

    start = time.monotonic()
    with pytest.raises(CanceledProcessing, match='registration was canceled'):
        slow_elastix(cancel_token=token)

    assert time.monotonic() - start < TIME_TO_STOP


def test_the_workspace_is_refused_with_its_replacement(slow_elastix):
    with pytest.raises(ClearMapDeprecationError, match="align: the 'workspace' argument was removed"):
        slow_elastix(workspace=object())
