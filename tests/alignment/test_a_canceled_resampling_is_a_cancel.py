"""
The resampling runs in threads, which cannot be killed: the Abort button found the thread pool on the workspace and
shut it down, and the CancelledError of the dropped slices reached the GUI as a failure. The pool now registers with
the cancel token of the processor: a cancel drops the slices not started, the running ones finish, and the
resampling raises CanceledProcessing.
"""
import time

import numpy as np
import pytest

from ClearMap.Utils.exceptions import CanceledProcessing
from ClearMap.Utils.utilities import CancelToken

SLICE_DURATION = 0.1  # s
N_SLICES = 60  # 6 s for all the slices on 2 threads (the chunks of 10 slices: 1 s each)
TIME_TO_STOP = 2.5  # s: the running chunks finish


@pytest.fixture()
def slow_resampling(monkeypatch):
    resampling = pytest.importorskip('ClearMap.Alignment.Resampling')
    resample_slice = resampling._resample_2d

    def slow_resample_slice(*args, **kwargs):
        time.sleep(SLICE_DURATION)
        return resample_slice(*args, **kwargs)

    monkeypatch.setattr(resampling, '_resample_2d', slow_resample_slice)  # Looked up when the resampling starts
    return resampling


def test_a_resampling_started_after_a_cancel_stops_canceled(slow_resampling, tmp_path):
    original = tmp_path / 'original.npy'
    np.save(original, np.ones((N_SLICES, 8, 8), dtype='uint16'))
    token = CancelToken()
    token.cancel()  # Abort pressed between two steps

    start = time.monotonic()
    with pytest.raises(CanceledProcessing, match='resampling was canceled'):
        slow_resampling.resample(str(original), resampled=str(tmp_path / 'resampled.npy'),
                                 original_resolution=(1, 1, 1), resampled_resolution=(1, 2, 2), processes=2,
                                 cancel_token=token)

    assert time.monotonic() - start < TIME_TO_STOP
