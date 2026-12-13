"""
The alignments of the stitching ran their pairs with ``executor.map`` in a ``with`` block: the error of a pair was
raised once every other pair was aligned (about 50 minutes for the wobbly alignment of #P0016). A pair which fails
now stops the alignment at once, with its own error.
"""
import time
from types import SimpleNamespace

import pytest

from ClearMap.Alignment.Stitching import stitching_rigid, stitching_wobbly

N_PROCESSES = 2
N_PAIRS = 8
PAIR_DURATION = 2  # s. All the pairs take N_PAIRS / N_PROCESSES * PAIR_DURATION = 8 s
FAILING_PAIR = 1
TIME_TO_STOP = 1.5  # s. Well under one pair: the other pairs were stopped, not waited for


class _Layout:
    """The part of a layout the alignments use before calling the function which aligns a pair"""
    axis = 2
    ndim = 3

    def __init__(self):
        self.alignments = [SimpleNamespace(pre=SimpleNamespace(index=i), post=SimpleNamespace(index=i + 1))
                           for i in range(N_PAIRS)]

    @property
    def n_alignments(self):
        return len(self.alignments)

    def sources_as_virtual(self):
        pass


def _align_one_pair_or_fail(pre, post, *args, **kwargs):
    if pre.index == FAILING_PAIR:
        time.sleep(0.2)
        raise RuntimeError(f'pair {pre.index} failed')
    time.sleep(PAIR_DURATION)
    return None


def _align_wobbly(layout):
    stitching_wobbly.align_layout(layout, processes=N_PROCESSES)


def _align_rigid(layout):
    stitching_rigid.align_layout_rigid_mip(layout, processes=N_PROCESSES)


@pytest.mark.parametrize('module, pair_function, align', [
    (stitching_wobbly, 'align_wobbly_axis', _align_wobbly),
    (stitching_rigid, '_align_layout_ridgid_mip', _align_rigid),
], ids=['wobbly', 'rigid'])
def test_a_failed_pair_stops_the_alignment_at_once_with_its_error(monkeypatch, module, pair_function, align):
    monkeypatch.setattr(module, pair_function, _align_one_pair_or_fail)  # Looked up when the alignment starts

    start = time.monotonic()
    with pytest.raises(RuntimeError, match=f'pair {FAILING_PAIR} failed'):
        align(_Layout())

    assert time.monotonic() - start < TIME_TO_STOP
