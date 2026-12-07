"""
check_colocalization_prerequisites tested the path of the aligned cells table with ``path.exists``, the method itself,
which is always true: a channel whose table was missing (atlas_align not run) was reported ready.
"""
from pathlib import Path

import pytest

colocalization_script = pytest.importorskip('ClearMap.Scripts.colocalization')

CHANNEL = 'fos'


class ExistingShape:
    def exists(self):
        return True

    def dtype(self):
        return 'bool'


class FakeCellDetector:
    """What the check uses of a CellDetector: the shape asset (present) and the path of the feather table"""
    feather_path = None

    def __init__(self, sample_manager, **kwargs):
        pass

    def get(self, asset_type, channel, asset_sub_type=None):
        return ExistingShape()

    def get_path(self, asset_type, channel, extension=None):
        return self.feather_path


def test_a_channel_without_its_aligned_cells_table_is_not_ready(tmp_path, monkeypatch):
    FakeCellDetector.feather_path = Path(tmp_path / 'fos_cells.feather')  # Never written
    monkeypatch.setattr(colocalization_script, 'CellDetector', FakeCellDetector)
    sample_manager = type('FakeSampleManager', (), {'channels_to_detect': [CHANNEL], 'cfg_coordinator': None})()

    results = colocalization_script.check_colocalization_prerequisites(sample_manager, registration_processor=None)

    assert results[CHANNEL] == (False, 'Aligned cells table (.feather) missing — run atlas_align() first')
