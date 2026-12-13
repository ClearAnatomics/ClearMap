"""
The progress bar of an alignment counts the iterations of the B-spline step when the alignment has one. The check
looked for the string 'bspline' among the names of the parameter files ('bspline' in ['align_affine.txt',
'align_bspline.txt']), which is always False: the bar always counted the affine step only.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

import ClearMap.Settings as settings
from ClearMap.pipeline_orchestrators import registration_orchestrator
from ClearMap.pipeline_orchestrators.registration_orchestrator import RegistrationProcessor

ALIGNMENT_FILES_FOLDER = Path(settings.resources_path) / 'Alignment'


class FakeRegistrationProcessor:
    """What align_channel uses of a RegistrationProcessor; records the progress it prepares"""
    align_channel = RegistrationProcessor.align_channel
    _RegistrationProcessor__bspline_registration_re = 'B-spline iterations'
    _RegistrationProcessor__affine_registration_re = 'affine iterations'

    def __init__(self, params_files):
        self.config = {'channels': {'auto': {'align_with': 'atlas', 'moving_channel': 'other',
                                             'params_files': params_files,
                                             'landmarks_weights': [0] * len(params_files)}}}
        self.registration_params_files = {'auto': [ALIGNMENT_FILES_FOLDER / name for name in params_files]}
        self.cancel_token = None
        self.stopped = False
        self.progress_patterns = []

    def get_fixed_moving_channels(self, channel):
        return channel, 'atlas'

    def prepare_watcher_for_substep(self, n_steps, pattern, title):
        self.progress_patterns.append(pattern)

    def get_moving_image(self, channel):
        return SimpleNamespace(existing_path='atlas.tif')

    def get_fixed_image(self, channel):
        return SimpleNamespace(existing_path='auto.tif')

    def get_elx_asset(self, asset_type, channel):
        return SimpleNamespace(path=Path('auto_to_atlas') / 'result.1.mhd')


@pytest.mark.parametrize('params_files, expected_pattern', [
    (['align_affine.txt', 'align_bspline.txt'], 'B-spline iterations'),
    (['align_affine.txt'], 'affine iterations'),
], ids=['affine and B-spline', 'affine only'])
def test_the_progress_of_an_alignment_counts_its_b_spline_step_if_it_has_one(monkeypatch, params_files,
                                                                            expected_pattern):
    monkeypatch.setattr(registration_orchestrator.elastix, 'align_from_dict', lambda *args, **kwargs: None)
    processor = FakeRegistrationProcessor(params_files)

    processor.align_channel('auto')

    assert processor.progress_patterns == [expected_pattern]
