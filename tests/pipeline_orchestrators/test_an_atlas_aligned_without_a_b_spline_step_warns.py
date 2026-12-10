"""
The channel aligned with the atlas was given the affine step only by default (#P0027): the samples set up before the
fix keep that config, and nothing showed it outside the advanced settings. The alignment now warns about such a
channel, from the Transform line of its elastix parameter files; the processor lists them, and gives their files with
the B-spline step of the default files added (the GUI asks before the alignment).
"""
import warnings
from pathlib import Path

import pytest

import ClearMap.Settings as settings
from ClearMap.Alignment.Elastix import uses_b_spline_transform
from ClearMap.Utils.exceptions import AtlasAlignedWithoutBSplineWarning
from ClearMap.pipeline_orchestrators.registration_orchestrator import RegistrationProcessor

ALIGNMENT_FILES_FOLDER = Path(settings.resources_path) / 'Alignment'
AFFINE = ALIGNMENT_FILES_FOLDER / 'align_affine.txt'
B_SPLINE = ALIGNMENT_FILES_FOLDER / 'align_bspline.txt'


class FakeRegistrationProcessor:
    """What the warning and the B-spline step use of a RegistrationProcessor"""
    channels_aligned_with_the_atlas_without_a_b_spline_step = \
        RegistrationProcessor.channels_aligned_with_the_atlas_without_a_b_spline_step
    warn_if_the_atlas_is_aligned_without_a_b_spline_step = \
        RegistrationProcessor.warn_if_the_atlas_is_aligned_without_a_b_spline_step
    alignment_files_extended_with_the_b_spline_step = \
        RegistrationProcessor.alignment_files_extended_with_the_b_spline_step
    alignment_files_folder = ALIGNMENT_FILES_FOLDER

    def __init__(self, auto_files, fos_files, *, auto_landmarks_weights=None, sample_manager=None):
        self.sample_manager = sample_manager  # Only to read the default files
        auto_names = [path.name for path in auto_files]
        self.config = {'channels': {
            'auto': {'align_with': 'atlas', 'params_files': auto_names,
                     'landmarks_weights': auto_landmarks_weights or [0] * len(auto_names)},
            'fos': {'align_with': 'auto', 'params_files': [path.name for path in fos_files],
                    'landmarks_weights': [0] * len(fos_files)}}}
        self.channels_to_register = ['auto', 'fos']
        self.registration_params_files = {'auto': auto_files, 'fos': fos_files}


def test_the_shipped_b_spline_file_has_a_b_spline_step_and_the_affine_one_has_none():
    assert uses_b_spline_transform([AFFINE, B_SPLINE])
    assert not uses_b_spline_transform([AFFINE])


def test_a_recursive_b_spline_step_is_a_b_spline_step(tmp_path):
    parameter_file = tmp_path / 'my_non_rigid.txt'
    parameter_file.write_text('(Registration "MultiResolutionRegistration")\n(Transform "RecursiveBSplineTransform")\n')

    assert uses_b_spline_transform([parameter_file])


def test_an_atlas_aligned_with_the_affine_step_only_warns_naming_the_channel_and_its_files():
    processor = FakeRegistrationProcessor(auto_files=[AFFINE], fos_files=[AFFINE])

    with pytest.warns(AtlasAlignedWithoutBSplineWarning, match=r"'auto' is aligned with the atlas without a B-spline "
                                                               r"step \(parameter files: align_affine.txt\)"):
        processor.warn_if_the_atlas_is_aligned_without_a_b_spline_step()


def test_an_atlas_aligned_with_a_b_spline_step_and_other_channels_with_the_affine_one_do_not_warn():
    processor = FakeRegistrationProcessor(auto_files=[AFFINE, B_SPLINE], fos_files=[AFFINE])

    with warnings.catch_warnings():
        warnings.simplefilter('error', AtlasAlignedWithoutBSplineWarning)
        processor.warn_if_the_atlas_is_aligned_without_a_b_spline_step()


def test_the_channels_aligned_with_the_atlas_without_a_b_spline_step_are_listed():
    assert FakeRegistrationProcessor(auto_files=[AFFINE], fos_files=[AFFINE]) \
        .channels_aligned_with_the_atlas_without_a_b_spline_step() == ['auto']
    assert FakeRegistrationProcessor(auto_files=[AFFINE, B_SPLINE], fos_files=[AFFINE]) \
        .channels_aligned_with_the_atlas_without_a_b_spline_step() == []


def test_adding_the_b_spline_step_appends_the_b_spline_file_of_the_atlas_defaults_with_a_landmarks_weight_of_0(
        sample_manager):
    processor = FakeRegistrationProcessor(auto_files=[AFFINE], fos_files=[AFFINE], auto_landmarks_weights=[30],
                                          sample_manager=sample_manager)

    assert processor.alignment_files_extended_with_the_b_spline_step('auto') == {
        'params_files': ['align_affine.txt', 'align_bspline.txt'], 'landmarks_weights': [30, 0]}


def test_adding_the_b_spline_step_keeps_the_files_set_by_hand_and_a_b_spline_step_already_there(sample_manager,
                                                                                                  tmp_path):
    my_affine = tmp_path / 'my_affine.txt'
    processor = FakeRegistrationProcessor(auto_files=[my_affine], fos_files=[AFFINE], sample_manager=sample_manager)
    assert processor.alignment_files_extended_with_the_b_spline_step('auto')['params_files'] == ['my_affine.txt',
                                                                                       'align_bspline.txt']

    processor = FakeRegistrationProcessor(auto_files=[AFFINE, B_SPLINE], fos_files=[AFFINE],
                                          sample_manager=sample_manager)
    assert processor.alignment_files_extended_with_the_b_spline_step('auto')['params_files'] == ['align_affine.txt',
                                                                                       'align_bspline.txt']
