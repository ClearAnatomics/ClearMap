"""
The channel aligned with the atlas was given the affine step only by default (#P0027): the samples set up before the
fix keep that config, and nothing showed it outside the advanced settings. The alignment now warns about such a
channel, from the Transform line of its elastix parameter files.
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
    """What the warning uses of a RegistrationProcessor"""
    warn_if_the_atlas_is_aligned_without_a_b_spline_step = \
        RegistrationProcessor.warn_if_the_atlas_is_aligned_without_a_b_spline_step

    def __init__(self, auto_files, fos_files):
        self.config = {'channels': {'auto': {'align_with': 'atlas'}, 'fos': {'align_with': 'auto'}}}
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
