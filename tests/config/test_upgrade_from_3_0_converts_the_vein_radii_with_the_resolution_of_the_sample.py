"""
3.0 wrote the vein radii of the vessel type postprocessing in voxels, 3.1 in µm. The upgrade converts them with the
resolution of the vessels channel of the sample: the upgrade did not give the sample config to the converters, and
every experiment was converted with a fallback resolution instead.
"""
import numpy as np
import pytest

from tests.config.experiment_of_3_0 import (SAMPLE_OF_3_0, VESSELS_RESOLUTION, upgraded_experiment_of_3_0,
                                            vasculature_of_3_0)

RESTRICTIVE_VEIN_RADIUS_IN_VOXELS = 6


def test_the_vein_radii_are_converted_to_micrometers_with_the_resolution_of_the_vessels_channel(tmp_path):
    configs_of_3_0 = {
        'sample_params.cfg': SAMPLE_OF_3_0,
        'vasculature_params.cfg': vasculature_of_3_0({}, is_default=True,
                                                     restrictive_vein_radius=RESTRICTIVE_VEIN_RADIUS_IN_VOXELS)}

    upgraded = upgraded_experiment_of_3_0(tmp_path / 'experiment', configs_of_3_0)

    pre_filtering = upgraded['vasculature']['vessel_type_postprocessing']['pre_filtering']
    assert pre_filtering['restrictive_vein_radius_um'] == pytest.approx(
        RESTRICTIVE_VEIN_RADIUS_IN_VOXELS * np.mean(VESSELS_RESOLUTION), abs=0.01)
