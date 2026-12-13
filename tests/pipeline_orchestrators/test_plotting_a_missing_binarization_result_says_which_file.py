"""
Plotting the results of the vessel binarization checked that each file exists with ``path.exists``, the method itself,
which is always true: a missing file went on to the plot, which failed on it. It now stops first, naming the file.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

from ClearMap.Utils.exceptions import MissingRequirementException
from ClearMap.pipeline_orchestrators.tube_map import BinaryVesselProcessor

CHANNEL = 'vessels'


class FakeSteps:
    """The steps of a channel whose binary is missing"""

    def __init__(self, missing_binary: Path):
        self._missing_binary = missing_binary

    def get_asset(self, step, step_back=False):
        return SimpleNamespace(path=self._missing_binary)


class FakeBinaryVesselProcessor:
    """What plot_results uses of a BinaryVesselProcessor: the steps of its channels"""
    plot_results = BinaryVesselProcessor.plot_results

    def __init__(self, missing_binary: Path):
        self.steps = {CHANNEL: FakeSteps(missing_binary)}


def test_plotting_a_binarization_result_which_does_not_exist_names_its_file(tmp_path):
    missing_binary = tmp_path / 'vessels_binary.npy'
    processor = FakeBinaryVesselProcessor(missing_binary)

    with pytest.raises(MissingRequirementException, match=f'File {missing_binary} not found'):
        processor.plot_results(['binary'], channels=[CHANNEL])
