"""
The raw tiles are in the raw data folder of the sample config: relative to the sample folder (empty: the sample folder
itself, as in the configs written before the key existed) or absolute, e.g. on another, read-only, disk.
"""
from pathlib import Path

import pytest


def set_raw_data_folder(experiment, folder):
    experiment.apply_ui_patch({'sample': {'raw_data_folder': folder}})


def test_by_default_the_raw_data_folder_is_the_sample_folder(experiment, sample_manager, tmp_path):
    assert sample_manager.config['raw_data_folder'] == ''
    assert sample_manager.raw_data_folder == tmp_path


@pytest.mark.parametrize('folder', ['raw', 'raw/stack_1'])
def test_a_relative_raw_data_folder_is_in_the_sample_folder(experiment, sample_manager, tmp_path, folder):
    set_raw_data_folder(experiment, folder)

    assert sample_manager.raw_data_folder == tmp_path / folder


def test_an_absolute_raw_data_folder_is_used_as_it_is(experiment, sample_manager, tmp_path_factory):
    other_disk = tmp_path_factory.mktemp('read_only_disk')
    set_raw_data_folder(experiment, str(other_disk))

    assert sample_manager.raw_data_folder == other_disk
    assert Path(sample_manager.config['raw_data_folder']).is_absolute()  # Kept as given, resolved where used
