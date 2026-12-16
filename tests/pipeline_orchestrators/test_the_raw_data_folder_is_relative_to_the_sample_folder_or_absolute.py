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


def test_the_workspace_folders_are_its_folders_in_the_sample_folder_but_the_raw_one(experiment, sample_manager,
                                                                                     tmp_path):
    layout = dict(sample_manager.workspace.resource_type_to_folder, atlas='atlas_files')
    sample_manager.set_resource_type_to_folder(layout, migrate=True)

    folders = sample_manager.workspace_folders

    assert tmp_path / 'atlas_files' in folders  # The layout of this workspace, not the default one
    assert tmp_path / 'config_snapshots' in folders
    assert tmp_path not in folders  # The resources kept in the sample folder itself, the raw data among them


def test_a_raw_folder_of_the_workspace_is_not_one_of_its_own_folders(sample_manager, tmp_path):
    sample_manager.resource_type_to_folder = {'raw': 'raw_tiles', 'atlas': 'atlas', 'logs': ''}

    assert sample_manager.workspace_folders == [tmp_path / 'atlas']
