"""
ClearMap 3.0 wrote the moving_channel of a channel acquired with its partner as 'intrinsically aligned', with a space.
The upgrade to 3.1 writes it as 3.1 does: an experiment upgraded with the old spelling could not be opened, its
registration config failed the schema validation.
"""
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator as Validator

from ClearMap.config.convert_config_versions import convert_registration_3_0_to_3_1
from ClearMap.config.registration_channels import INTRINSICALLY_ALIGNED

REGISTRATION_CONFIG_OF_3_0 = """clearmap_version = '3.0.0'

verbose = True
[atlas]
    id = 'ABA 2017 - adult mouse - 25µm'
    structure_tree_id = 'ABA json 2022'
    align_files_folder = 'Alignment'
[channels]
    [[autofluorescence]]
        resample = True
        resampled_resolution = (25, 25, 25)
        align_with = 'atlas'
        moving_channel = 'atlas'
        params_files = ['align_affine.txt', 'align_bspline.txt']
        landmarks_weights = [0, 0]
    [[vasc]]
        resample = True
        resampled_resolution = (25, 25, 25)
        align_with = 'autofluorescence'
        moving_channel = 'intrinsically aligned'
        params_files = ['align_affine.txt']
        landmarks_weights = [0]
    [[cfos]]
        resample = True
        resampled_resolution = (25, 25, 25)
        align_with = 'autofluorescence'
        moving_channel = 'autofluorescence'
        params_files = ['align_affine.txt']
        landmarks_weights = [0]
"""


def registration_config_upgraded_from_3_0(experiment_folder: Path) -> dict:
    experiment_folder.mkdir()
    config_of_3_0 = experiment_folder / 'registration_params.cfg'
    config_of_3_0.write_text(REGISTRATION_CONFIG_OF_3_0, encoding='utf-8')
    upgraded_path = convert_registration_3_0_to_3_1(config_of_3_0)
    return yaml.safe_load(Path(upgraded_path).read_text(encoding='utf-8'))


def test_a_channel_acquired_with_its_partner_in_3_0_is_intrinsically_aligned_in_3_1(tmp_path):
    upgraded = registration_config_upgraded_from_3_0(tmp_path / 'experiment')

    assert upgraded['channels']['vasc']['moving_channel'] == INTRINSICALLY_ALIGNED


def test_the_other_directions_of_3_0_are_kept_as_they_were_written(tmp_path):
    upgraded = registration_config_upgraded_from_3_0(tmp_path / 'experiment')

    assert upgraded['channels']['autofluorescence']['moving_channel'] == 'atlas'
    assert upgraded['channels']['cfos']['moving_channel'] == 'autofluorescence'


def test_the_registration_config_upgraded_from_3_0_passes_the_schema(tmp_path, schemas_dir, schema_registry):
    upgraded = registration_config_upgraded_from_3_0(tmp_path / 'experiment')
    schema = yaml.safe_load((schemas_dir / 'registration.schema.yaml').read_text(encoding='utf-8'))
    schema.setdefault('$id', (schemas_dir / 'registration.schema.yaml').resolve().as_uri())

    errors = [f'{list(error.absolute_path)}: {error.message}'
              for error in Validator(schema, registry=schema_registry).iter_errors(upgraded)]

    assert not errors, errors
