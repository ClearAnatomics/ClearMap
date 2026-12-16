from copy import deepcopy
from pathlib import Path
import yaml
import pytest
from jsonschema import Draft202012Validator as Validator

from ClearMap.config.registration_channels import ALIGN_WITH_UNDECIDED

from config.conftest import SECTIONS

SCHEMAS = {sec_name: f"{sec_name}.schema.yaml" for sec_name in SECTIONS}


def _load_yaml(p: Path):
    with p.open('r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def _load_schema(p: Path):
    data = _load_yaml(p)
    data.setdefault('$id', p.resolve().as_uri())  # base for relative id
    return data


@pytest.mark.parametrize('section', SECTIONS)
def test_example_yaml_validates_against_schema(src_dir: Path, schemas_dir: Path, schema_registry, section: str):
    schema = _load_schema(schemas_dir / f'{section}.schema.yaml')
    cfg = _load_yaml(src_dir / f'{section}.yml')

    Validator.check_schema(schema)
    validator = Validator(schema, registry=schema_registry)
    errors = list(validator.iter_errors(cfg))
    assert not errors, f'{section}.yml validation failed: {[e.message for e in errors]}'


def test_forbidden_channel_name_fails(src_dir: Path, schemas_dir: Path, schema_registry, tmp_repo: Path):
    schema = _load_schema(schemas_dir / 'sample.schema.yaml')
    bad = _load_yaml(tmp_repo / 'sample.yml')

    # Violates typedefs.channelName (only [A-Za-z0-9_])
    forbidden_name = 'bad-name-with-dashes'
    bad['channels'][forbidden_name] = bad['channels'].get('autofluorescence', {})
    validator = Validator(schema, registry=schema_registry)
    errors = list(validator.iter_errors(bad))
    assert errors, 'Expected validation errors for bad channel name'
    msgs = [e.message for e in errors]
    assert any('does not match' in m or 'pattern' in m for m in msgs)


def test_forbidden_extension_string_fails(src_dir: Path, schemas_dir: Path, schema_registry, tmp_repo: Path):
    schema = _load_schema(schemas_dir / 'sample.schema.yaml')
    validator = Validator(schema, registry=schema_registry)

    default = _load_yaml(tmp_repo / 'sample.yml')
    bad = deepcopy(default)

    default['default_tile_extension'] = ['.tif', '.npy']
    assert len(list(validator.iter_errors(default))) == 0

    # If your schema references typedefs.extensionString (^\.[A-Za-z0-9][A-Za-z0-9._-]*$),
    # this should fail:
    forbidden_extension = ['tif']  # missing dot
    bad['default_tile_extension'] = [forbidden_extension]
    errors = list(validator.iter_errors(bad))
    assert errors, 'Expected validation to fail for non-dot-prefixed extension'


@pytest.mark.parametrize('reserved_name', ['self', 'Other', 'intrinsically_aligned', 'undefined', 'None',
                                           '__UNDECIDED__', '__undecided__'])
def test_a_channel_name_reserved_for_a_value_of_the_config_fails(schemas_dir: Path, schema_registry, tmp_repo: Path,
                                                                 reserved_name: str):
    validator = Validator(_load_schema(schemas_dir / 'sample.schema.yaml'), registry=schema_registry)
    config = _load_yaml(tmp_repo / 'sample.yml')

    def errors_about(channel_name: str) -> list[str]:
        config['channels'] = {channel_name: {}}
        return [error.message for error in validator.iter_errors(config) if repr(channel_name) in error.message]

    assert errors_about('fos') == []  # The name of a channel
    assert errors_about(reserved_name), f'Expected a validation error for the reserved channel name {reserved_name!r}'


def test_the_values_of_the_registration_which_are_not_channels_stay_valid(schemas_dir: Path, schema_registry,
                                                                          tmp_repo: Path):
    schema = _load_schema(schemas_dir / 'registration.schema.yaml')
    config = _load_yaml(tmp_repo / 'registration.yml')
    config['channels'] = {'fos': {'align_with': 'atlas', 'moving_channel': 'other'},
                          'dapi': {'align_with': 'fos', 'moving_channel': 'intrinsically_aligned'},
                          'raw': {'align_with': ALIGN_WITH_UNDECIDED, 'moving_channel': 'other'}}

    assert not list(Validator(schema, registry=schema_registry).iter_errors(config))


def test_an_empty_partner_is_refused_it_is_not_the_undecided_one(schemas_dir: Path, schema_registry, tmp_repo: Path):
    schema = _load_schema(schemas_dir / 'registration.schema.yaml')
    config = _load_yaml(tmp_repo / 'registration.yml')
    config['channels'] = {'fos': {'align_with': '', 'moving_channel': 'other'}}

    assert list(Validator(schema, registry=schema_registry).iter_errors(config))


@pytest.mark.parametrize('reference_channel, valid', [('fos', True), (ALIGN_WITH_UNDECIDED, True), (None, True),
                                                      ('', False), ('other', False)])
def test_the_reference_channel_is_a_channel_undecided_or_none(schemas_dir: Path, schema_registry, tmp_repo: Path,
                                                              reference_channel, valid):
    schema = _load_schema(schemas_dir / 'registration.schema.yaml')
    config = _load_yaml(tmp_repo / 'registration.yml')
    config['reference_channel'] = reference_channel

    assert (not list(Validator(schema, registry=schema_registry).iter_errors(config))) is valid


@pytest.mark.parametrize('atlas_cache_folder, valid', [(None, True), ('/data/atlases', True), ('', True), (12, False)])
def test_the_machine_config_validates_with_the_atlas_cache_folder_a_path_or_none(src_dir: Path, schemas_dir: Path,
                                                                                 schema_registry, atlas_cache_folder,
                                                                                 valid):
    schema = _load_schema(schemas_dir / 'machine.schema.yaml')
    config = _load_yaml(src_dir / 'machine.yml')
    config['atlas_cache_folder'] = atlas_cache_folder

    assert (not list(Validator(schema, registry=schema_registry).iter_errors(config))) is valid


@pytest.mark.parametrize('section, keys', [('machine', ['start_folder']),
                                          ('batch_processing', ['paths', 'results_folder']),
                                          ('group_analysis', ['paths', 'results_folder'])])
@pytest.mark.parametrize('folder, valid', [(None, True), ('', True), ('/data/results', True), (12, False)])
def test_a_folder_which_is_not_set_is_null_or_empty_as_clearmap_3_1_wrote_it(src_dir: Path, schemas_dir: Path,
                                                                            schema_registry, section, keys, folder,
                                                                            valid):
    schema = _load_schema(schemas_dir / f'{section}.schema.yaml')
    config = _load_yaml(src_dir / f'{section}.yml')
    parent = config
    for key in keys[:-1]:
        parent = parent[key]
    parent[keys[-1]] = folder

    assert (not list(Validator(schema, registry=schema_registry).iter_errors(config))) is valid


def test_the_machine_config_of_the_package_validates(src_dir: Path, schemas_dir: Path, schema_registry):
    schema = _load_schema(schemas_dir / 'machine.schema.yaml')

    assert not list(Validator(schema, registry=schema_registry).iter_errors(_load_yaml(src_dir / 'machine.yml')))


@pytest.mark.parametrize('bad_distance', [-1, 2.5, True, 'near'])
def test_cell_filter_distance_from_surface_must_be_a_non_negative_integer(src_dir: Path, schemas_dir: Path,
                                                                          schema_registry, bad_distance):
    schema = _load_schema(schemas_dir / 'cell_map.schema.yaml')
    validator = Validator(schema, registry=schema_registry)
    cfg = _load_yaml(src_dir / 'cell_map.yml')
    cfg['channels'] = {'cells': deepcopy(cfg['templates']['channel'])}  # The schema is the one of the channels
    assert not list(validator.iter_errors(cfg))

    cfg['channels']['cells']['cell_filtration']['distance_from_surface_px'] = bad_distance

    assert list(validator.iter_errors(cfg)), f'{bad_distance!r} should not be a valid distance from the surface'


@pytest.mark.parametrize('raw_data_folder, is_valid', [('', True), ('raw', True), ('/mnt/raw_tiles', True),
                                                       (None, False), (3, False)])
def test_the_raw_data_folder_is_a_path(schemas_dir: Path, schema_registry, tmp_repo: Path, raw_data_folder, is_valid):
    validator = Validator(_load_schema(schemas_dir / 'sample.schema.yaml'), registry=schema_registry)
    config = _load_yaml(tmp_repo / 'sample.yml')
    config['raw_data_folder'] = raw_data_folder

    errors = list(validator.iter_errors(config))

    assert (not errors) == is_valid, [error.message for error in errors]
