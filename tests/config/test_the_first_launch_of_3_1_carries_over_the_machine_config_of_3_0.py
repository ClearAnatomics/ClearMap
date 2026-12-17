"""
3.0 kept the machine config (verbosity, start folder, elastix path, ...) in ~/.clearmap/machine_params_v3_0.cfg, 3.1
in ~/.clearmap/config/v3.1/machine.yml. The first launch of 3.1 wrote the latter from the package defaults: the
settings of a 3.0 user were lost. It converts the machine config of 3.0 instead, when there is one.
"""
import pytest
import yaml

from ClearMap.config.config_handler import ConfigHandler
from ClearMap.config.validators._schema import SectionValidators
from ClearMap.config.update_config import update_default_config

MACHINE_CONFIG_OF_3_0 = """clearmap_version = '3.0.0'
verbosity = 'debug'
n_processes_file_conv = 3
n_processes_stitching = 4
n_processes_resampling = 5
n_processes_cell_detection = 6
n_processes_binarization = 7
detection_chunk_size_min = 11
detection_chunk_size_max = 22
detection_chunk_overlap = 3
start_folder = '/data/lightsheet'
temp_folder = '/scratch/clearmap'
start_full_screen = True
default_lut = 'white'
three_d_plot_bg = 'black'
font_size = 11
pattern_finder_min_n_files = 10
elastix_path = '/opt/elastix'
"""
SETTINGS_OF_3_0 = {'verbosity': 'debug', 'start_folder': '/data/lightsheet', 'temp_folder': '/scratch/clearmap',
                   'start_full_screen': True, 'three_d_plot_bg': 'black', 'font_size': 11,
                   'elastix_path': '/opt/elastix'}


@pytest.fixture
def user_config_folder(tmp_path, monkeypatch):
    """A new ~/.clearmap, never that of whoever runs the tests"""
    folder = tmp_path / 'clearmap_user'
    folder.mkdir()
    monkeypatch.setattr(ConfigHandler, 'user_defaults_dir', folder)
    monkeypatch.setattr(ConfigHandler, 'user_global_dir', folder / 'config')
    return folder


def machine_config_of_3_1() -> dict:
    return yaml.safe_load(ConfigHandler.get_global_canonical_path('machine').read_text(encoding='utf-8'))


def test_the_first_launch_of_3_1_keeps_the_machine_settings_of_3_0(user_config_folder):
    (user_config_folder / 'machine_params_v3_0.cfg').write_text(MACHINE_CONFIG_OF_3_0, encoding='utf-8')

    update_default_config()

    machine_config = machine_config_of_3_1()
    assert {key: machine_config[key] for key in SETTINGS_OF_3_0} == SETTINGS_OF_3_0


def test_the_machine_config_carried_over_from_3_0_passes_the_schema(user_config_folder, schemas_dir):
    (user_config_folder / 'machine_params_v3_0.cfg').write_text(MACHINE_CONFIG_OF_3_0, encoding='utf-8')
    update_default_config()
    machine_validator = SectionValidators(schemas_dir).validator_for('machine')

    errors = [error.message for error in machine_validator.iter_errors(machine_config_of_3_1())]

    assert not errors, errors


def test_without_a_machine_config_of_3_0_the_first_launch_writes_the_defaults(user_config_folder):
    update_default_config()

    package_default = yaml.safe_load(
        ConfigHandler.get_default_path('machine', must_exist=True, from_package=True).read_text(encoding='utf-8'))
    assert machine_config_of_3_1() == package_default


def test_a_machine_config_of_3_1_is_never_replaced_by_that_of_3_0(user_config_folder):
    (user_config_folder / 'machine_params_v3_0.cfg').write_text(MACHINE_CONFIG_OF_3_0, encoding='utf-8')
    update_default_config()
    machine_config_path = ConfigHandler.get_global_canonical_path('machine')
    machine_config = machine_config_of_3_1()
    machine_config['verbosity'] = 'error'
    machine_config_path.write_text(yaml.safe_dump(machine_config), encoding='utf-8')

    update_default_config()

    assert machine_config_of_3_1()['verbosity'] == 'error'
