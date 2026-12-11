"""
The Preferences dialog writes the verbosity it offers in lower case. Each of them must pass the schema of the machine
config: 'warning' and 'fatal' did not, and a machine config with either could not be loaded.
"""
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest
import yaml

import ClearMap
from ClearMap.config.validators._schema import SectionValidators

PREFERENCES_UI = Path(ClearMap.__file__).parent / 'gui' / 'creator' / 'preferences_editor.ui'


def verbosity_levels_of_the_preferences() -> list[str]:
    combo_box = ElementTree.parse(PREFERENCES_UI).find(".//widget[@name='verbosityComboBox']")
    return [item.findtext('property/string').lower() for item in combo_box.findall('item')]


def test_the_preferences_offer_the_verbosity_levels_of_the_schema(schemas_dir):
    schema = yaml.safe_load((schemas_dir / 'machine.schema.yaml').read_text(encoding='utf-8'))

    assert verbosity_levels_of_the_preferences() == schema['properties']['verbosity']['enum']


@pytest.mark.parametrize('verbosity', verbosity_levels_of_the_preferences())
def test_a_machine_config_with_a_verbosity_of_the_preferences_is_valid(schemas_dir, src_dir, verbosity):
    machine_config = yaml.safe_load((src_dir / 'machine.yml').read_text(encoding='utf-8'))
    machine_config['verbosity'] = verbosity

    machine_validator = SectionValidators(schemas_dir).validator_for('machine')

    errors = [error.message for error in machine_validator.iter_errors(machine_config)]

    assert not errors, errors
