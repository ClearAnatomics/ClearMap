"""
The cell map config of a channel has the two settings of the saturated cells in its maxima detection: saturation, the
value from which a voxel is saturated, off (null) by default, and saturated_size_max, a number of voxels.
"""
from pathlib import Path

import pytest
import yaml

CONFIG_DIR = Path(__file__).parents[2] / 'ClearMap' / 'config'


def _find(node, key):
    if isinstance(node, dict):
        if key in node:
            return node[key]
        node = list(node.values())
    if isinstance(node, list):
        for value in node:
            found = _find(value, key)
            if found is not None:
                return found
    return None


def _load(folder, name):
    return _find(yaml.safe_load((CONFIG_DIR / folder / 'v3.1' / name).read_text()), 'maxima_detection')


def test_the_saturation_is_off_by_default():
    maxima_detection = _load('defaults', 'cell_map.yml')

    assert 'saturation' in maxima_detection and maxima_detection['saturation'] is None
    assert maxima_detection['saturated_size_max'] == 30


@pytest.mark.parametrize('settings, valid', [
    ({'saturation': None, 'saturated_size_max': 30}, True),
    ({'saturation': 65535, 'saturated_size_max': None}, True),
    ({'shape': 5}, True),  # The config of an older sample
    ({'saturation': 0}, False),
    ({'saturation': 'max'}, False),
    ({'saturated_size_max': 0}, False),
    ({'saturated_size_max': 2.5}, False),
])
def test_the_schema_takes_a_value_and_a_number_of_voxels(settings, valid):
    jsonschema = pytest.importorskip('jsonschema')

    errors = list(jsonschema.Draft202012Validator(_load('schemas', 'cell_map.schema.yaml')).iter_errors(settings))

    assert (not errors) == valid, errors
