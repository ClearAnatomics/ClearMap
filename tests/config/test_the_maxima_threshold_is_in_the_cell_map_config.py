"""
The cell map config of a channel has an optional threshold for the maxima (detection.maxima_detection.threshold), off
(null) by default: the maxima are then limited by the shape detection threshold only.
"""
from pathlib import Path

import pytest
import yaml

CONFIG_DIR = Path(__file__).parents[2] / 'ClearMap' / 'config'


def _maxima_detection_schema():
    schema = yaml.safe_load((CONFIG_DIR / 'schemas' / 'v3.1' / 'cell_map.schema.yaml').read_text(encoding='utf-8'))
    nodes = [schema]
    while nodes:
        node = nodes.pop()
        if isinstance(node, dict):
            if 'maxima_detection' in node.get('properties', {}):
                return node['properties']['maxima_detection']
            nodes.extend(node.values())
        elif isinstance(node, list):
            nodes.extend(node)
    raise AssertionError('no maxima_detection in the cell map schema')


def test_the_maxima_threshold_is_off_by_default():
    defaults = yaml.safe_load((CONFIG_DIR / 'defaults' / 'v3.1' / 'cell_map.yml').read_text(encoding='utf-8'))

    maxima_detection = defaults['templates']['channel']['detection']['maxima_detection']

    assert 'threshold' in maxima_detection and maxima_detection['threshold'] is None


@pytest.mark.parametrize('settings, valid', [
    ({'shape': 5, 'h_max': None}, True),  # A config made before the setting existed
    ({'shape': 5, 'h_max': None, 'threshold': None}, True),
    ({'shape': 5, 'h_max': None, 'threshold': 600}, True),
    ({'shape': 5, 'h_max': None, 'threshold': 'high'}, False),
])
def test_the_schema_takes_a_number_or_null(settings, valid):
    jsonschema = pytest.importorskip('jsonschema')

    errors = list(jsonschema.Draft202012Validator(_maxima_detection_schema()).iter_errors(settings))

    assert (not errors) == valid, errors
