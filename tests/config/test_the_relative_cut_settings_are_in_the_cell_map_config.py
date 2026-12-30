"""
The cell map config of a channel has the two settings of the relative cut of the shape detection, off (null) by default:
relative_cut, a fraction, and relative_cut_sigma, a smoothing sigma in pixels, one for every axis or one per axis.
"""
from pathlib import Path

import pytest
import yaml

CONFIG_DIR = Path(__file__).parents[2] / 'ClearMap' / 'config'


def _shape_detection_schema():
    schema = yaml.safe_load((CONFIG_DIR / 'schemas' / 'v3.1' / 'cell_map.schema.yaml').read_text())
    found = []

    def walk(node):
        if isinstance(node, dict):
            if 'shape_detection' in node.get('properties', {}):
                found.append(node['properties']['shape_detection'])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
    walk(schema)
    assert found, 'no shape_detection in the cell map schema'
    return found[0]


def _defaults():
    return yaml.safe_load((CONFIG_DIR / 'defaults' / 'v3.1' / 'cell_map.yml').read_text())


def _find(node, key):
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for value in node.values():
            found = _find(value, key)
            if found is not None:
                return found
    return None


def test_the_relative_cut_is_off_by_default():
    shape_detection = _find(_defaults(), 'shape_detection')

    assert 'relative_cut' in shape_detection and shape_detection['relative_cut'] is None
    assert 'relative_cut_sigma' in shape_detection and shape_detection['relative_cut_sigma'] is None


@pytest.mark.parametrize('settings, valid', [
    ({'threshold': 500, 'relative_cut': None, 'relative_cut_sigma': None}, True),
    ({'threshold': 500, 'relative_cut': 0.5, 'relative_cut_sigma': 0.5}, True),
    ({'threshold': 500, 'relative_cut': 0.5, 'relative_cut_sigma': [0.5, 0.5, 0.2]}, True),
    ({'threshold': 500, 'relative_cut': 'half'}, False),
    ({'threshold': 500, 'relative_cut_sigma': [0.5, 0.5]}, False),
    ({'threshold': 500, 'relative_cut': 1}, True),
    ({'threshold': 500, 'relative_cut': 0}, False),
    ({'threshold': 500, 'relative_cut': 1.5}, False),
    ({'threshold': 500, 'relative_cut_sigma': -1}, False),
    ({'threshold': 500, 'relative_cut_sigma': [0.5, 0.5, -0.2]}, False),
])
def test_the_schema_takes_a_fraction_and_a_scalar_or_per_axis_sigma(settings, valid):
    jsonschema = pytest.importorskip('jsonschema')

    errors = list(jsonschema.Draft202012Validator(_shape_detection_schema()).iter_errors(settings))

    assert (not errors) == valid, errors
