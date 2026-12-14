"""A channel is of a pipeline when its data type is (CONTENT_TYPE_TO_PIPELINE): one rule for every caller"""
from ClearMap.config.sample_channels import channels_of_the_pipeline, data_types_of_the_channels

DATA_TYPES_BY_CHANNEL = {'arteries_488': 'arteries', 'cfos': 'nuclei', 'autofluo': 'autofluorescence',
                         'vessels_640': 'vessels', 'new': None, 'unset': 'undefined', 'veins_561': 'veins'}


def test_the_channels_of_a_pipeline_are_those_of_its_data_types_in_their_order():
    assert channels_of_the_pipeline(DATA_TYPES_BY_CHANNEL, 'TubeMap') == ['arteries_488', 'vessels_640', 'veins_561']
    assert channels_of_the_pipeline(DATA_TYPES_BY_CHANNEL, 'CellMap') == ['cfos']


def test_a_channel_without_a_data_type_is_of_no_pipeline():
    every_pipeline = ('TubeMap', 'CellMap', 'registration', 'TractMap', 'Colocalization', 'AxonMap')

    assert not any({'new', 'unset'} & set(channels_of_the_pipeline(DATA_TYPES_BY_CHANNEL, pipeline))
                   for pipeline in every_pipeline)


def test_the_data_types_of_the_channels_are_read_from_the_sample_config_undefined_when_not_set():
    sample_config = {'channels': {'cfos': {'data_type': 'nuclei'}, 'new': {'path': 'new/Z<Z,4>.tif'}, 'empty': None}}

    assert data_types_of_the_channels(sample_config) == {'cfos': 'nuclei', 'new': 'undefined', 'empty': 'undefined'}
    assert data_types_of_the_channels({}) == {}
