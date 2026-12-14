"""
The GUI params find the channels of their pipeline in the sample config, without a SampleManager: the channel pages
of a tab (relevant_channels) and the channel whose resolutions give the ratios of the orthoviewer.
"""
from ClearMap.gui.params_interfaces import ChannelsUiParameterCollection
from ClearMap.gui.params_mixins import OrthoviewerSlicingMixin

VIEW = {'sample': {'channels': {
    'autofluo': {'data_type': 'autofluorescence'},
    'cfos': {'data_type': 'nuclei'},
    'vasc': {'data_type': 'vessels'},
    'new': {'data_type': None},
    'art': {'data_type': 'arteries'},
}}}


class TabParamsOfThePipeline:
    """What relevant_channels reads of its collection"""
    def __init__(self, pipeline_name: str):
        self.pipeline_name = pipeline_name

    def _get_view(self):
        return VIEW


class OrthoviewerParamsOfThePipeline(OrthoviewerSlicingMixin):
    def __init__(self, pipeline: str):
        self.pipeline = pipeline

    def _get_view(self):
        return VIEW


def test_the_pages_of_a_tab_are_the_channels_of_its_pipeline_in_the_order_of_the_sample():
    def relevant_channels(pipeline_name):
        return ChannelsUiParameterCollection.relevant_channels.fget(TabParamsOfThePipeline(pipeline_name))

    assert relevant_channels('TubeMap') == ['vasc', 'art']
    assert relevant_channels('CellMap') == ['cfos']
    assert relevant_channels('TractMap') == []


def test_the_orthoviewer_reads_the_first_channel_of_its_pipeline():
    assert OrthoviewerParamsOfThePipeline('TubeMap')._pick_reference_channel() == 'vasc'
    assert OrthoviewerParamsOfThePipeline('CellMap')._pick_reference_channel() == 'cfos'


def test_without_a_channel_of_its_pipeline_the_orthoviewer_reads_the_first_channel_of_the_sample():
    assert OrthoviewerParamsOfThePipeline('TractMap')._pick_reference_channel() == 'autofluo'
