import re
from collections.abc import Mapping
from types import MappingProxyType

EXTENSIONS = {
    'image': ['.npy', '.tif', '.tiff'],
    'portable_image': ['.tif', '.tiff'],
    'graph': ['.gt'],
    'layout': ['.lyt'],
    'elastix_image': ['.mhd'],
    'elastix_points': ['.pts'],
    'table': ['.feather', '.csv', '.npy'],
    'log': ['.log'],
    'error_log': ['.html'],
}

COMPRESSION_ALGORITHMS = ('gzip', 'bz2', 'zip', 'lzma')
# OPTIMISE: add support for pbzip2, pigz, plzip

CHECKSUM_ALGORITHMS = ('md5', 'sha1', 'sha256', 'sha512')


"""
Mapping of resource types to the folder where they are stored.

.. warning::
    Folders are relative to the root folder of the sample by default
    but can be absolute paths in which case they are used as is,
    ignoring the root folder of the sample.
"""
# RESOURCE_TYPE_TO_FOLDER = {
#     'logs': '',  # in main folder
#     'config_snapshots': 'config_snapshots',  # TODO: use
#     'raw': '',  # in main folder
#     'data': 'data',
#     'processed': 'data',   # TODO: see if we split
#     'results': 'analyzed',
#     'graphs': 'graphs',  # TODO: check if analyzed/graphs
#     'elastix': '',  # in main folder
#     'atlas': 'atlas',
# }
RESOURCE_TYPE_TO_FOLDER = {
    'logs': '',  # in main folder
    'config_snapshots': 'config_snapshots',  # TODO: use
    'raw': '',  # in main folder
    'data': '',
    'processed': '',   # TODO: see if we split
    'results': '',
    'graphs': '',  # TODO: check if analyzed/graphs
    'elastix': '',  # in main folder
    'atlas': 'atlas',
}

"""
Mapping of content types (i.e. intrinsic labels) 
to the pipeline(s) that are relevant for that content type.
"""
CONTENT_TYPE_TO_PIPELINE = {
    None: None,  # not configured
    'undefined': None,
    'no-pipeline': None,  # configured but no pipeline
    'compound': None,
    'colocalization': 'Colocalization',
    'autofluorescence': 'registration',
    'nuclei': 'CellMap',  # TODO: list ?
    'cells': 'CellMap',
    'vessels': 'TubeMap',
    'veins': 'TubeMap',
    'arteries': 'TubeMap',
    'axons': 'AxonMap',
    'atlas': 'registration',
    'myelin': 'TractMap'
}
DATA_CONTENT_TYPES = list(CONTENT_TYPE_TO_PIPELINE.keys())
# The pipeline names: those of the content types, and stitching, which applies to any tiled channel
PIPELINE_NAMES = frozenset({*(p for p in CONTENT_TYPE_TO_PIPELINE.values() if p is not None), 'stitching'})
# The pipelines whose compound channels are oriented: the order of the parts carries meaning
# (the colocalization of a in b is not that of b in a). The parts of the compound channels of
# the other pipelines are an unordered set (e.g. the TubeMap vessels and arteries).
ORIENTED_COMPOUND_PIPELINES = frozenset({'Colocalization'})
# The data type of the part of the compound channels of a pipeline which is read for what the parts share, as they
# are imaged together: shape, resolution, registration (transforms, atlas, annotator). For TubeMap, the all-vessels
# channel, the one part every TubeMap compound has (not the first part, which is just the first in alphabetical
# order). The compound channels of the other pipelines have none so far: their parts are read each on its own. A
# pipeline whose compound channels need one (e.g. to read the atlas of a colocalization pair) declares it here.
COMPOUND_REPRESENTATIVE_DATA_TYPES = MappingProxyType({'TubeMap': 'vessels'})


def data_types_of_the_channels(sample_config: Mapping | None) -> dict[str, str | None]:
    """The data type of each channel of a sample config, 'undefined' for a channel without one"""
    channels = (sample_config or {}).get('channels') or {}
    return {channel: (channel_config or {}).get('data_type', 'undefined')
            for channel, channel_config in channels.items()}


def channels_of_the_pipeline(data_types_by_channel: Mapping[str, str | None], pipeline: str) -> list[str]:
    """
    The channels whose data type is one of the pipeline, in the order of data_types_by_channel (e.g. from
    data_types_of_the_channels)
    """
    return [channel for channel, data_type in data_types_by_channel.items()
            if CONTENT_TYPE_TO_PIPELINE.get(data_type) == pipeline]


# TODO: add link between labels and content types
#    e.g.
#    {'cfos': 'nuclei',
#     'dapi': 'nuclei',
#     'autofluorescence': 'reference',
#     'None': 'reference',
#     }

"""
Assets that are channel specific.
They may or may not make sense for a given channel 
based on the pipeline(s) relevant for that channel.
"""
FILE_NAME_TOKEN_RE = re.compile(r'[A-Za-z0-9_.+-]+')  # What a computed part of a sub-type name may contain

CHANNELS_ASSETS_TYPES_CONFIG = {
    'raw': {
        'file_format_category': 'image',
        'resource_type': 'raw',
        'relevant_pipelines': ['all']
    },
    'stitched': {
        'file_format_category': 'image',
        'resource_type': 'processed',
        'relevant_pipelines': ['stitching']
    },
    'layout': {
        'file_format_category': 'layout',
        'resource_type': 'processed',
        'relevant_pipelines': ['stitching'],
        'sub_types': ['aligned', 'aligned_axis', 'placed']
    },
    'background': {
        'file_format_category': 'image',
        'resource_type': 'processed',
        'relevant_pipelines': ['CellMap', 'TubeMap', 'AxonMap']
    },
    'resampled': {
        'file_format_category': 'portable_image',
        'resource_type': 'processed',
        'relevant_pipelines': ['registration']
    },
    'aligned': {  # WARNING: no sample_id
        'file_format_category': 'elastix_image',
        'resource_type': 'elastix',
        'relevant_pipelines': ['registration'],
        'basename': '<moving_channel,S>_to_<fixed_channel,S>/result.<N,1>'  # WARNING: elastix always names the result as result.<N,1>
    },
    'fixed_landmarks': {  # WARNING: no sample_id
        'file_format_category': 'elastix_points',
        'resource_type': 'elastix',
        'relevant_pipelines': ['registration'],
        'basename': '<moving_channel,S>_to_<fixed_channel,S>/<fixed_channel,S>_landmarks'
    },
    'moving_landmarks': {  # WARNING: no sample_id
        'file_format_category': 'elastix_points',
        'resource_type': 'elastix',
        'relevant_pipelines': ['registration'],
        'basename': '<moving_channel,S>_to_<fixed_channel,S>/<moving_channel,S>_landmarks'
    },
    'cells': {
        'file_format_category': 'table',
        'resource_type': 'results',
        'relevant_pipelines': ['CellMap'],  # TODO: tune relevance for subsets
        'sub_types': {
            'raw': None,                                   # inherits table
            'filtered': None,                              # inherits table
            'shape': {'file_format_category': 'image'},    # image → array
            'bkg': {'file_format_category': 'image'},      # image → array
            'maxima': {'file_format_category': 'image'},   # image → array
        }
    },
    'vertices': {
        'file_format_category': 'table',
        'resource_type': 'results',
        'relevant_pipelines': ['TubeMap'],
        'extensions': ['.feather'],
    },
    'tract_voxels': {
        'file_format_category': 'table',
        'resource_type': 'results',
        'relevant_pipelines': ['TractMap'],
        'sub_types': {
            'raw': None,
            'filtered': None,
            'shape': {'file_format_category': 'image'},
        }
    },
    'cells_stats': {
        'file_format_category': 'table',
        'resource_type': 'results',
        'relevant_pipelines': ['CellMap'],
        'extensions': ['.csv', '.feather']
    },
    'colocalization': {
        'file_format_category': 'table',
        'resource_type': 'results',
        'relevant_pipelines': ['Colocalization'],
        'sub_types': ['report', 'filtered_report']
    },
    'density': {
        'file_format_category': 'portable_image',
        'resource_type': 'results',
        'relevant_pipelines': ['CellMap', 'TubeMap', 'AxonMap', 'TractMap'],
        'sub_types': ['counts', 'intensities', 'branches']  # WARNING: different subtypes as f(pipeline)
    },
    'binary': {
        'file_format_category': 'image',
        'resource_type': 'results',
        'relevant_pipelines': ['TubeMap', 'AxonMap', 'TractMap'],
        'sub_types': ['status',
                      'smoothed', 'filled', 'deep_filled', 'postprocessed', 'combined', 'final',  # TubeMap
                      'vesselize', 'median', 'pixels_raw',
                      'coordinates_transformed', 'coordinates_raw', 'labels']  # TractMap
    },
    'skeleton': {
        'file_format_category': 'image',
        'resource_type': 'results',
        'relevant_pipelines': ['TubeMap', 'AxonMap']
    },
    'graph': {
        'file_format_category': 'graph',
        'resource_type': 'graphs',
        'relevant_pipelines': ['TubeMap', 'AxonMap'],
        'sub_types': ['raw', 'cleaned', 'reduced', 'annotated', 'updated']
    },
}


"""
Assets that are not channel specific but global per sample: the log files of the experiment folder, written by the
GUI from the moment the folder is chosen, so named whatever the sample id and the status (fixed_file_name).
"""
GLOBAL_ASSETS_TYPES_CONFIG = {
    'info': {
        'file_format_category': 'log',
        'resource_type': 'logs',
        'relevant_pipelines': ['all'],
        'fixed_file_name': True,
    },
    'progress': {
        'file_format_category': 'log',
        'resource_type': 'logs',
        'relevant_pipelines': ['all'],
        'fixed_file_name': True,
    },
    'error': {
        'file_format_category': 'error_log',
        'resource_type': 'logs',
        'relevant_pipelines': ['all'],
        'basename': 'errors',
        'fixed_file_name': True,
    },
}
