"""
An experiment of ClearMap 3.0, in the format 3.0 wrote, and its upgrade to 3.1 as the GUI runs it (without a dialog).

The vasculature channels are not named after their data type, as in a real experiment: 3.0 keyed some of their
settings by channel name and some by data type.
"""
from pathlib import Path

import pytest
import yaml

from ClearMap.config.config_handler import ConfigHandler
from ClearMap.config.convert_config_versions import ExperimentUpgrade_3_0_to_3_1

VESSELS_CHANNEL = 'vasc'
ARTERIES_CHANNEL = 'art'
VESSELS_RESOLUTION = (3.25, 3.25, 6.0)
MYELIN_CHANNELS = ('mbp', 'plp')
CELLS_CHANNELS = ('cfos', 'ki67')


def channel_of_3_0(name: str, data_type: str, resolution: tuple[float, float, float]) -> str:
    return f"""
    [[{name}]]
        data_type = '{data_type}'
        extension = '.ome.tif'
        path = '{name}/Z<Z,4>.ome.tif'
        resolution = {list(resolution)}
        orientation = (1, 2, 3)
        comments = ''
        slicing = {{'x': None, 'y': None, 'z': None}}"""


CHANNELS_OF_3_0 = ''.join([
    channel_of_3_0(VESSELS_CHANNEL, 'vessels', VESSELS_RESOLUTION),
    channel_of_3_0(ARTERIES_CHANNEL, 'arteries', VESSELS_RESOLUTION),
    *(channel_of_3_0(channel, 'myelin', (1.625, 1.625, 2.0)) for channel in MYELIN_CHANNELS),
    *(channel_of_3_0(channel, 'nuclei', (1.625, 1.625, 2.0)) for channel in CELLS_CHANNELS)])
SAMPLE_OF_3_0 = f"""clearmap_version = '3.0.0'
base_directory = ''
sample_id = 'brain_1'
use_id_as_prefix = False
default_tile_extension = ['.ome.tif', '.ome.npy']
comments = ''
[channels]{CHANNELS_OF_3_0}
"""


def binarization_entry_of_3_0(*, clip_range: tuple[int, int], threshold: int | None, smooth: bool,
                              deep_fill_size_max: int, deep_fill_overlap: int, resample_factor: int) -> str:
    return f"""
        [[[binarize]]]
            run = True
            clip_range = {list(clip_range)}
            threshold = {threshold}
        [[[smooth]]]
            run = {smooth}
        [[[binary_fill]]]
            run = True
        [[[deep_fill]]]
            run = True
            size_max = {deep_fill_size_max}
            overlap = {deep_fill_overlap}
            resample_factor = {resample_factor}"""


def vasculature_of_3_0(binarization_entries: dict[str, str], *, is_default: bool,
                       restrictive_vein_radius: float = 6) -> str:
    """The vasculature config of 3.0, with the given entries of its binarization, keyed as 3.0 keyed them"""
    entries = ''.join(f'\n    [[{key}]]{entry}' for key, entry in binarization_entries.items())
    return f"""clearmap_version = '3.0.0'
is_default = {is_default}
[binarization]{entries}
    [[combined]]
        binary_fill = True
        compress = False
[graph_construction]
    skeletonize = True
    build = True
    clean = True
    reduce = True
    transform = True
    annotate = True
    use_arteries = True
[vessel_type_postprocessing]
    [[pre_filtering]]
        vein_intensity_range_on_arteries_ch = (0, 2500)
        restrictive_vein_radius = {restrictive_vein_radius}
        permissive_vein_radius = 6.5
        final_vein_radius = 5
        arteries_min_radius = 2
    [[tracing]]
        max_arteries_iterations = 5
        max_veins_iterations = 5
    [[capillaries_removal]]
        min_artery_size = 30
        min_vein_size = 30
"""


def upgraded_experiment_of_3_0(folder: Path, configs_of_3_0: dict[str, str], *,
                               machine_config_of_3_0: str | None = None) -> dict[str, dict]:
    """
    Write the configs of a 3.0 experiment (file name: content), upgrade it to 3.1, and return the configs the upgrade
    wrote (section name: content).

    The user config folder is a new one, never the one of whoever runs the tests: it holds the machine config of 3.0
    if one is given, where 3.0 wrote it.
    """
    folder.mkdir()
    for file_name, content in configs_of_3_0.items():
        (folder / file_name).write_text(content, encoding='utf-8')
    user_config_folder = folder.parent / 'user_config'
    user_config_folder.mkdir()
    if machine_config_of_3_0 is not None:
        (user_config_folder / 'machine_params_v3_0.cfg').write_text(machine_config_of_3_0, encoding='utf-8')

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(ConfigHandler, 'user_defaults_dir', user_config_folder)
        monkeypatch.setattr(ConfigHandler, 'user_global_dir', user_config_folder / 'config')
        ExperimentUpgrade_3_0_to_3_1(folder, app=None).run()

    return {path.stem: yaml.safe_load(path.read_text(encoding='utf-8')) for path in folder.glob('*.yml')}
