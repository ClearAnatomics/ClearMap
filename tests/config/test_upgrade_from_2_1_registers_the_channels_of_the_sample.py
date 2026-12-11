"""
The alignment config of 2.1 had no channels: its upgrade to 3.0 takes them from the sample config next to it, which
the upgrade has already converted, and registers its autofluorescence channel to the atlas, the others to it.
"""
import shutil
from pathlib import Path

from ClearMap.config.convert_config_versions import convert, read_cfg
from tests.config.experiment_of_3_0 import channel_of_3_0

ALIGNMENT_CONFIG_OF_2_1 = Path(__file__).parent / '2.1.0_alignment_params.cfg'
SAMPLE_CONVERTED_FROM_2_1 = f"""clearmap_version = '3.0.0'
base_directory = ''
sample_id = 'brain_1'
use_id_as_prefix = False
default_tile_extension = ['.ome.tif', '.ome.npy']
comments = ''
[channels]{channel_of_3_0('autofluo', 'autofluorescence', (5.0, 5.0, 6.0))}{
channel_of_3_0('cfos', 'nuclei', (1.625, 1.625, 2.0))}
"""


def test_the_upgrade_of_an_alignment_config_of_2_1_registers_the_channels_of_the_sample(tmp_path):
    (tmp_path / 'sample_params.cfg').write_text(SAMPLE_CONVERTED_FROM_2_1, encoding='utf-8')
    shutil.copyfile(ALIGNMENT_CONFIG_OF_2_1, tmp_path / 'alignment_params.cfg')

    convert(tmp_path / 'alignment_params.cfg', prev_v='2.1', new_v='3.0', backup=True, overwrite=False)

    registration_channels = read_cfg(tmp_path / 'registration_params.cfg')['channels']
    assert list(registration_channels) == ['autofluo', 'cfos']
    assert registration_channels['autofluo']['align_with'] == 'atlas'
    assert registration_channels['cfos']['align_with'] == 'autofluo'
