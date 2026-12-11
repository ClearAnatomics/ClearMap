from __future__ import annotations

import shutil
import tempfile
import warnings
from copy import deepcopy
from functools import wraps
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np
from packaging.version import Version

import qdarkstyle
from PyQt5.QtWidgets import QApplication, QDialog

from ClearMap.IO.assets_constants import CHANNELS_ASSETS_TYPES_CONFIG, CONTENT_TYPE_TO_PIPELINE
from ClearMap.IO.FileUtils import Rename, apply_renames
from ClearMap.Utils.tag_expression import Expression
from ClearMap.Utils.versions import as_version
from ClearMap.Utils.exceptions import ClearMapConfigError
from ClearMap.config.config_adjusters.dict_ops import (try_get_item_recursive, set_item_recursive, has_item_recursive,
                                                       del_item_recursive, normalize_json_compat)
from ClearMap.config.compound_keys import compound_channel_parts
from ClearMap.config.config_adjusters.patch_ops import deep_merge
from ClearMap.config.config_adjusters.templates_resolver import vasculature_template_name
from ClearMap.config.config_handler import ConfigHandler, ALTERNATIVES_REG, VERSION_SUFFIX
from ClearMap.config.registration_channels import INTRINSICALLY_ALIGNED, MOVING_OTHER

from ClearMap.gui.dialogs import RenameChannelsDialog, VerifyRenamingDialog
from ClearMap.gui.dialog_helpers import get_directory_dlg
from ClearMap.gui.gui_utils_base import ensure_qapp


SUPPORTED_VERSIONS = [Version(v) for v in ('2.1', '3.0', '3.1')]


def read_cfg(path: Path | str, must_exist: bool = True):
    path = Path(path).expanduser().resolve()
    if must_exist or path.exists():  # Read intent
        return ConfigHandler.get_cfg_from_path(path)
    else:  # write intent
        return ConfigHandler.get_new_cfg_writer(path)


# FILE_CONVERTERS[(from_v, to_v)][config_type] = converter_func
FILE_CONVERTERS: Dict[Tuple[Version, Version], Dict[str, Callable]] = {}
GLOBAL_FILE_CONVERTERS: Dict[tuple[Version, Version], Dict[str, Callable]] = {}

# PROJECT_CONVERTERS[(from_v, to_v)] = converter_func
PROJECT_CONVERTERS: Dict[Tuple[Version, Version], Callable] = {}


# The decorator to automatically add exp converters to the registry
def cfg_converter(from_v: str, to_v: str, config_type: str):
    """
    Register a file-level converter.

    Parameters
    ----------
    from_v: str
        The version the converter expects as input.
    to_v: str
        The version the converter produces as output.
    config_type: str
        The canonical name of the config type (e.g. 'sample', 'alignment', 'cell_map', 'machine').

    Examples
    --------

    .. code-block:: python

        @register_file_converter('3.0', '3.1', 'sample')
        def convert_sample_3_0_to_3_1(cfg_path: Path) -> Path:
        ...
    """
    from_v = as_version(from_v)
    to_v = as_version(to_v)
    def decorator(func: Callable) -> Callable:
        key = (from_v, to_v)
        if key not in FILE_CONVERTERS:
            FILE_CONVERTERS[key] = {}
        FILE_CONVERTERS[key][config_type] = func
        return func

    return decorator


def version_guard(from_v, to_v, key: str = 'clearmap_version'):
    """
    Wrap a converter that expects `config_v1, *args, **kwargs`.

    - Raises if version != from_v
    - Warns & returns filename if version == to_v
    """
    from_v = as_version(from_v)
    to_v = as_version(to_v)

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(v1_path, *args, **kwargs):
            cfg = read_cfg(v1_path)
            current = Version(str(cfg.get(key, '0.0.0')))
            if current == to_v:
                warnings.warn(f'Config already at version {to_v}')
                return cfg.filename
            if current != from_v and current != Version('0.0.0'):  # 0.0.0 (not set should default to 2.1, last ver not set)
                raise ValueError(f'Only version {from_v} is supported (got {current})')
            return func(v1_path, *args, **kwargs)
        return wrapper
    return decorator


def global_cfg_converter(from_v, to_v, config_type: str):
    from_v = as_version(from_v)
    to_v = as_version(to_v)
    def decorator(func: Callable) -> Callable:
        GLOBAL_FILE_CONVERTERS.setdefault((from_v, to_v), {})[config_type] = func
        return func
    return decorator


# Project level converter decorator
def project_converter(from_v: str, to_v: str):
    """
    Register a project-level converter.

    Usage
    -----

    .. code-block:: python

        @register_project_converter('3.0', '3.1')
        def convert_project_3_0_to_3_1(exp_dir: Path) -> None:
            ...
    """
    from_v = as_version(from_v)
    to_v = as_version(to_v)

    def decorator(func: Callable) -> Callable:
        PROJECT_CONVERTERS[(from_v, to_v)] = func
        return func

    return decorator


def detect_config_type(cfg_path: Path) -> tuple[str, str]:
    """
    Return (canonical_name, scope) where scope is 'experiment' or 'global'.
    """
    name = ALTERNATIVES_REG.to_canonical(cfg_path.stem)
    scope = 'global' if ALTERNATIVES_REG.is_global_cfg(name) else 'experiment'
    return name, scope


def get_configs(v1_path, v2_path=''):
    v1_path = Path(v1_path).expanduser()
    if not v2_path:
        v2_path = v1_path.with_name(f'{v1_path.stem}_{VERSION_SUFFIX}.cfg')  # can't use with_suffix without a dot
    v2_path = v2_path.expanduser()
    return read_cfg(v1_path), read_cfg(v2_path, must_exist=False)


@cfg_converter('2.1', '3.0', 'sample')
@version_guard('2.1', '3.0')
def convert_sample_2_1_to_3_0(v1_path, v2_path=''):
    v1_path = Path(v1_path).expanduser().resolve()
    config_v1, config_v2 = get_configs(v1_path, v2_path)
    def v1_or_default(key):
        return config_v1.get(key, default_cfg[key])

    default_cfg = ConfigHandler.get_default_cfg('sample')

    # Copy general parameters
    config_v2['clearmap_version'] = '3.0.0'
    config_v2['base_directory'] = config_v1.get('base_directory', '')
    config_v2['sample_id'] = config_v1.get('sample_id', '')
    config_v2['use_id_as_prefix'] = v1_or_default('use_id_as_prefix')
    config_v2['default_tile_extension'] = v1_or_default('default_tile_extension')
    config_v2['comments'] = config_v1.get('comments', '')
    config_v2['channels'] = {}

    # Copy sample parameters
    channel_names = [k for k, v in config_v1['resolutions'].items() if v]
    for i, channel_name in enumerate(channel_names):
        if config_v1['src_paths'][channel_name] is None:
            continue
        config_v2['channels'][channel_name] = {
            'data_type': None,
            'extension': config_v1['src_paths'].get('tile_extension', 'ome.tif'),  # TODO: check if .get with dot
            'path': config_v1['src_paths'][channel_name],
            'resolution': config_v1['resolutions'][channel_name],
            'orientation': config_v1['orientation'],
            'comments': '',
            'slicing': {k: config_v1[f'slice_{k}'] for k in 'xyz'}
        }

    config_v2.write()
    return config_v2.filename


@cfg_converter('2.1', '3.0', 'cell_map')
@version_guard('2.1', '3.0')
def convert_cell_map_2_1_to_3_0(v1_path, v2_path='', channel_name='channel_0'):
    config_v1, config_v2 = get_configs(v1_path, v2_path)

    config_v2['clearmap_version'] = '3.0.0'
    config_v2[channel_name] = {
        'detection': config_v1['detection'],
        'cell_filtration': config_v1['cell_filtration'],
        'voxelization': config_v1['voxelization'],
        'run': config_v1['run'],
    }

    config_v2.write()
    return config_v2.filename


@cfg_converter('2.1', '3.0', 'alignment')
@version_guard('2.1', '3.0')
def convert_alignment_2_1_to_3_0(v1_path, v2_path='', sample_config=None):
    config_v1 = read_cfg(v1_path)
    v2_path = v2_path or v1_path

    out_stitching_cfg = _alignment_to_stitching_v3(v2_path, config_v1)

    out_registration_cfg = _alignment_to_registration_v3(v2_path, config_v1, sample_config)

    return out_stitching_cfg.filename, out_registration_cfg.filename


def _alignment_to_stitching_v3(output_path_base, config_v1):
    out_stitching_cfg = read_cfg(output_path_base.with_name(f'stitching_params.cfg'), must_exist=False)
    # Copy general parameters
    out_stitching_cfg['clearmap_version'] = '3.0.0'
    out_stitching_cfg['channels'] = {}
    # drop pipeline_name and conversion section
    # Copy stitching parameters
    channel_names = [k for k, use in config_v1['stitching']['run'].items() if use]
    for i, channel in enumerate(channel_names):
        out_stitching_cfg['channels'][channel] = {
            'use_npy': config_v1['conversion'].get('use_npy', True),
            'run': config_v1['stitching']['run'][channel],
            'layout_channel': channel,
        }
        if i == 0:  # By default, stitch other channels to the first one
            # This (dict(...)) is weird but required to get the extra indentation level
            out_stitching_cfg['channels'][channel]['rigid'] = dict(config_v1['stitching']['rigid'])
            # Rename project_thickness to projection_thickness
            out_stitching_cfg['channels'][channel]['rigid']['projection_thickness'] = (
                out_stitching_cfg['channels'][channel]['rigid'].pop('project_thickness'))
            out_stitching_cfg['channels'][channel]['wobbly'] = dict(config_v1['stitching']['wobbly'])
    out_stitching_cfg.write()
    return out_stitching_cfg


def _alignment_to_registration_v3(output_path_base, config_v1, sample_config):
    out_registration_cfg = read_cfg(output_path_base.with_name(f'registration_params.cfg'), must_exist=False)
    out_registration_cfg['clearmap_version'] = '3.0.0'
    # Copy registration parameters
    out_registration_cfg['verbose'] = config_v1['registration']['resampling']['verbose']
    if all(k in config_v1['registration']['atlas'].keys() for k in ('id', 'structure_tree_id', 'align_files_folder')):
        out_registration_cfg['atlas'] = {k: config_v1['registration']['atlas'][k]
                                         for k in ('id', 'structure_tree_id', 'align_files_folder')}
    else:
        out_registration_cfg['atlas'] = {
            'id': 'ABA 2017 - adult mouse - 25µm',
            'structure_tree_id': 'ABA json 2022',
            'align_files_folder': 'Alignment'
        }
    autofluo_params_files = [v for k, v in config_v1['registration']['atlas'].items() if k.startswith('align_reference')]
    resample = not (config_v1['registration']['resampling']['skip'])

    channel_names = sample_config['channels'].keys()
    reference_channel = [c for c, v in sample_config['channels'].items() if v['data_type'] == 'autofluorescence']
    if not reference_channel:
        reference_channel = 'autofluorescence'
    else:
        reference_channel = reference_channel[0]

    out_registration_cfg['channels'] = {
        reference_channel: {
            'resample': resample,
            'resampled_resolution': config_v1['registration']['resampling']['autofluo_sink_resolution'],
            'align_with': 'atlas',
            'moving_channel': MOVING_OTHER,  # The atlas moves onto the reference channel
            'params_files': autofluo_params_files,
            'landmarks_weights': [0] * len(autofluo_params_files),
        }
    }

    for channel in channel_names:
        if channel not in out_registration_cfg['channels']:
            out_registration_cfg['channels'][channel] = {
                'resample': resample,
                'resampled_resolution': config_v1['registration']['resampling']['raw_sink_resolution'],
                'align_with': reference_channel,
                'moving_channel': MOVING_OTHER,  # The reference channel moves onto the channel
                'params_files': [config_v1['registration']['atlas']['align_channels_affine_file']],
                'landmarks_weights': [0],
            }
    out_registration_cfg.write()
    return out_registration_cfg

@global_cfg_converter('2.1', '3.0', 'machine')
def convert_machine_2_1_to_3_0(v1_path, v2_path=''):
    return v1_path


def get_conversion_steps(previous_version: Version, new_version: Version) -> list[tuple[Version, Version]]:
    """
    Return a list of (from_v, to_v) steps to go from previous_version to new_version.

    Uses SUPPORTED_VERSIONS ordering; only upgrades are supported.
    """
    if previous_version == new_version:
        return []

    try:
        i = SUPPORTED_VERSIONS.index(previous_version)
        j = SUPPORTED_VERSIONS.index(new_version)
    except ValueError:
        raise NotImplementedError(
            f'Unsupported version(s): {previous_version} or {new_version}. '
            f'Supported: {SUPPORTED_VERSIONS}'
        )

    if i > j:
        raise NotImplementedError('Downgrades are not supported.')

    return [(SUPPORTED_VERSIONS[k], SUPPORTED_VERSIONS[k + 1]) for k in range(i, j)]


def convert(cfg_path, *, prev_v: str | Version = '2.1', new_v: str | Version = '3.0',
            backup: bool = False, overwrite: bool = False):
    """
    Convert a single config file between versions.

    - Detects type & scope via ALTERNATIVES_REG.
    - Chains multiple conversion steps if needed (2.1 → 3.0 → 3.1).
    """
    cfg_path = Path(cfg_path).expanduser().resolve()
    cfg_type, scope = detect_config_type(cfg_path)

    prev_v = as_version(prev_v)
    new_v = as_version(new_v)

    steps = get_conversion_steps(prev_v, new_v)
    if not steps:
        return cfg_path

    if backup:
        bak = cfg_path.with_suffix('.bak')
        if bak.exists():
            raise FileExistsError(f'Backup file already exists: {bak}')
        shutil.copyfile(cfg_path, bak)

    # Sample config is needed for alignment/processing conversions
    sample_cfg = None
    if scope == 'experiment' and cfg_type != 'sample':
        cfg_loader = ConfigHandler(cfg_path.parent)
        sample_cfg_path = cfg_loader.get_cfg_path('sample', must_exist=False)
        if Path(sample_cfg_path).exists():
            sample_cfg = read_cfg(sample_cfg_path)

    current_path = cfg_path

    for (from_v, to_v) in steps:
        if scope == 'global':
            registry = GLOBAL_FILE_CONVERTERS
        else:
            registry = FILE_CONVERTERS

        converters = registry.get((from_v, to_v), {})
        func = converters.get(cfg_type)
        if not func:
            raise NotImplementedError(
                f'No converter for {cfg_type} ({scope}) {from_v} → {to_v}'
            )

        # Decide output path for this step
        if overwrite and (from_v, to_v) == steps[-1]:
            # Last step: we will overwrite original file
            with tempfile.NamedTemporaryFile(suffix='.cfg', delete=False) as tmp:
                temp_out = Path(tmp.name)
            v2_path = temp_out
        else:
            v2_path = ''

        # Call converter – note: signatures vary slightly
        if cfg_type in ('alignment', 'processing'):
            res = func(current_path, v2_path, sample_config=sample_cfg)
        elif v2_path:
            res = func(current_path, v2_path)
        else:
            res = func(current_path)

        if isinstance(res, tuple):
            # Multi-output (e.g. alignment); we consider the last file the "main" one
            current_path = Path(res[-1])
        else:
            current_path = Path(res)

        # If overwrite on final step, move back onto original path
        if overwrite and (from_v, to_v) == steps[-1] and current_path != cfg_path:
            shutil.move(current_path, cfg_path)
            current_path = cfg_path

    return current_path

class ExperimentConfigConverter:
    def __init__(self, root: Path, app: QApplication):
        self.root = Path(root).expanduser().resolve()
        self.app = app
        self.cfg_loader = ConfigHandler(self.root)
        self._aborted = False

    def run(self):
        self._convert_sample()
        self._rename_channels()
        if self._aborted:
            return
        self._convert_alignment_and_cell_map()
        self._rename_assets()

    # each of these is 20–30 lines max, unit-testable
    def _convert_sample(self): raise NotImplementedError
    def _rename_channels(self): raise NotImplementedError
    def _convert_alignment_and_cell_map(self): raise NotImplementedError
    def _rename_assets(self): raise NotImplementedError



class ExperimentUpgrade_2_1_to_3_0(ExperimentConfigConverter):
    """
    Handles upgrade of a full experiment folder from 2.1 → 3.0.
    """

    def __init__(self, root: Path, app: QApplication):
        super().__init__(root, app)
        self.sample_cfg_path: Path | None = None
        self.alignment_cfg_path: Path | None = None
        self.cell_map_cfg_path: Path | None = None
        self.sample_cfg = None
        self.use_id_as_prefix: bool = False
        self.sample_id: str = ''
        self.new_channels: dict = {}

    def _convert_sample(self):
        # Get paths to the configuration files
        # FIXME: vasculature, batch, group_analysis if/when added
        self.sample_cfg_path, self.alignment_cfg_path, self.cell_map_cfg_path = [
            self.cfg_loader.get_cfg_path(name) for name in ('sample', 'alignment', 'cell_map')
        ]

        # Convert sample config
        v3_sample_cfg_path = convert(self.sample_cfg_path, prev_v='2.1', new_v='3.0',
                                     backup=True, overwrite=True)

        # Load converted sample
        self.sample_cfg = read_cfg(v3_sample_cfg_path)
        self.use_id_as_prefix = self.sample_cfg['use_id_as_prefix']
        self.sample_id = self.sample_cfg['sample_id']

    def _rename_channels(self):
        # Extract channels with paths
        channels = {name: data for name, data in self.sample_cfg['channels'].items() if data['path']}

        # Pop up dialog to rename channels and define data_type
        dialog = RenameChannelsDialog(channels)
        if dialog.exec() == QDialog.Accepted:
            self.new_channels = dialog.get_new_channels()
        else:
            self.new_channels = {}
            self._aborted = True
            return

        if not self.new_channels:
            self._aborted = True
            return

        # Rename channels in the v3 sample config file
        for old_name, (new_name, data_type) in self.new_channels.items():
            self.sample_cfg['channels'][new_name] = self.sample_cfg['channels'].pop(old_name)
            self.sample_cfg['channels'][new_name]['data_type'] = data_type
        self.sample_cfg.write()

    def _convert_alignment_and_cell_map(self):
        # alignment
        if self.alignment_cfg_path and Path(self.alignment_cfg_path).exists():
            convert(self.alignment_cfg_path, prev_v='2.1', new_v='3.0', backup=True, overwrite=False)

        # cell_map
        if self.cell_map_cfg_path and Path(self.cell_map_cfg_path).exists():
            convert(self.cell_map_cfg_path, prev_v='2.1', new_v='3.0', backup=True, overwrite=False)

    @staticmethod
    def fix_stray_underscore(name: str) -> str:
        """remove stray underscore before extension in name"""
        f_path = Path(name)
        if f_path.suffix and f_path.stem.endswith('_'):
            return f_path.stem[:-1] + f_path.suffix
        return name

    @staticmethod
    def remove_channel_word(name: str, channel_word: str) -> str:
        """
        Remove the channel word and one underscore next to it, so that no doubled underscore is left
        ('resampled_autofluorescence_x.tif' gives 'resampled_x.tif'). The underscore before the extension of a name
        which was only the word ('autofluorescence.tif' gives '.tif') is left to :meth:`fix_stray_underscore`.
        """
        for pattern in (f'_{channel_word}', f'{channel_word}_', channel_word):
            if pattern in name:
                return name.replace(pattern, '')
        return name

    def _rename_assets(self):
        files_to_rename, folders_to_rename, main_folder = self.__get_files_and_folders_to_rename()
        files_to_rename = self._compute_new_file_names(files_to_rename)
        files_to_rename = self._compute_elastix_folders_new_names(files_to_rename, folders_to_rename)

        renames = self.verify_renaming([Rename(main_folder / old_name, main_folder / new_name)
                                        for old_name, new_name in files_to_rename.items()])
        if self._aborted:
            return
        else:
            # Refused as a whole if it would overwrite a file, put back if it fails
            apply_renames(renames)

    def verify_renaming(self, renames: list[Rename]) -> list[Rename]:
        dialog = VerifyRenamingDialog(renames, title='Verify renaming',
                                      message='The files of the sample are renamed to the names of ClearMap 3. '
                                              'Untick a file to leave it as it is.')
        if dialog.exec() == QDialog.Accepted:
            return dialog.selected_renames
        self._aborted = True
        return []

    def _compute_elastix_folders_new_names(self, files_to_rename: dict[str, str], folders_to_rename: list[str]):
        """Handle the elastix folders renaming using channel info"""
        alignment_reference_channel = self.__get_autofluo_channel()
        regular_channel = self.__get_alignment_regular_channel()

        expr = Expression(str(Path(CHANNELS_ASSETS_TYPES_CONFIG['aligned']['basename']).parent))

        def channels_to_elx_folder(moving_channel: str, fixed_channel: str) -> str:
            """Use clearmap expression to build new folder name based on asset constants"""
            return expr.string(values={'moving_channel': moving_channel, 'fixed_channel': fixed_channel})

        out: dict[str, str] = deepcopy(files_to_rename)
        for folder in folders_to_rename:
            if not alignment_reference_channel:
                warnings.warn(f'No reference channel found in the sample config file, Skipping {folder} renaming.')
                continue
            # The folders of 2.1 start with the sample id if use_id_as_prefix, the new ones never do (see 'aligned')
            old_name = self._strip_sample_id(folder)
            if old_name == 'elastix_auto_to_reference':
                out[folder] = channels_to_elx_folder(moving_channel='atlas', fixed_channel=alignment_reference_channel)
            elif old_name == 'elastix_resampled_to_auto':
                out[folder] = channels_to_elx_folder(moving_channel=alignment_reference_channel, fixed_channel=regular_channel)

        return out

    def __get_alignment_regular_channel(self) -> str | None:
        data_channel = [name for name, section in self.sample_cfg['channels'].items()
                        if section['data_type'] != 'autofluorescence']
        data_channel = data_channel[0] if data_channel else None
        return data_channel

    def __get_autofluo_channel(self) -> str | None:
        alignment_reference_channel = [name for name, section in self.sample_cfg['channels'].items()
                                       if section['data_type'] == 'autofluorescence']
        alignment_reference_channel = alignment_reference_channel[0] if alignment_reference_channel else None
        return alignment_reference_channel

    def _compute_new_file_names(self, files_to_rename: dict[str, str]) -> dict[str, str]:
        """Compute new file names based on channel renaming and sample id prefixing."""
        out: dict[str, str] = {}
        for old_name in files_to_rename:
            new_name = old_name  # By default, keep same name
            new_name = self._strip_sample_id(new_name)

            if 'arteries' in old_name:
                new_channel = self.new_channels['arteries'][0]
                new_name = self.remove_channel_word(new_name, 'arteries')
            elif 'autofluorescence' in old_name:
                new_channel = next(
                    (name for name, data in self.new_channels.items() if data[1] == 'autofluorescence'),
                    None,
                )
                if new_channel:
                    new_name = self.remove_channel_word(new_name, 'autofluorescence')
            else:  # The old (<v3) 'raw' channel (meaning first non autofluo channel)
                new_channel = self.new_channels['raw'][0]

            # Add channel prefix if found
            if new_channel:
                new_name = f'{new_channel}_{new_name}'

            # Add prefix back if needed
            if self.use_id_as_prefix:
                new_name = f'{self.sample_id}_{new_name}'

            out[old_name] = self.fix_stray_underscore(new_name)
        return out

    def _strip_sample_id(self, new_name: str) -> str:
        if self.use_id_as_prefix and new_name.startswith(f'{self.sample_id}_'):
            new_name = new_name[len(f'{self.sample_id}_'):]
        return new_name

    def __get_files_and_folders_to_rename(self) -> tuple[dict[str, str], list[str], Path]:
        main_folder = self.root
        excluded_exts = ('.log', '.html', '.cfg', '.bak')

        assets = [f for f in main_folder.iterdir() if f.suffix not in excluded_exts]

        folders_to_rename = ['elastix_auto_to_reference', 'elastix_resampled_to_auto']
        if self.use_id_as_prefix:
            folders_to_rename = [f'{self.sample_id}_{f}' for f in folders_to_rename]
        folders_to_rename = [f for f in folders_to_rename if (main_folder / f).is_dir()]  # Not aligned yet: none
        files_to_rename = {str(f.name): str(f.name) for f in assets if (main_folder / f).is_file()}
        return files_to_rename, folders_to_rename, main_folder


@project_converter('2.1', '3.0')
def convert_2_1_to_3_0(main_folder='', create_app=True):
    app = ensure_qapp()
    app.setStyleSheet(qdarkstyle.load_stylesheet_pyqt5())

    if not main_folder:
        main_folder = get_directory_dlg('~/')
    if not main_folder:
        return

    upgrader = ExperimentUpgrade_2_1_to_3_0(main_folder, app)
    upgrader.run()


def migrate_vasculature_postprocessing_v3_0_to_v3_1(old_cfg: dict, merged: dict, default_cfg: dict,
        sample_cfg: dict | None = None) -> None:
    """
    Rename vessel_type_postprocessing thresholds from voxels to µm,
    and fix the arteries_min_radius misnomer.

    Conversion: old_vox × mean(spacing).
    spacing is read from sample config if available, otherwise
    falls back to a documented default with a warning.
    """
    # Try to get actual spacing from "vessels" channel in sample config
    spacing = None
    if sample_cfg is not None:
        for ch_name, ch_cfg in sample_cfg['channels'].items():
            if ch_cfg.get('data_type') == 'vessels':
                spacing = np.array(ch_cfg['resolution'], dtype=float)
                break

    if spacing is not None:
        vox_to_um_factor = float(np.mean(spacing))
    else:
        vox_to_um_factor = 1.9   # mean([1.625, 1.625, 2.5]) — documented fallback
        warnings.warn(
            f'No sample resolution found for vasculature config migration. '
            f'Using fallback vox→µm factor={vox_to_um_factor:.1f}. '
            f'Please verify vessel_type_postprocessing radius thresholds '
            f'in the converted config.',
            RuntimeWarning, stacklevel=2)

    pre_filt_path = ['vessel_type_postprocessing', 'pre_filtering']
    tracing_path  = ['vessel_type_postprocessing', 'tracing']
    capillaries_rm_path = ['vessel_type_postprocessing', 'capillaries_removal']

    # ── voxel radius → µm ────────────────────────────────────────────
    vox_to_um_renames = {
        'restrictive_vein_radius': 'restrictive_vein_radius_um',
        'permissive_vein_radius':  'permissive_vein_radius_um',
        'final_vein_radius':       'final_vein_radius_um',
    }
    for old_key, new_key in vox_to_um_renames.items():
        old_path = pre_filt_path + [old_key]
        new_path = pre_filt_path + [new_key]
        val = try_get_item_recursive(old_cfg, old_path, None)
        if val is not None:
            scaled_val = round(float(val) * vox_to_um_factor, 2)
            set_item_recursive(merged, new_path, scaled_val)
            del_item_recursive(merged, old_path)

    capillaries_rm_renames = {
        'min_artery_size': 'min_artery_component_edges',
        'min_vein_size': 'min_vein_component_edges',
    }
    for old_key, new_key in capillaries_rm_renames.items():  # REFACTOR: too similar to above
        old_p = capillaries_rm_path + [old_key]
        new_p = capillaries_rm_path + [new_key]
        val = try_get_item_recursive(old_cfg, old_p, None)
        if val is not None:
            set_item_recursive(merged, new_p, int(val))
            del_item_recursive(merged, old_p)

    # ── arteries_min_radius → arteries_min_noise_edges ───────────
    old_path = pre_filt_path + ['arteries_min_radius']
    new_path = pre_filt_path + ['arteries_min_noise_edges']
    val = try_get_item_recursive(old_cfg, old_path, None)
    if val is not None:
        set_item_recursive(merged, new_path, int(val))
        del_item_recursive(merged, old_path)

    # ── new tracing keys absent in 3.0 — fill from defaults if missing ───
    new_tracing_defaults = {
        'vein_trace_radius_um': try_get_item_recursive(default_cfg, tracing_path + ['vein_trace_radius_um'], 8.0),
        'artery_trace_radius_um': try_get_item_recursive(default_cfg, tracing_path + ['artery_trace_radius_um'], 6.4),
        'distance_to_surface_min': try_get_item_recursive(default_cfg, tracing_path + ['distance_to_surface_min'], 15.0),
        'artery_intensity_min': try_get_item_recursive(default_cfg, tracing_path + ['artery_intensity_min'], 200.0),
        'vein_intensity_min': try_get_item_recursive(default_cfg, tracing_path + ['vein_intensity_min'], 200.0),
    }
    for key, default_val in new_tracing_defaults.items():
        path = tracing_path + [key]
        if not has_item_recursive(merged, path):
            set_item_recursive(merged, path, default_val)

    del_item_recursive(merged, tracing_path + ['artery_trace_radius'])


def data_types_of_the_channels_of_the_pipeline(sample_config: dict, pipeline: str) -> dict[str, str]:
    return {channel: channel_config.get('data_type') for channel, channel_config in sample_config['channels'].items()
            if CONTENT_TYPE_TO_PIPELINE.get(channel_config.get('data_type')) == pipeline}


def performance_of_the_machine_config_of_3_0() -> dict:
    """
    The performance 3.0 kept in the machine config, which 3.1 keeps in the experiment configs. Empty without a
    machine config of 3.0: 3.1 does not carry it over to its own.
    """
    machine_config_of_3_0_path = ConfigHandler.get_global_path('machine', must_exist=False, version='3.0')
    if not machine_config_of_3_0_path.exists():
        return {}
    machine_config_of_3_0 = read_cfg(machine_config_of_3_0_path)
    performance_keys = ('n_processes_file_conv', 'n_processes_stitching', 'n_processes_resampling',
                        'n_processes_cell_detection', 'n_processes_binarization',
                        'detection_chunk_size_min', 'detection_chunk_size_max', 'detection_chunk_overlap')
    return {key: machine_config_of_3_0[key] for key in performance_keys if key in machine_config_of_3_0}


def block_processing_of_the_machine_config_of_3_0(n_processes_key: str) -> dict:
    """The block processing of a step of 3.0: its processes, and the detection chunks which all the steps shared"""
    performance = performance_of_the_machine_config_of_3_0()
    keys_in_3_1 = {n_processes_key: 'n_processes', 'detection_chunk_size_min': 'size_min',
                   'detection_chunk_size_max': 'size_max', 'detection_chunk_overlap': 'overlap'}
    return {key_in_3_1: performance[key_of_3_0] for key_of_3_0, key_in_3_1 in keys_in_3_1.items()
            if key_of_3_0 in performance}


def require_the_sample_config(sample_config: dict | None, *, section: str) -> dict:
    if sample_config is None:
        raise ClearMapConfigError(f'The upgrade of a {section} config from 3.0 needs the sample config of its '
                                  f'experiment, to know its channels.')
    return sample_config


def migrate_stitching_performance_v3_0_to_v3_1(old_cfg: dict, merged: dict, default_cfg: dict,
                                               sample_config: dict | None) -> None:
    """3.0 kept the processes of the file conversion and of the stitching in the machine config"""
    performance = performance_of_the_machine_config_of_3_0()
    for key_of_3_0, path in {'n_processes_file_conv': ['performance', 'file_conversion', 'n_processes'],
                             'n_processes_stitching': ['performance', 'stitching', 'n_processes']}.items():
        if key_of_3_0 in performance:
            set_item_recursive(merged, path, performance[key_of_3_0])


def migrate_registration_performance_v3_0_to_v3_1(old_cfg: dict, merged: dict, default_cfg: dict,
                                                  sample_config: dict | None) -> None:
    """3.0 kept the processes of the resampling in the machine config"""
    performance = performance_of_the_machine_config_of_3_0()
    if 'n_processes_resampling' in performance:
        set_item_recursive(merged, ['performance', 'resampling', 'n_processes'], performance['n_processes_resampling'])


def migrate_cell_map_performance_v3_0_to_v3_1(old_cfg: dict, merged: dict, default_cfg: dict,
                                              sample_config: dict | None) -> None:
    """3.0 kept the block processing of the cell detection in the machine config, 3.1 in each channel"""
    block_processing = block_processing_of_the_machine_config_of_3_0('n_processes_cell_detection')
    if not block_processing:
        return
    sample_config = require_the_sample_config(sample_config, section='cell_map')
    performance_of_the_channels = merged.setdefault('performance', {}).setdefault('channels', {})
    for channel in data_types_of_the_channels_of_the_pipeline(sample_config, 'CellMap'):
        performance = performance_of_the_channels.setdefault(
            channel, deepcopy(default_cfg['performance']['templates']['channel']))
        deep_merge(performance, {'detection': {'block_processing': block_processing}})


def migrate_vasculature_binarize_performance_v3_0_to_v3_1(old_cfg: dict, merged: dict, default_cfg: dict,
                                                          sample_config: dict | None) -> None:
    """3.0 kept the block processing of the binarize step in the machine config, 3.1 in each channel"""
    block_processing = block_processing_of_the_machine_config_of_3_0('n_processes_binarization')
    for performance in merged['performance']['binarization'].get('single_channels', {}).values():
        deep_merge(performance, {'binarize': {'block_processing': block_processing}})


def migrate_vasculature_binarization_v3_0_to_v3_1(old_cfg: dict, merged: dict, default_cfg: dict,
                                                  sample_config: dict | None) -> None:
    """
    3.0 kept the binarization of a vasculature channel at binarization.<channel>, its deep fill block sizes with it.
    3.1 reads them at binarization.single_channels.<channel> and performance.binarization.single_channels.<channel>,
    which start from the template of the data type of the channel.

    Until the vasculature tab was opened, 3.0 had no entry per channel but one per data type: binarization.vessels,
    and binarization.arteries for the arteries and the veins. A channel without an entry of its own takes that one.
    """
    sample_config = require_the_sample_config(sample_config, section='vasculature')
    binarization_of_3_0 = normalize_json_compat(old_cfg.get('binarization', {}))
    data_types_of_the_vasculature_channels = data_types_of_the_channels_of_the_pipeline(sample_config, 'TubeMap')

    binarization_of_the_channels, binarization_performance_of_the_channels = {}, {}
    for channel, data_type in data_types_of_the_vasculature_channels.items():
        key_of_the_data_type_in_3_0 = 'vessels' if data_type == 'vessels' else 'arteries'
        entry_of_3_0 = binarization_of_3_0.get(channel, binarization_of_3_0.get(key_of_the_data_type_in_3_0, {}))
        binarization = deepcopy(entry_of_3_0)
        deep_fill = binarization.get('deep_fill', {})
        deep_fill_block_sizes = {key: deep_fill.pop(key) for key in ('size_max', 'overlap') if key in deep_fill}

        template_name = vasculature_template_name(data_type)
        binarization_of_the_channels[channel] = deep_merge(
            deepcopy(default_cfg['binarization']['templates'][template_name]), binarization)
        binarization_performance_of_the_channels[channel] = deep_merge(
            deepcopy(default_cfg['performance']['binarization']['templates'][template_name]),
            {'deep_fill': {'block_processing': deep_fill_block_sizes}})

    merged['binarization'] = {key: value for key, value in merged['binarization'].items()
                              if key == 'combined' or key not in binarization_of_3_0}
    merged['binarization']['single_channels'] = binarization_of_the_channels
    merged['performance']['binarization']['single_channels'] = binarization_performance_of_the_channels


def performance_of_3_0_shared_by_the_channels(old_cfg: dict, performance_key: str, *, section: str,
                                              sample_config: dict | None) -> dict | None:
    """
    The performance 3.0 kept in each channel, or pair of channels, of a section, and 3.1 keeps once for the section:
    that of the first channel of the sample, with a warning when the others differ. None if no channel has one.
    """
    channels_of_the_sample = set(sample_config['channels']) if sample_config is not None else None
    performance_of_the_channels = {}
    for channel_key, channel_config in old_cfg.get('channels', {}).items():
        channels = compound_channel_parts(channel_key) or (channel_key,)
        is_in_the_sample = channels_of_the_sample is None or set(channels) <= channels_of_the_sample
        if is_in_the_sample and performance_key in channel_config:
            performance_of_the_channels[channel_key] = normalize_json_compat(channel_config[performance_key])
    if not performance_of_the_channels:
        return None

    (channel_kept, performance), *other_channels = performance_of_the_channels.items()
    channels_which_differ = [channel for channel, other_performance in other_channels
                             if other_performance != performance]
    if channels_which_differ:
        warnings.warn(f'The {section} channels of 3.0 had different {performance_key}, 3.1 has one for all the '
                      f'channels: the upgrade keeps that of {channel_kept}, not that of '
                      f'{", ".join(channels_which_differ)}.')
    return performance


def migrate_tract_map_performance_v3_0_to_v3_1(old_cfg: dict, merged: dict, default_cfg: dict,
                                               sample_config: dict | None) -> None:
    """3.0 kept the performance of the tract map in each channel (parallel_params), 3.1 once in performance"""
    parallel_params = performance_of_3_0_shared_by_the_channels(old_cfg, 'parallel_params', section='tract_map',
                                                                sample_config=sample_config)
    for channel_config in merged.get('channels', {}).values():
        channel_config.pop('parallel_params', None)
    if parallel_params is None:
        return

    paths_in_3_1 = {  # n_processes_resampling is left out: the tract map of 3.0 did not read it
        'n_processes_binarization': [['binarization', 'n_processes']],
        'n_processes_where': [['where', 'n_processes']],
        'n_processes_transform': [['transform', 'block_processing', 'n_processes']],
        'n_processes_label': [['label', 'block_processing', 'n_processes']],
        'min_point_list_size': [['transform', 'block_processing', 'size_min'],
                                ['label', 'block_processing', 'size_min']],
        'max_point_list_size': [['transform', 'block_processing', 'size_max'],
                                ['label', 'block_processing', 'size_max']],
    }
    for key_of_3_0, paths in paths_in_3_1.items():
        if key_of_3_0 in parallel_params:
            for path in paths:
                set_item_recursive(merged, ['performance', *path], parallel_params[key_of_3_0])


def migrate_colocalization_performance_v3_0_to_v3_1(old_cfg: dict, merged: dict, default_cfg: dict,
                                                    sample_config: dict | None) -> None:
    """3.0 kept the performance of the colocalization in each pair of channels, 3.1 once in performance"""
    performance = performance_of_3_0_shared_by_the_channels(old_cfg, 'performance', section='colocalization',
                                                             sample_config=sample_config)
    for channel_config in merged.get('channels', {}).values():
        channel_config.pop('performance', None)
    if performance is not None:
        deep_merge(merged.setdefault('performance', {}), performance)


def migrate_vasculature_v3_0_to_v3_1(old_cfg, merged, default_cfg, sample_config):
    migrate_vasculature_binarization_v3_0_to_v3_1(old_cfg, merged, default_cfg, sample_config)
    migrate_vasculature_binarize_performance_v3_0_to_v3_1(old_cfg, merged, default_cfg, sample_config)
    migrate_vasculature_postprocessing_v3_0_to_v3_1(old_cfg, merged, default_cfg, sample_config)


def migrate_registration_v3_0_to_v3_1(old_cfg: dict, merged: dict, default_cfg: dict, sample_config: dict) -> None:
    """
    3.0 wrote the moving_channel of a channel acquired with its partner with a space, and kept the processes of the
    resampling in the machine config
    """
    for channel_config in merged.get('channels', {}).values():
        if channel_config.get('moving_channel') == 'intrinsically aligned':
            channel_config['moving_channel'] = INTRINSICALLY_ALIGNED
    migrate_registration_performance_v3_0_to_v3_1(old_cfg, merged, default_cfg, sample_config)


def make_generic_3_0_to_3_1_converter(config_type: str,
                                      migration_func: Callable[[dict, dict, dict], None] | None = None):
    """
    Factory for trivial 3.0 → 3.1 converters, for both experiment and global configs.

    - Uses ALTERNATIVES_REG to decide whether to register as experiment or global.
    - Calls `migration_func` if provided
    - Writes to .yml (if no explicit v2_path is given).
    """
    # Normalize the name and decide scope once at import time
    canonical = ALTERNATIVES_REG.to_canonical(config_type)
    is_global = ALTERNATIVES_REG.is_global_cfg(canonical)

    cfg_conv_decorator = global_cfg_converter if is_global else cfg_converter

    @cfg_conv_decorator('3.0', '3.1', canonical)
    @version_guard('3.0', '3.1')
    def _convert_3_0_to_3_1(v1_path, v2_path='', sample_config=None):
        v1_path = Path(v1_path).expanduser().resolve()

        if not v2_path:
            v2_path = ConfigHandler.resolve_write_path(canonical, base_dir=v1_path.parent)
        v2_path = Path(v2_path).expanduser().resolve()

        cfg_v1 = read_cfg(v1_path)
        cfg_v2 = read_cfg(v2_path, must_exist=False)
        # RESET: erase any existing content in cfg_v2
        for key in list(cfg_v2.keys()):
            del cfg_v2[key]

        try:
            default_cfg = ConfigHandler.get_default_cfg(canonical)
        except Exception:
            default_cfg = {}

        merged = deepcopy(default_cfg)

        deep_merge(merged, cfg_v1)

        if migration_func is not None:  # Optional (and section specific)
            migration_func(cfg_v1, merged, default_cfg, sample_config)

        # COPY (shallow copy of top-level keys is enough;
        #       nested sections stay as config-like objects.)
        for key in merged.keys():
            cfg_v2[key] = merged[key]

        # Update metadata
        cfg_v2['clearmap_schema'] = 3
        cfg_v2['clearmap_version'] = '3.1.0'

        cfg_v2.write()
        return cfg_v2.filename

    return _convert_3_0_to_3_1


convert_sample_3_0_to_3_1 = make_generic_3_0_to_3_1_converter('sample')
convert_stitching_3_0_to_3_1 = make_generic_3_0_to_3_1_converter(
    'stitching', migration_func=migrate_stitching_performance_v3_0_to_v3_1)
convert_registration_3_0_to_3_1 = make_generic_3_0_to_3_1_converter(
    'registration', migration_func=migrate_registration_v3_0_to_v3_1)
convert_cell_map_3_0_to_3_1 = make_generic_3_0_to_3_1_converter(
    'cell_map', migration_func=migrate_cell_map_performance_v3_0_to_v3_1)
convert_tract_map_3_0_to_3_1 = make_generic_3_0_to_3_1_converter(
    'tract_map', migration_func=migrate_tract_map_performance_v3_0_to_v3_1)
convert_colocalization_3_0_to_3_1 = make_generic_3_0_to_3_1_converter(
    'colocalization', migration_func=migrate_colocalization_performance_v3_0_to_v3_1)
convert_vasculature_3_0_to_3_1 = make_generic_3_0_to_3_1_converter(
    'vasculature', migration_func=migrate_vasculature_v3_0_to_v3_1)
convert_batch_3_0_to_3_1 = make_generic_3_0_to_3_1_converter('batch_processing')
convert_group_analysis_3_0_to_3_1 = make_generic_3_0_to_3_1_converter('group_analysis')

convert_machine_3_0_to_3_1 = make_generic_3_0_to_3_1_converter('machine')


class ExperimentUpgrade_3_0_to_3_1(ExperimentConfigConverter):
    """
    Handles upgrade of a full experiment folder from 3.0 → 3.1.

    For this step, the only changes are:
    - switch configs from .cfg → .yml
    - add clearmap_schema: 3
    - bump clearmap_version to 3.1.0
    """

    def __init__(self, root: Path, app: QApplication):
        super().__init__(root, app)
        self.sample_cfg_path: Path | None = None

    def _convert_sample(self):
        # sample is optional; ConfigHandler will give us the “canonical” sample path
        self.sample_cfg_path = self.cfg_loader.get_cfg_path('sample', must_exist=False)
        if self.sample_cfg_path and Path(self.sample_cfg_path).exists():
            convert_sample_3_0_to_3_1(self.sample_cfg_path)

    def _rename_channels(self): pass

    def _rename_assets(self): pass

    def _convert_alignment_and_cell_map(self):
        """
        Convert all known experiment-level configs present in this folder.
        """
        converters = {
            'stitching': convert_stitching_3_0_to_3_1,
            'registration': convert_registration_3_0_to_3_1,
            'cell_map': convert_cell_map_3_0_to_3_1,
            'tract_map': convert_tract_map_3_0_to_3_1,
            'colocalization': convert_colocalization_3_0_to_3_1,
            'vasculature': convert_vasculature_3_0_to_3_1,
            'batch_processing': convert_batch_3_0_to_3_1,
            'group_analysis': convert_group_analysis_3_0_to_3_1,
        }

        sample_config = self.cfg_loader.get_cfg('sample', must_exist=False)
        for name, func in converters.items():
            cfg_path = self.cfg_loader.get_cfg_path(name, must_exist=False)
            if cfg_path and Path(cfg_path).exists():
                func(cfg_path, sample_config=sample_config)

@project_converter('3.0', '3.1')
def convert_3_0_to_3_1(main_folder: str | Path = '', create_app: bool = True):
    app = ensure_qapp()
    app.setStyleSheet(qdarkstyle.load_stylesheet_pyqt5())

    if not main_folder:
        main_folder = get_directory_dlg('~/')
    if not main_folder:
        return

    upgrader = ExperimentUpgrade_3_0_to_3_1(main_folder, app)
    upgrader.run()


def convert_versions(previous_version: str, new_version: str, *,
                     exp_dir: str | Path = '', create_app: bool = True):
    exp_dir = str(Path(exp_dir).expanduser().resolve())
    previous_version = as_version(previous_version)
    new_version = as_version(new_version)

    if previous_version == new_version:
        warnings.warn(f'No conversion needed: already at version {new_version}')
        return

    steps = get_conversion_steps(previous_version, new_version)

    for from_v, to_v in steps:
        converter = PROJECT_CONVERTERS.get((from_v, to_v))
        if not converter:
            raise NotImplementedError(
                f'No project converter registered for {from_v} → {to_v}. '
                f'Supported steps: {SUPPORTED_VERSIONS}')
        print(f'Converting {from_v} → {to_v}...')
        converter(exp_dir, create_app=create_app)
        print(f'✓ {from_v} → {to_v} complete')

    print(f'\n✓ Upgrade complete: {previous_version} → {new_version}\n')


def test():
    # Example usage
    convert_sample_2_1_to_3_0('/ClearMap/config/default_sample_params.cfg',
                                         '/tmp/test_sample_v3.cfg')

    convert_cell_map_2_1_to_3_0('/ClearMap/config/default_cell_map_params.cfg',
                                           '/tmp/test_cell_map_v3.cfg')


if __name__ == '__main__':
    # test()
    convert_2_1_to_3_0()
