#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cell_map
========

Per-channel cell detection, filtering, atlas alignment, and density mapping.

:class:`CellDetector` is the pipeline worker for the CellMap pipeline, initially
developped to analyze immediate early gene expression data from iDISCO+ cleared tissue [Renier2016]_.

.. image:: ../static/cell_abstract_2016.jpg
   :target: https://doi.org/10.1016/j.cell.2020.01.028
   :width: 300

.. figure:: ../static/CellMap_pipeline.png

  iDISCO+ and ClearMap: A Pipeline for Cell Detection, Registration, and 
  Mapping in Intact Samples Using Light Sheet Microscopy.


`CellDetector` processes a single fluorescence channel through the following steps:

1. **Cell detection** (:meth:`~CellDetector.run_cell_detection`) —
   background subtraction, maxima detection, and shape-based watershed
   segmentation via :mod:`~ClearMap.ImageProcessing.Experts.Cells`.
   Produces a raw cell table (``cells_raw``).
2. **Filtering** (:meth:`~CellDetector.filter_cells`) —
   thresholds on size and intensity; optional cortical-surface crust
   removal.  Produces a filtered table (``cells_filtered``).
3. **Atlas alignment** (:meth:`~CellDetector.atlas_align`) —
   transforms coordinates into atlas space via Elastix and annotates
   each cell with brain-region labels, hemisphere, and structure volume.
   Produces a per-cell Feather table.
4. **Voxelization** (:meth:`~CellDetector.voxelize`) —
   rasterises cell positions (with optional intensity weighting) into a
   density volume at atlas resolution for group statistics.
5. **Statistics export** (:meth:`~CellDetector.export_collapsed_stats`) —
   aggregates per-cell data into a per-structure CSV with counts, average
   size, and volumes for both hemispheres.

Configuration
-------------
Parameters are read from the ``cell_map`` config section:

* ``detection.background_correction.diameter``
* ``detection.maxima_detection.shape`` / ``h_max`` / ``saturation`` / ``saturated_size_max``
* ``detection.shape_detection.threshold`` / ``relative_cut`` / ``relative_cut_sigma``
* ``cell_filtration.thresholds.size`` / ``intensity``
* ``voxelization.radii``

Typical usage
-------------
Instances are normally created via
:class:`~ClearMap.pipeline_orchestrators.experiment_controller.ExperimentController`::

    detector = exp_ctrl.get_worker('cell_map', channel='cfos')
    detector.run_cell_detection()
    detector.filter_cells()
    detector.atlas_align()
    detector.voxelize()
    detector.export_collapsed_stats()

For scripted use without the GUI::

    from ClearMap.pipeline_orchestrators.sample_info_management import build_sample_manager
    from ClearMap.pipeline_orchestrators.cell_map import CellDetector

    sm  = build_sample_manager('/path/to/experiment')
    det = CellDetector(sm, sm.cfg_coordinator,
                       channel='cfos', registration_processor=reg)
    det.run_cell_detection()

See also
--------
:mod:`ClearMap.ImageProcessing.Experts.Cells` : Low-level detection algorithms.
:class:`~ClearMap.pipeline_orchestrators.registration_orchestrator.RegistrationProcessor` :
    Required for atlas alignment.
:mod:`ClearMap.Analysis.Measurements.Voxelization` : Density-map generation.
"""
from __future__ import annotations

import copy
import re
import warnings
from concurrent.futures.process import BrokenProcessPool
from typing import Optional, TYPE_CHECKING

import numpy as np
import pandas as pd

# noinspection PyPep8Naming
import ClearMap.IO.IO as clearmap_io
from ClearMap.IO import io_ops
from ClearMap.IO.assets_specs import weighted_sub_type
from ClearMap.IO.workspace2 import Workspace2

# noinspection PyPep8Naming
import ClearMap.Alignment.Elastix as elastix
# noinspection PyPep8Naming
import ClearMap.Alignment.Resampling as resampling
# noinspection PyPep8Naming
import ClearMap.ImageProcessing.Experts.Cells as cell_detection
# noinspection PyPep8Naming
import ClearMap.Analysis.Measurements.Voxelization as voxelization

from ClearMap.Utils.exceptions import MissingRequirementException, AssetNotFoundError
from ClearMap.Utils.utilities import sanitize_n_processes
from ClearMap.IO.asset_requirements import requires_assets, RequiredAsset

from ClearMap.config.config_coordinator import ConfigCoordinator

from ClearMap.pipeline_orchestrators.generic_orchestrators import ChannelPipelineOrchestrator


__author__ = 'Christoph Kirst <christoph.kirst.ck@gmail.com>, Charly Rousseau <charly.rousseau@icm-institute.org>'
__license__ = 'GPLv3 - GNU General Public License v3 (see LICENSE)'
__copyright__ = 'Copyright © 2020 by Christoph Kirst'
__webpage__ = 'https://idisco.info'
__download__ = 'https://github.com/ClearAnatomics/ClearMap'

from ClearMap.pipeline_orchestrators.sample_info_management import SampleManager
from ClearMap.pipeline_orchestrators.registration_orchestrator import RegistrationProcessor

if TYPE_CHECKING:
    from PyQt5.QtWidgets import QWidget


class CellDetector(ChannelPipelineOrchestrator):

    pipeline = 'CellMap'
    config_name = 'cell_map'

    def __init__(self, sample_manager: SampleManager = None, config_coordinator: ConfigCoordinator = None,
                 channel=None, registration_processor=None):
        super().__init__(config_coordinator)
        self.sample_manager: Optional[SampleManager] = None
        self.channel: Optional[str] = None
        self.registration_processor: Optional[RegistrationProcessor] = None
        self.workspace: Optional[Workspace2] = None
        self.cell_detection_re = ('Processing block',
                                  re.compile(r'.*?Processing block \d+/\d+.*?\selapsed time:\s\d+:\d+:\d+\.\d+'))
        if channel is None:
            raise ValueError(f'No channel specified. Please provide a channel name '
                             f'that matches one in the sample_params file.')
        self.setup(sample_manager, channel, registration_processor)

    def setup(self, sample_manager=None, channel_name=None, registration_processor=None):
        """
        Register the channel in the workspace once the sample is ready for it (see sample_ready).
        Idempotent: what is not given (sample manager, channel, registration processor) is the one
        already set, so that it can be called again without argument, e.g. by setup_if_needed.
        """
        self.sample_manager = sample_manager if sample_manager else self.sample_manager
        self.channel = channel_name if channel_name is not None else self.channel
        self.registration_processor = registration_processor if registration_processor is not None else self.registration_processor
        if self.sample_ready:
            self.workspace = self.sample_manager.workspace
            self.register_in_workspace()
            self._setup_done = True
        else:
            self._setup_done = False
            warnings.warn('SampleManager not setup, CellDetector setup incomplete')

    @property
    def detected(self):
        return self.get('cells', channel=self.channel, asset_sub_type='raw').exists()

    def post_process_cells(self):
        self.filter_cells()
        self.atlas_align()
        self.export_collapsed_stats()

    def set_voxelization_radii(self, voxelization_radii):
        if not isinstance(voxelization_radii, (list, tuple, np.ndarray)):
            raise ValueError('voxelization_radius must be a list, tuple or numpy array')
        if len(voxelization_radii) != 3:
            raise ValueError('voxelization_radius must have three elements (x,y,z)')
        if self.config is None:
            raise ValueError('CellDetector not properly initialized')
        self.patch_channel({'voxelization': {'radii': list(voxelization_radii)}})

    def list_valid_weighing_columns(self, sub_step: str | None= None):
        aligned = sub_step not in ('raw', 'filtered')
        cells_df = self.get_coords(coord_type=sub_step, aligned=aligned)
        excluded_columns = {'id', 'name', 'order', 'color', 'volume'}
        return set(cells_df.columns) - excluded_columns

    def voxelize(self, sub_step: str | None=None, weights_column=None):        # FIXME: add uncrusting ?
        """
        Unweighted voxelization (i.e. cell counts)
        This will draw a sphere of radius r around each cell and increment the voxel values.

        Parameters
        ----------
        sub_step: str | None
            If specified, will use the coordinates from the specified sub_step (e.g. 'aligned')
        weights_column: str | None
            If specified, this column in the cells table will be used to add weights to the
            voxelization spheres (e.g. for intensity voxelization).
            The column must be present in the cells table.

        Returns
        -------
            coordinates, counts_file_path: np.array, str
        """
        if weights_column is not None and weights_column not in self.list_valid_weighing_columns(sub_step=sub_step):
            raise ValueError(f'Column {weights_column} is invalid. '
                             f'Valid options are {self.list_valid_weighing_columns(sub_step)}')
        coordinates, cells, voxelization_parameter = self.get_voxelization_params(sub_step=sub_step)

        title = 'Voxelisation'
        suffix = 'counts'
        weights = None
        if weights_column:
            suffix = weighted_sub_type(suffix, weights_column)  # Formerly counts_<weights_column> (still read)
            title += f' weighted by {weights_column}'
            weights = self.get_cells_df()[weights_column]
        counts_asset = self.get('density', channel=self.channel, suffix=suffix)  # suffix: the sub-type may be dynamic
        counts_asset.delete(missing_ok=True)  # Remove previous counts file if exists
        self.set_watcher_step(title)

        voxelization.voxelize(coordinates, sink=counts_asset.path, weights=weights, **voxelization_parameter)  # WARNING: prange
        self.update_watcher_main_progress()
        return coordinates, counts_asset.path

    @requires_assets([RequiredAsset('density', asset_sub_type='counts', channel_attribute='channel')])
    def plot_voxelized_counts(self, arrange=True, parent=None):
        import ClearMap.Visualization.Plot3d as plot_3d
        scale = self.channel_cfg_view('registration')['resampled_resolution']
        return plot_3d.plot(self.get_path('density', channel=self.channel, asset_sub_type='counts'),
                            scale=scale, title='Cell density (voxelized)', lut='flame',
                            arrange=arrange, parent=parent)

    @requires_assets([RequiredAsset('stitched', channel_attribute='channel')])
    def create_test_dataset(self, slicing, debug='debug'):
        previous_status = self.workspace.debug
        self.workspace.debug = debug
        dbg_asset = self.get('stitched', channel=self.channel)
        dbg_asset.delete(missing_ok=True)  # Remove previous debug asset if exists
        self.workspace.debug = previous_status
        dbg_path = self.workspace.create_debug('stitched', channel=self.channel, slicing=slicing, debug=debug)
        self.update_watcher_main_progress()
        return dbg_path

    def get_voxelization_params(self, sub_step=''):
        voxelization_parameter = {
            'radius': self.config['voxelization']['radii'],
            'verbose': True
        }
        if self.workspace.debug:  # Path will use debug
            voxelization_parameter['shape'] = self.get('cells', channel=self.channel, asset_sub_type='shape').shape()
        elif self.registration_processor.was_registered:
            voxelization_parameter['shape'] = self.get('atlas', channel=self.channel, asset_sub_type='annotation').shape()
        else:
            voxelization_parameter['shape'] = self.sample_manager.resampled_shape(self.channel)
        if sub_step:  # Hack to compensate for the fact that the realigned makes no sense in
            cells, coordinates = self.get_coords(coord_type=sub_step, aligned=False)
        else:
            cells, coordinates = self.get_coords(coord_type=None, aligned=True)
        return coordinates, cells, voxelization_parameter

    def get_coords(self, coord_type='filtered', aligned=False):
        if coord_type not in ('filtered', 'raw', None):
            raise ValueError(f'Coordinate type "{coord_type}" not recognised')

        kwargs = {'asset_type': 'cells', 'channel': self.channel, 'asset_sub_type': coord_type}

        table_path = self.get_path(**kwargs, extension='.feather')
        if not table_path.exists():
            table_path = self.get_path(**kwargs, extension='.npy')  # Old tables
        if not table_path.exists():
            raise AssetNotFoundError(f'No cells table ({coord_type}) for channel {self.channel} '
                                     f'with extension .feather or .npy',
                                     asset_path=str(table_path.with_suffix('.feather')), asset_type='cells',
                                     asset_sub_type=coord_type, missing_step_name='cell detection')

        loaders = {'.feather': pd.read_feather, '.npy': np.load}
        table = loaders[table_path.suffix](table_path)

        axes = ['xt', 'yt', 'zt'] if aligned else ['x', 'y', 'z']
        coordinates = np.array([table[axis] for axis in axes]).T  # .T for (n, axes)
        return table, coordinates

    def atlas_align(self):
        """Atlas alignment and annotation """
        table, coordinates = self.get_coords(coord_type='filtered')
        df = pd.DataFrame({'x': coordinates[:, 0], 'y': coordinates[:, 1], 'z': coordinates[:, 2]})
        df['size'] = table['size']
        df['source'] = table['source']

        if self.registration_processor.was_registered:  # FIXME: check if should be registered and raise error
            coordinates_transformed = self.transform_coordinates(coordinates)
            annotator = self.registration_processor.annotator_of(self.channel)
            ref_channel_cfg = self.get_alignment_ref_channel_reg_cfg()
            atlas_resolution = ref_channel_cfg['resampled_resolution']
            extra_columns = annotator.get_columns(coordinates_transformed, atlas_resolution)  # OPTIMISE: parallel
            df = pd.concat([df, extra_columns], axis=1)
        else:
            warnings.warn('Atlas alignment requires a registered sample.'
                          'Skipping alignment and using resampled coordinates.')


        df.to_feather(self.get_path('cells', channel=self.channel, extension='.feather'))

    def transform_coordinates(self, coords):
        target_channel = 'atlas'  # FIXME: add control for target channel
        resampled_shape = self.sample_manager.resampled_shape(channel=self.channel)
        if resampled_shape is None:
            if target_channel == 'atlas':
                resampled_shape = self.get('atlas', channel=self.channel, asset_sub_type='reference').shape()
            else:
                raise ValueError(f'Resampled shape not found for channel {self.channel}')
        coords = resampling.resample_points(coords,
                                            original_shape=self.sample_manager.stitched_shape(channel=self.channel),
                                            resampled_shape=resampled_shape)

        if self.registration_processor.was_registered:
            for results_dir in self.registration_processor.get_transform_directories(self.channel, target_channel):
                coords = elastix.transform_points(coords, transform_directory=results_dir)

        return coords

    def filter_cells(self):
        """
        Keep the detected cells that are within the size and intensity thresholds of the config
        and, if cell_filtration.distance_from_surface_px is above 0, farther from the surface of the brain than that.
        """
        thresholds = {
            'source': self.config['cell_filtration']['thresholds']['intensity'],
            'size': self.config['cell_filtration']['thresholds']['size']
        }
        src_path = self.get_path('cells', channel=self.channel, asset_sub_type='raw')
        if not src_path.exists():
            raise MissingRequirementException(f'Cell detection not run yet (no file found at "{src_path}"),'
                                              f' cannot filter cells. Please run cell detection first.')
        dest_path = self.get_path('cells', channel=self.channel, asset_sub_type='filtered')
        cell_detection.filter_cells(source=src_path, sink=dest_path, thresholds=thresholds)
        # Absent from the config of the samples made before the distance was a setting: no filtering, as then
        distance_from_surface_px = self.config['cell_filtration'].get('distance_from_surface_px', 0)
        if distance_from_surface_px > 0:
            self._remove_cells_close_to_the_surface(dest_path, distance_from_surface_px)

    def _remove_cells_close_to_the_surface(self, filtered_cells_path, distance_from_surface_px: int):
        """Overwrite the filtered cells with those farther than distance_from_surface_px (atlas voxels) from the surface"""
        if not self.registration_processor.was_registered:
            raise MissingRequirementException(
                f'The cells of channel "{self.channel}" cannot be filtered by their distance from the surface of the '
                f'brain: the sample is not registered to the atlas. Register the sample or set the distance to 0.')
        table, coordinates = self.get_coords(coord_type='filtered')
        _, farther_than_threshold = self.remove_crust(coordinates=self.transform_coordinates(coordinates),
                                                      threshold=distance_from_surface_px, return_mask=True)
        io_ops.write(filtered_cells_path, table[farther_than_threshold])

    def run_cell_detection(self, tuning=False, save_maxima=False, save_shape=False, save_as_binary_mask=False):
        self.workspace.debug = tuning  # TODO: use context manager
        try:
            self._detect_cells(tuning=tuning, save_maxima=save_maxima, save_shape=save_shape,
                               save_as_binary_mask=save_as_binary_mask)
        finally:
            self.workspace.debug = False

    @requires_assets([RequiredAsset('stitched', channel_attribute='channel')])
    def _detect_cells(self, *, tuning, save_maxima, save_shape, save_as_binary_mask):
        """The cell detection of run_cell_detection, on the image of the status it set (the tuning subset if tuning)"""
        cell_detection_param = copy.deepcopy(cell_detection.default_cell_detection_parameter)
        cell_detection_param['illumination_correction'] = None  # WARNING: illumination or illumination_correction
        cell_detection_param['background_correction']['shape'] = self.config['detection']['background_correction']['diameter']
        cell_detection_param['maxima_detection']['shape'] = self.config['detection']['maxima_detection']['shape']
        maxima_config = self.config['detection']['maxima_detection']
        cell_detection_param['maxima_detection']['h_max'] = maxima_config['h_max']
        cell_detection_param['maxima_detection']['saturation'] = maxima_config.get('saturation')  # None in older configs
        cell_detection_param['maxima_detection']['saturated_size_max'] = maxima_config.get('saturated_size_max', 30)
        cell_detection_param['intensity_detection']['measure'] = ['source']
        cell_detection_param['shape_detection']['threshold'] = self.config['detection']['shape_detection']['threshold']
        shape_config = self.config['detection']['shape_detection']
        cell_detection_param['shape_detection']['relative_cut'] = shape_config.get('relative_cut')  # None in older configs
        cell_detection_param['shape_detection']['relative_cut_sigma'] = shape_config.get('relative_cut_sigma')
        if tuning:
            bkg_asset = self.get('cells', channel=self.channel, asset_sub_type='bkg')
            bkg_asset.delete(missing_ok=True)  # Remove previous background file if exists
            cell_detection_param['background_correction']['save'] = str(bkg_asset.path)

        shape_asset = self.get('cells', channel=self.channel, asset_sub_type='shape')
        if save_shape or tuning:
            shape_asset.delete(missing_ok=True)
            cell_detection_param['shape_detection']['save'] = str(shape_asset.path)
            # if save_as_binary_mask:
            # cell_detection_param['shape_detection']['save_dtype'] = 'bool'

        if save_maxima:
            maxima_asset = self.get('cells', channel=self.channel, asset_sub_type='maxima')
            maxima_asset.delete(missing_ok=True)
            cell_detection_param['maxima_detection']['save'] = str(maxima_asset.path)

        raw_cfg = self.cfg_coordinator.get_config_view(self.config_name)
        block_params = raw_cfg['performance']['channels'][self.channel]['detection']['block_processing']
        processing_parameter = copy.deepcopy(cell_detection.default_cell_detection_processing_parameter)
        # TODO: store as other dict and run .update(**self.extra_detection_params)
        processing_parameter.update(processes=sanitize_n_processes(block_params['n_processes']),
                                    size_min=block_params['size_min'], size_max=block_params['size_max'],
                                    overlap=block_params['overlap'], verbose=True)

        # TODO: round to processors
        stitched_asset = self.get('stitched', channel=self.channel)
        n_steps = self._get_n_blocks(stitched_asset.shape()[2])
        self.prepare_watcher_for_substep(n_steps, self.cell_detection_re, 'Detecting cells')
        try:
            dest_asset = self.get('cells', channel=self.channel, asset_sub_type='raw')
            dest_asset.delete(missing_ok=True)
            cell_detection.detect_cells(self.get_path('stitched', channel=self.channel), dest_asset.path,
                                        cell_detection_parameter=cell_detection_param,
                                        processing_parameter=processing_parameter,
                                        cancel_token=self.cancel_token)  # WARNING: prange inside multiprocess
                                                                   #  (including array processing and devolve points for vox)
            if save_shape and save_as_binary_mask and shape_asset.dtype() != 'bool':
                shape_asset.write(np.array(shape_asset.read().astype('bool')))
        except BrokenProcessPool as error:
            self._stop_after_broken_pool(f'cell detection of channel "{self.channel}"', error)
            return
        finally:
            self.update_watcher_main_progress()

    def export_as_csv(self):
        """
        Export the cell coordinates to csv

        .. deprecated:: 2.1
            Use :func:`atlas_align` and `export_collapsed_stats` instead.
        """
        warnings.warn("export_as_csv is deprecated and will be removed in future versions;"
                      "please use the new formats from atlas_align and export_collapsed_stats",
                      DeprecationWarning, 2)

        csv_file_path = self.get_path('cells', channel=self.channel, extension='.csv')
        self.get_cells_df().to_csv(csv_file_path)

    def export_collapsed_stats(self, all_regions=True):
        if not self.registration_processor.was_registered:  # atlas_align did not annotate the cells (P0012)
            warnings.warn(f'The statistics per brain structure of channel "{self.channel}" need a sample registered '
                          f'to the atlas. Skipping them.')
            return
        df = self.get_cells_df()

        collapsed = pd.DataFrame()
        relevant_columns = ['id', 'order', 'name', 'hemisphere', 'volume', 'size']
        for i in (0, 255):  # Split by hemisphere to group by structure and reconcatenate hemispheres after
            grouped = df[df['hemisphere'] == i][relevant_columns].groupby(['id'], as_index=False)

            tmp = pd.DataFrame()
            first = grouped.first()
            tmp['Structure ID'] = first['id']
            tmp['Structure order'] = first['order']
            tmp['Structure name'] = first['name']
            tmp['Hemisphere'] = first['hemisphere']
            tmp['Structure volume'] = first['volume']
            tmp['Cell counts'] = grouped.count()['name']
            tmp['Average cell size'] = grouped['size'].mean()['size']

            collapsed = pd.concat((collapsed, tmp))

        annotator = self.registration_processor.annotator_of(self.channel)
        if all_regions:  # Add regions even if they are empty
            uniq_ids = np.unique(annotator.atlas)
            tmp = pd.DataFrame({'Structure ID': uniq_ids, 'mock': ''})
            tmp['Structure name'] = annotator.convert_label(uniq_ids, key='id', value='name')
            df_mock = pd.DataFrame({'Hemisphere': [0, 255], 'mock': ''})
            tmp = tmp.merge(df_mock, on='mock').drop(columns='mock')
            vol_map = annotator.get_lateralised_volume_map(
                self.get_alignment_ref_channel_reg_cfg()['resampled_resolution'],
                self.get_path('atlas', channel=self.channel, asset_sub_type='hemispheres')
            )
            tmp['Structure volume'] = tmp.set_index(['Structure ID', 'Hemisphere']).index.map(vol_map.get)
            order_map = {int(id_): annotator.find(id_, key='id')['order'] for id_ in uniq_ids}
            tmp['Structure order'] = tmp['Structure ID'].map(order_map)
            collapsed = tmp.merge(collapsed[['Structure ID', 'Hemisphere', 'Cell counts', 'Average cell size']],
                                  how='left', on=['Structure ID', 'Hemisphere'])

        collapsed = collapsed.sort_values(by='Structure ID')

        csv_file_path = self.get_path('cells', channel=self.channel, asset_sub_type='stats', extension='.csv')
        collapsed.to_csv(csv_file_path, index=False)

    def plot_cells_3d_scatter_w_atlas_colors(self, raw=False, parent=None):
        import ClearMap.Visualization.Qt.Plot3d as qplot_3d
        from ClearMap.Visualization.Qt.widgets import Scatter3D
        import pyqtgraph as pg
        from matplotlib.colors import to_hex

        asset_properties = {'channel': self.channel}
        if raw:
            asset_properties['asset_type'] = 'stitched'
        else:
            if self.registration_processor.was_registered:
                asset_properties['asset_type'] = 'atlas'
                asset_properties['asset_sub_type'] = 'reference'
            else:
                warnings.warn('Dataset not registered, cannot be plotted onto reference atlas. ')
                return

        asset = self.get(**asset_properties)
        requirements = [(asset, asset.exists()), (self.df_path, self.df_path.exists())]
        if not all(ok for _, ok in requirements):
            raise MissingRequirementException(f'Cannot plot 3D scatter with atlas colors',
                                              missing_items=[r for r, ok in requirements if not ok],
                                              found_items=[r for r, ok in requirements if ok])
        dv = qplot_3d.plot(asset.path, title=f'{asset_properties["asset_type"].title()} and cells',  # FIXME: correct scaling for anisotropic if raw
                           arrange=False, lut='white', parent=parent)[0]

        scatter = pg.ScatterPlotItem()

        dv.view.addItem(scatter)
        dv.scatter = scatter

        df = self.get_cells_df()

        if raw:
            coordinates = df[['x', 'y', 'z']].values.astype(int)
            # coordinates = coordinates * np.array(self.sample_manager.config['resolutions']['raw'])
            # coordinates = coordinates.astype(int)  # required to match integer z  # FIXME: correct scaling for anisotropic
        else:
            coordinates = df[['xt', 'yt', 'zt']].values.astype(int)  # required to match integer z
            dv.atlas = self.get('atlas', channel=self.channel, asset_sub_type='annotation').read()
            dv.structure_names = self.registration_processor.annotator_of(self.channel).get_names_map()
        if 'hemisphere' in df.columns:
            hemispheres = df['hemisphere']
        else:
            hemispheres = None

        if 'id' in df.columns:
            unique_ids = np.sort(np.unique(df['id']))
            annotator = self.registration_processor.annotator_of(self.channel)
            # color_map = {id_: annotator.find(id_, key='id')['rgb'] for id_ in unique_ids}
            color_map = {id_: annotator.convert_label(id_, key='id', value='color_hex_triplet') for id_ in unique_ids}
            color_map[0] = np.array(to_hex((1, 0, 0)))  # default to red
            df['color'] = df['id'].map(color_map)
        else:
            df['color'] = to_hex((1, 0, 0))

        particle_size = self.config['detection']['background_correction']['diameter'][0]
        dv.scatter_coords = Scatter3D(coordinates, colors=df['color'].to_list(),
                                      hemispheres=hemispheres,
                                      z_radius=self.machine_config['particle_plot_z_sphere_radius'],
                                      marker_size=max(3, particle_size // 2))
        dv.refresh()
        return [dv]

    @property
    def df_path(self):
        feather_path = self.get_path('cells', channel=self.channel, extension='.feather')
        if feather_path.exists():
            return feather_path
        else:
            return self.get_path('cells', channel=self.channel)

    def get_cells_df(self):
        df_path = self.df_path
        if df_path.suffix == '.feather':
            return pd.read_feather(df_path)
        else:
            return pd.DataFrame(np.load(df_path))

    @requires_assets([RequiredAsset('cells', asset_sub_type='filtered', channel_attribute='channel'),
                      RequiredAsset('stitched', channel_attribute='channel')])
    def plot_filtered_cells(self, parent=None, smarties=False):
        import ClearMap.Visualization.Qt.Plot3d as qplot_3d
        from ClearMap.Visualization.Qt.widgets import Scatter3D
        import pyqtgraph as pg

        _, coordinates = self.get_coords('filtered')
        stitched_path = self.get_path('stitched', channel=self.channel)
        dv = qplot_3d.plot(stitched_path, title='Stitched and filtered cells', arrange=False,
                           lut='white', parent=parent)[0]
        scatter = pg.ScatterPlotItem()

        dv.view.addItem(scatter)
        dv.scatter = scatter

        dv.scatter_coords = Scatter3D(coordinates, smarties=smarties,
                                      z_radius=self.machine_config['particle_plot_z_sphere_radius'])
        dv.refresh()
        return [dv]

    def plot_background_subtracted_img(self):
        import ClearMap.Visualization.Plot3d as plot_3d
        src = self.get('cells', channel=self.channel, asset_sub_type='raw').open_ro()
        coordinates = np.column_stack([np.asarray(src[c]) for c in 'xyz'])
        p = plot_3d.list_plot_3d(coordinates)
        return plot_3d.plot_3d(self.get_path('stitched', channel=self.channel),
                               view=p, cmap=plot_3d.grays_alpha(alpha=1))

    def remove_crust(self, coordinates=None, threshold=3, return_mask=False):  # TODO: Add inplace option
        if coordinates is None:
            coordinates = self.get_coords('filtered', aligned=True)
        distance_to_surface = self.get('atlas', channel=self.channel, asset_sub_type='distance_to_surface').read()

        # Convert coordinates to integer and insure they are within the distance_to_surface array bounds
        int_coordinates = np.floor(coordinates).astype(int)  # TODO: check if floor required
        xs, ys, zs = int_coordinates.T
        xmax, ymax, zmax = distance_to_surface.shape
        within_atlas = (xs >= 0) & (xs < xmax) & (ys >= 0) & (ys < ymax) & (zs >= 0) & (zs < zmax)

        # Get the distance_to_surface values at the valid coordinates
        valid_coordinates = int_coordinates[within_atlas]
        dist_values = distance_to_surface[tuple(valid_coordinates.T)]

        uncrusted_coordinates = valid_coordinates[dist_values > threshold]
        if return_mask:
            farther_than_threshold = np.zeros(len(int_coordinates), dtype=bool)  # Outside the atlas is not in the brain
            farther_than_threshold[within_atlas] = dist_values > threshold
            return uncrusted_coordinates, farther_than_threshold
        else:
            return uncrusted_coordinates

    def preview_cell_detection(self, parent: Optional['QWidget'] = None, arrange: bool = True, sync: bool = True) -> list:
        import ClearMap.Visualization.Plot3d as plot_3d
        sources = [
            self.get_path('stitched', channel=self.channel),
            self.get_path('cells', channel=self.channel, asset_sub_type='bkg'),
            self.get_path('cells', channel=self.channel, asset_sub_type='shape')
        ]
        sources = [s for s in sources if s.exists()]  # Remove missing files (if not tuning)
        if not sources:
            raise MissingRequirementException('No files found for preview')
        titles = [s.name for s in sources]
        luts = ['white', 'white', 'random']
        return plot_3d.plot(sources, title=titles, arrange=arrange, sync=sync, lut=luts, parent=parent)

    def get_n_detected_cells(self):
        if self.get('cells', channel=self.channel, asset_sub_type='raw').exists():
            _, coords = self.get_coords(coord_type='raw')
            return np.max(coords.shape)  # TODO: check dimension instead
        else:
            return 0

    def get_n_filtered_cells(self):
        if self.get('cells', channel=self.channel, asset_sub_type='filtered').exists():
            _, coords = self.get_coords(coord_type='filtered')
            return np.max(coords.shape)  # TODO: check dimension instead
        else:
            return 0

    def plot_voxelized_intensities(self, arrange=True):
        import ClearMap.Visualization.Plot3d as plot_3d
        density_path = self.get_path('density', channel=self.channel, asset_sub_type='intensities')
        return plot_3d.plot(density_path, arrange=arrange)

    def _get_n_blocks(self, dim_size):
        raw_cfg = self.cfg_coordinator.get_config_view(self.config_name)
        perf_params = raw_cfg['performance']['channels'][self.channel]['detection']['block_processing']
        blk_size = perf_params['size_max']
        overlap = perf_params['overlap']
        n_blocks = int(np.ceil((dim_size - blk_size) / (blk_size - overlap) + 1))
        return max(1, n_blocks)

    def export_to_clearmap1_fmt(self):
        """
        ClearMap 1.0 export (will generate the files cells_ClearMap1_intensities, cells_ClearMap1_points_transformed,
        cells_ClearMap1_points necessaries to use the analysis script of ClearMap1.
        In ClearMap2 the 'cells' file contains already all this information)
        In order to align the coordinates when we have right and left hemispheres,
        if the orientation of the brain is left, will calculate the new coordinates for the Y axes,
        this change will not affect the orientation of the heatmaps, since these are generated from
        the ClearMap2 file 'cells'

        .. deprecated:: 2.1
            Use :func:`atlas_align` and `export_collapsed_stats` instead.
        """
        warnings.warn('Method "export_to_clearmap1_fmt" is deprecated and will be removed in future versions;'
                      'please use the new formats from atlas_align and export_collapsed_stats', DeprecationWarning, 2)
        cells = self.get_cells_df()  # Feather table or legacy structured .npy, always as a DataFrame
        clearmap1_format = {'points': ['x', 'y', 'z'],
                            'points_transformed': ['xt', 'yt', 'zt'],
                            'intensities': ['source', 'dog', 'background', 'size']}
        for sub_type, names in clearmap1_format.items():
            # ClearMap1 reads plain (n, k) .npy arrays. Without an explicit extension, the sink would
            # resolve to the table default (.feather), which cannot hold a bare array.
            sink = self.get_path('cells', channel=self.channel, asset_sub_type=f'ClearMap1{sub_type}',
                                 extension='.npy')
            data = cells.reindex(columns=names).to_numpy()  # missing columns become NaN, as before
            io_ops.write(sink, data)

    def convert_cm2_to_cm2_1_fmt(self):
        """Convert a ClearMap 2.0 cells file (structured .npy) to the annotated 2.1+ Feather table."""
        npy_path = self.get_path('cells', channel=self.channel, extension='.npy')
        if not npy_path.exists():
            raise MissingRequirementException(f'No ClearMap 2.0 cells file found at "{npy_path}"; nothing to convert.')
        cells = pd.DataFrame(np.load(npy_path))  # structured array: field names become columns
        df = pd.DataFrame({ax: cells[ax] for ax in 'xyz'})
        df['size'] = cells['size']
        df['source'] = cells['source']
        for ax in 'xyz':
            df[f'{ax}t'] = cells[f'{ax}t']
        df['order'] = cells['order']
        df['name'] = cells['name']

        coordinates_transformed = np.vstack([cells[f'{ax}t'] for ax in 'xyz']).T

        annotator = self.registration_processor.annotator_of(self.channel)
        hemisphere_label = annotator.label_points_hemispheres(coordinates_transformed)

        unique_labels = np.sort(df['order'].unique())  # WARNING: ClearMap2 used order as key (now deprecated)
        color_map = {lbl: annotator.find(lbl, key='order')['rgb'] for lbl in
                     unique_labels}  # WARNING RGB upper case should give integer but does not work
        id_map = {lbl: annotator.find(lbl, key='order')['id'] for lbl in unique_labels}

        atlas = self.get('atlas', channel=self.channel, asset_sub_type='annotation').read()
        atlas_scale = np.prod(self.get_alignment_ref_channel_reg_cfg()['resampled_resolution'])
        volumes = {_id: (atlas == _id).sum() * atlas_scale for _id in
                   id_map.values()}  # Volumes need a lookup on ID since the atlas is in ID space

        df['id'] = df['order'].map(id_map)
        df['hemisphere'] = hemisphere_label
        df['color'] = df['order'].map(color_map)
        df['volume'] = df['id'].map(volumes)

        df.to_feather(self.get_path('cells', channel=self.channel, extension='.feather'))
