"""
tabs
====

GUI tabs for ClearMap.

All the classes in this module are subclasses (direct or indirect) of the
``ExperimentTab`` and ``GroupTab`` classes which derive from ``GenericTab``
and provide the basic structure and methods that are common to all tabs.

Presentation
------------

Each **tab** manages a specific part of the processing pipeline and has its
own UI elements. It is composed of:

- `ui`: QWidget constructed from a `.ui` file that defines the layout and the widgets.
- `sample_manager`: handles the sample metadata and workspace.
- `sample_params`: experiment-level object that links the UI to the sample configuration file.
- `params`: tab specific parameter link object (UI - config).
  (For the `SampleInfoTab`, this is the `SampleParameters` object.)
- `name`: used to identify the tab in the GUI.
- `processing_type`: identifies the type of tab, one of (None, 'pre', 'post', 'batch').

Abstract tabs hierarchy
-----------------------

- **GenericTab**: base class for all tabs, handles the UI and channel pages.
- **ExperimentTab**: base for tabs tied to a single experiment
  (SampleInfo, Stitching, Registration, CellMap, TractMap, Colocalization).
- **PipelineTab**: base for Pre/Post-processing tabs.
- **PreProcessingTab** / **PostProcessingTab**: specialisation of
  PipelineTab that form the basis for concrete tabs.
- **GroupTab**: base for group/multi-experiment tabs.
- **BatchTab**: abstract tab for batch/group workflows (e.g. batch
  processing, group analysis).

Optionally, for ``Pipeline`` tabs (``PreProcessingTab`` and
``PostProcessingTab``), a ``worker`` object is used to handle the
processing steps and computation.

Tab setup flow
--------------

Setup order
***********

Typical calling sequence is:

- ``tab.setup``
- ``tab.set_params``

  - sets ``sample_params`` if not ``SampleInfoTab``
  - calls ``tab._set_params``
  - calls ``tab._setup_workers`` (for pipeline tabs)
  - calls ``tab.reconcile_channel_pages`` (if the tab has channel pages)
  - calls ``tab._load_config_to_gui`` (via params)
  - calls ``tab._bind_params_signals`` (for tab-specific signals)

Tabs with channels
******************

Some tabs can have channel pages.  Channel pages are created by
``add_channel_tab()`` (invoked from ``set_params()`` and, for tabs that
allow it, the ``(+)`` button).  To control the behaviour of this method,
the following methods can be implemented in the concrete tab classes:

- ``_setup_channel(page_widget, channel)`` (optional): additional setup
  for the UI (before binding).
- ``_bind_channel`` (**required**): wire channel-page-specific actions
  which are not automatically set through the params object attribute.

PipelineTab additional setup methods
************************************

- ``_setup_workers``: sets up the worker (Processor) which handles the
  computations associated with this tab. Called in ``set_params`` and
  also when the sample config is applied.

Processing steps
----------------

Pre/Post processing tabs expose worker orchestration methods.  UI widgets
are wired via ParamLinks (and bus events), while buttons typically call
small wrappers that run steps in threads and update progress dialogs.

====================
"""
from __future__ import annotations

__author__ = 'Charly Rousseau <charly.rousseau@icm-institute.org>'
__license__ = 'GPLv3 - GNU General Public License v3 (see LICENSE.txt)'
__copyright__ = 'Copyright © 2022 by Charly Rousseau'
__webpage__ = 'https://idisco.info'
__download__ = 'https://github.com/ClearAnatomics/ClearMap'


import functools
import re
import warnings

from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np
import pandas as pd
from PyQt5.QtCore import QSignalBlocker

from ClearMap.Utils.tag_expression import Expression

from PyQt5.QtWidgets import QApplication, QButtonGroup, QWidget, QDialog, QMessageBox
import pyqtgraph as pg
from natsort import natsorted

# app = QApplication.instance()
# if app is not None and app.applicationName() == 'ClearMap':
#     from PyQt5.QtWebEngineWidgets import QWebEngineView
from qdarkstyle import DarkPalette


from ClearMap.Analysis.graphs.graph_weights import weight_choices
from ClearMap.IO.assets_constants import DATA_CONTENT_TYPES
from ClearMap.IO.source.backends.tif_backend import parse_ome_info

from ClearMap.config.atlas import ATLAS_NAMES_MAP, STRUCTURE_TREE_NAMES_MAP
from ClearMap.config.compound_keys import PairKey, compound_is_oriented

from ClearMap.pipeline_orchestrators.batch_process import BatchProcessor

from ClearMap.Visualization.Matplotlib.PlotUtils import plot_sample_stats_histogram, plot_volcano
from ClearMap.Visualization.Qt.utils import link_dataviewers_cursors
from ClearMap.Visualization.Qt import Plot3d as plot_3d

from ClearMap.Utils.exceptions import (ClearMapVRamException, GroupStatsError, MissingRequirementException,
                                       ClearMapWorkspaceError, ClearMapValueError, ChannelsNotPixelAlignedError)
from ClearMap.Utils.events import (CfgChanged, UiPrepareRawDataForClearMap, UiRequestPlotMiniBrain,
                                   UiRequestPlotAtlas, UiOrientationChanged, UiCropChanged, ChannelDefaultsChanged,
                                   UiRequestLandmarksDialog, UiAlignWithChanged, UiVesselGraphFiltersChanged,
                                   RegistrationStatusChanged, UiBatchResultsFolderChanged, UiBatchGroupsChanged,
                                   UiChannelsChanged, WorkspaceChanged, UiRequestShowChannelOrientation)

from .dialog_helpers import option_dialog, make_splash, prompt_dialog, abort_retry_popup
from .dialogs import ResourceTypeToFolderDialog
from .exception_handler import handle_exception
from .tabs_interfaces import (PostProcessingTab, PreProcessingTab, BatchTab, ExperimentTab, GenericTab, PageKey,
                              run_until_aborted)
from .widgets import (PatternDialog, DataFrameWidget, LandmarksSelectorDialog,
                      CheckableListWidget, FileDropListWidget, ensure_inline_histogram,
                      GraphFilterList, NProcessesWidget, BlockProcessingWidget)
from .gui_utils_base import (format_long_nb, replace_widget, add_missing_combobox_items,
                             populate_combobox, delete_widget)
from .gui_utils_images import np_to_qpixmap
from .params import (VesselParams, SampleParameters, StitchingParams, CellMapParams, GroupAnalysisParams,
                     BatchProcessingParams, RegistrationParams, TractMapParams, ColocalizationParams,
                     align_with_choices, align_with_to_ui, reference_channel_choices)


if TYPE_CHECKING:
    from ClearMap.pipeline_orchestrators.experiment_controller import AnalysisGroupController
    from ClearMap.IO.tile_patterns import ChannelPatternSpec
    from .pipeline_widgets import LinearPipelineWidget
    from ClearMap.pipeline_orchestrators.registration_orchestrator import RegistrationProcessor
    from ClearMap.pipeline_orchestrators.stitching_orchestrator import StitchingProcessor
    from ClearMap.pipeline_orchestrators.cell_map import CellDetector
    from ClearMap.pipeline_orchestrators.tube_map import BinaryVesselProcessor, BinaryVesselProcessorSteps
    from ClearMap.pipeline_orchestrators.tube_map import VesselGraphProcessor
    from ClearMap.pipeline_orchestrators.tract_map import TractMapProcessor
    from ClearMap.pipeline_orchestrators.colocalization import ColocalizationProcessor

from ClearMap.pipeline_orchestrators.stitching_orchestrator import STITCHABLE_TILE_EXTENSIONS, supports_auto_overlap
from ClearMap.pipeline_orchestrators.tube_map import BinaryVesselProcessorSteps

INSUFFICIENT_V_RAM_TITLE = 'Insufficient VRAM'


class _BSplineStepAnswer(Enum):
    """The answers to the question asked before aligning a channel with the atlas without a B-spline step"""
    ADD_THE_STEP = 'Add the B-spline step'
    PROCEED_ANYWAY = 'Proceed anyway'
    CANCEL = 'Cancel'


# The cell parameter of the histograms of the cell filters, from top to bottom, with the names (in cell_map_params.ui)
# of the label and the controls of the filter it shows. The histogram goes above them.
CELL_FILTER_HISTOGRAM_WIDGETS = {
    'size': ('cellFilterSizeLabel', 'cellFilterThresholdSizeDoublet'),
    'source': ('cellFilterIntensityLabel', 'cellFilterThresholdIntensityDoublet'),
}


def ui_task_progress(title_fn: Callable, steps_fn: Callable) -> Callable:
    """
    Wraps a tab method that performs a task and updates the main progress.
    - title_fn(self) -> str    e.g. lambda s: "Group stats"
    - steps_fn(self) -> int    e.g. lambda s: len(s.params.selected_comparisons)
    """
    def deco(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(self, *_, **kwargs):
            title = title_fn(self)
            self.main_window.print_status_msg(title)
            steps = steps_fn(self)
            self.main_window.make_progress_dialog(title, n_steps=steps)
            try:
                return fn(self, **kwargs)
            finally:
                self.main_window.signal_process_finished()
        return wrapper
    return deco


class SampleInfoTab(ExperimentTab):
    """
    The tab manager to define the parameters of the sample.
    This refers to values that are intrinsic to the sample and the acquisition
    like resolution, orientation ...
    """
    def __init__(self, main_window, tab_idx: int, sample_manager=None):
        super().__init__(main_window, 'sample_tab', tab_idx)
        self.sample_manager = sample_manager

        self.channels_ui_name: str = 'channel_params'
        self.with_add_btn: bool = True  # Add (+) button to add channels
        self.detached: bool = False  # WARNING: To avoid calling update when channels are setup by
                                     #   the wizard

        self._preparation_offered: bool = False  # once-per-session auto-prompt guard

    def _set_params(self) -> None:
        exp_ctrl = self.main_window.experiment_controller
        self.params = SampleParameters(self.ui, event_bus=self._bus,
                                       plan_file_renames=exp_ctrl.plan_channel_file_renames,
                                       get_view=exp_ctrl.get_config_view,
                                       apply_patch=exp_ctrl.apply_ui_patch)

    def _bind_params_signals(self) -> None:
        self.subscribe(UiPrepareRawDataForClearMap, self.prepare_channel_raw_data)
        self.subscribe(UiRequestPlotMiniBrain, self.plot_mini_brain)
        self.subscribe(UiRequestPlotAtlas, self.display_atlas)
        self.subscribe(UiRequestShowChannelOrientation, self.go_to_orientation)

        self.subscribe(UiOrientationChanged, self.update_atlas)
        self.subscribe(UiCropChanged, self.update_atlas)

        self.subscribe(WorkspaceChanged, self._on_workspace_changed)

    def _get_channels(self) -> list[str]:
        return self.sample_manager.channels

    def _on_workspace_changed(self, event: WorkspaceChanged) -> None:
        if getattr(self, 'params'):
            self.params.shared_sample_params.src_folder = event.exp_dir

    def _bind(self) -> None:
        """
        Bind the signal/slots of the UI elements which are not
        automatically set through the params object attribute
        """
        ui = self.ui
        ui.channelsParamsTabWidget.addTabClicked.connect(self.add_channel_tab)

        ui.srcFolderBtn.clicked.connect(self.main_window.prompt_experiment_folder)

        ui.launchPatternWizardPushButton.clicked.connect(self.launch_pattern_wizard)
        ui.updateWorkspacePushButton.clicked.connect(self.sample_manager.update_workspace)

        ui.removeCurrentChannelToolButton.clicked.connect(self.remove_current_channel)
        ui.editWorkspaceFoldersPushButton.clicked.connect(self.edit_workspace_folders)

    def _bind_channel(self, page_widget: QWidget, channel: str) -> None:
        """
        Bind the signal/slots of the UI elements for `channel` which are not
        automatically set through the params object attribute
        """
        self.params.set_painting(True)
        content_types = natsorted(list(set(DATA_CONTENT_TYPES)))

        data_type_box = page_widget.dataTypeComboBox
        if data_type_box.count() != 0:
            raise RuntimeError(f'Channel page already bound, found the following items:'
                               f' {list(data_type_box.itemText(i) for i in range(data_type_box.count()))}')
        data_type_box.addItems(content_types)
        data_type_box.setCurrentText('undefined')  # FIXME: from cfg
        ext_box = page_widget.extensionComboBox
        if ext_box.count() == 0:  # REFACTOR: is the opposite even possible ?
            ext_box.addItems(STITCHABLE_TILE_EXTENSIONS)
        self.params.set_painting(False)

    def remove_current_channel(self) -> None:
        """Remove the current channel from the sample"""
        self.remove_channel(self.ui.channelsParamsTabWidget.current_channel())

    def remove_channel(self, channel: str) -> None:
        if self.params.pop(channel) is None:  # Nothing removed, or the config refused: its channel (and page) stay
            self.reconcile_channel_pages()

    def update_atlas(self, event) -> None:
        channel = event.channel_name
        aligner = self.exp_controller.get_worker('registration')
        try:
            aligner.update_atlas_asset(channel=channel)
        except KeyError as err:
            warnings.warn(f'Could not update atlas for channel {channel} because it is not in the workspace. '
                          f'Setting all atlases to None; {err}')
            aligner.setup_atlases()

    @property
    def src_folder(self) -> Path:
        return self.main_window.src_folder

    # @src_folder.setter
    # def src_folder(self, folder):
    #     self.exp_controller.exp_dir = folder

    def go_to_orientation(self, event: UiRequestShowChannelOrientation) -> None:
        """Show the orientation of the channel: the geometry section of its page in this tab"""
        channels_tab_widget = self.ui.channelsParamsTabWidget
        page = channels_tab_widget.get_channel_widget(event.channel_name)
        if page is None:
            return
        self.main_window.tabWidget.setCurrentWidget(self.ui)
        channels_tab_widget.setCurrentWidget(page)
        page.toolBox.setCurrentWidget(page.geometryPage)

    def launch_pattern_wizard(self) -> None:
        """
        Start the pattern selection wizard. This wizard helps create the
        pattern strings for the individual tiles, with specific characters
        representing the digits for the different axes.
        """
        self.detached = True
        if not str(self.src_folder):
            self.main_window.popup('Please select a source folder first.')
            return
        dlg = PatternDialog(self.src_folder, self.params,
                            min_file_number=self.main_window.preference_editor.params.pattern_finder_min_n_files,
                            tile_extension=self.params.shared_sample_params.default_tile_extension,
                            scan_folder=self.sample_manager.raw_data_folder,
                            excluded_folders=self.sample_manager.workspace_folders)
        if dlg.exec():
            specs = dlg.get_results()
            self._apply_pattern_specs(specs, raw_data_folder=dlg.raw_data_folder)
        self.detached = False

    def edit_workspace_folders(self) -> None:
        """
        Open a dialog to edit workspace.resource_type_to_folder and
        propagate changes via SampleManager.set_resource_type_to_folder().
        """
        if self.sample_manager is None:
            self.main_window.popup('Sample manager not available.')
            return

        if self.sample_manager.workspace is None:
            self.main_window.popup('Workspace not initialised yet.')
            return

        current = dict(self.sample_manager.workspace.resource_type_to_folder)

        dlg = ResourceTypeToFolderDialog(current, parent=self.main_window)
        if dlg.exec_() != QDialog.Accepted:
            return  # user cancelled

        new_mapping, migrate = dlg.result()

        try:
            plan = self.sample_manager.set_resource_type_to_folder(new_mapping, migrate=migrate, dry_run=False)
        except ClearMapWorkspaceError as e:
            self.main_window.popup(str(e))
            return

        status = 'updated' if plan else 'unchanged'
        self.main_window.print_status_msg(f'Workspace folder layout {status}.')

        print(self.sample_manager.workspace.info())

    def _apply_pattern_specs(self, specs: list["ChannelPatternSpec"], *, raw_data_folder: str):
        """
        Apply the new/update channels from the Wizard to the params

        Parameters
        ----------
        specs: list of ChannelPatternSpec
            The list of channel pattern specifications to apply
        raw_data_folder: str
            The folder the wizard scanned, as the sample config holds it
        """
        gui = self.main_window.gui_controller
        gui.begin_hydration()  # WARNING: required to avoid collisions with config and UI rebuild
        try:
            desired_channels = [s.name for s in specs]
            existing_channels = list(self.params.channels)

            # Remove obsolete channels
            obsolete_channels = set(existing_channels) - set(desired_channels)
            for ch in obsolete_channels:
                self.remove_channel(ch)

            # SORT BY CHANNEL INDEX if possible to match order in .ome xml
            def _maybe_channel_index(spec: "ChannelPatternSpec") -> int | None:
                # try to extract from pattern like C00 / _C01 / channel-02 etc.
                m = re.search(r'[Cc](\d{2})', spec.pattern_relpath)
                return int(m.group(1)) if m else None

            specs_sorted = sorted(specs, key=lambda s: (_maybe_channel_index(s) is None, _maybe_channel_index(s) or 1000))

            # Add / update channels
            channels_patch: dict[str, dict] = {}
            for i, pattern_spec in enumerate(specs_sorted):
                if isinstance(pattern_spec.extension, (list, tuple)):  # REFACTOR: find more elegant handling here
                    warnings.warn('Multiple extensions found, picking the first one.')
                    ext = pattern_spec.extension[0]
                else:
                    ext = pattern_spec.extension
                entry = {
                    'path': pattern_spec.pattern_relpath,
                    'data_type': pattern_spec.data_type,
                    'extension': ext,
                }
                # If we have a pattern, we can stitch:
                exp = Expression(pattern_spec.pattern_relpath)
                axes = exp.tag_names()  # e.g. ['Z', 'Y', 'X']
                first_tile = exp.string(values={axis: 0 for axis in axes})  # Ideally, pick min(axis) for each
                first_tile_path = Path(self.src_folder) / first_tile
                if first_tile_path.suffix == '.tif' and str(first_tile_path).endswith('.ome.tif'):
                    try:
                        ome_info = parse_ome_info(first_tile_path)
                    except (FileNotFoundError, Exception) as e:
                        warnings.warn(f'Could not parse OME metadata from {first_tile_path}: {e}')
                        ome_info = {}
                else:
                    ome_info = {}
                if ome_info.get('resolution') is not None:
                    res = ome_info['resolution']
                    if (isinstance(res, (list, tuple))
                            and len(res) == 3
                            and all(v in (1, 2, 3) for v in res)):
                        entry['resolution'] = list(res)
                if ome_info.get('channels_excitation') is not None:
                    entry['wavelength'] = ome_info['channels_excitation'][i]
                channels_patch[pattern_spec.name] = entry

            # Single submit_patch → adjusters see complete data_types → correct reference resolution
            self.main_window.experiment_controller.apply_ui_patch({'sample': {'raw_data_folder': raw_data_folder,
                                                                              'channels': channels_patch}})

            # Now create UI tabs from the fully reconciled config
            for pattern_spec in specs_sorted:
                if pattern_spec.name not in self.ui.channelsParamsTabWidget.get_channels_names():
                    self.add_channel_tab(pattern_spec.name)
                if pattern_spec.name in self.params:
                    self.params[pattern_spec.name].cfg_to_ui()

            self.publish(UiChannelsChanged(before=existing_channels, after=desired_channels))
        finally:
            gui.end_hydration()

    def plot_mini_brain(self, event: UiRequestPlotMiniBrain) -> None:
        """
        Plot the brain icon which represents the acquisition sample orientation graphically
        to help users pick the right orientation.
        """
        channel = self.params.get_channel_name(event.channel_index)
        aligner = self.exp_controller.get_worker('registration')
        mask, proj = aligner.project_mini_brain(channel)  # From the config only: no setup needed
        self.get_channel_ui(channel).miniBrainLabel.setPixmap(np_to_qpixmap(proj, mask))

    def display_atlas(self, event: UiRequestPlotAtlas) -> None:
        """Plot the atlas as a grayscale image in the viewer"""
        channel = self.params.get_channel_name(event.channel_index)
        aligner = self.exp_controller.get_worker('registration')
        self.wrap_plot(aligner.plot_atlas, channel)  # It sets the processor up, or the dialog says what to set

    def prompt_prepare_all_channels_raw_data(self, force: bool = False) -> None:
        """
        GUI wrapper for bulk raw-data preparation with user confirmation.

        Checks which pipeline-ready channels still need their working asset
        (npy tiles for tiled channels, stitched volume in npy for non-tiled)
        and presents a confirmation dialog before proceeding.

        Prompts automatically once per session on first call. Subsequent
        automatic calls are no-ops; the manual button bypasses this guard
        via force=True.

        Parameters
        ----------
        force : bool
            If True, include already-prepared channels and bypass the
            once-per-session guard. Intended for the manual re-import button.
        """
        if self._preparation_offered and not force:
            return

        stitching_worker = self.exp_controller.get_worker('stitching')
        candidates: list[tuple[str, str]] = []  # tuples of channel, btn_title
        for ch in self.sample_manager.pipeline_ready_channels:
            if stitching_worker.needs_raw_data_preparation(ch, force):
                candidates.append((ch, 'convert tiles' if self.sample_manager.is_tiled(ch) else 'stack/import'))

        self._preparation_offered = True

        if not candidates:
            return

        details = '\n'.join(f'  • {ch} ({action})' for ch, action in candidates)
        action = 'Re-import' if force else 'Import'
        if not prompt_dialog('Channel data import', f'{action} {len(candidates)} channel(s) into workspace?\n\n'
                                                    f'{details}\n\nThis prepares raw data for processing.'):
            return

        self.wrap_step(f'Preparing {len(candidates)} channel(s)',
                       stitching_worker.prepare_all_channels_raw_data,
                       step_kw_args={'force': force}, n_steps=len(candidates), nested=False)

    def prepare_channel_raw_data(self, event: UiPrepareRawDataForClearMap) -> None:
        """Per-channel 'stitched' asset creation from button."""
        stitching_worker = self.exp_controller.get_worker('stitching')
        stitching_worker.prepare_channel_raw_data(event.channel_name)


class StitchingTab(PreProcessingTab["StitchingProcessor"]):
    """
    The tab responsible for all the alignments, including the stitching and
    aligning to the atlas.
    """
    channels_ui_name = 'stitching_params'
    pipeline_name = 'stitching'

    def __init__(self, main_window, tab_idx: int, sample_manager=None):
        super().__init__(main_window, 'stitching_tab', tab_idx)

        self.sample_manager = sample_manager
        self.advanced_controls_names: list[str] = [
            'channel.useNpyCheckBox',
        ]

    def on_selected(self) -> None:
        self.update_plotable_channels()
        if self._selected_once:
            return
        return  # FIXME: re-enable after testing/fixing
        chans = self._get_channels()
        sample_view = self.main_window.experiment_controller.get_config_view()['sample']['channels']
        for chan in chans:
            if sample_view[chan]['extension'] == '.ome.tif':
                if prompt_dialog('Create layout from OME metadata',
                                 f'Channel {chan} uses .ome.tif files. '
                                 f'Creating the layout from OME metadata is faster. '
                                 f'Do you want to create the layout now ?'):
                    self.worker.create_layout_from_ome(channel=chan)

    def _load_config_to_gui(self) -> None:
        self.reconcile_channel_pages()
        self.params.reconcile_children_from_view()
        super()._load_config_to_gui()  # == self.params.cfg_to_ui()
        self._update_auto_overlap_availability()  # After cfg_to_ui which would re-untick the toggle
        self.update_plotable_channels()

    def _bind(self) -> None:
        """
        Bind the signal/slots of the UI elements which are not
        automatically set through the params object attribute
        """
        if not isinstance(self.ui.runChannelsCheckableListWidget, CheckableListWidget):
            self.ui.runChannelsCheckableListWidget = replace_widget(self.ui.runChannelsCheckableListWidget,
                                                                    CheckableListWidget(self.ui),
                                                                    self.ui.runGridLayout)
            self.ui.runChannelsCheckableListWidget.check_state_changed.connect(self.set_run_channel)

        if not isinstance(self.ui.plotChannelsCheckableListWidget, CheckableListWidget):
            self.ui.plotChannelsCheckableListWidget = replace_widget(self.ui.plotChannelsCheckableListWidget,
                                                                     CheckableListWidget(self.ui),
                                                                     self.ui.displayGridLayout)

        self.ui.runStitchingPushButton.clicked.connect(self.run_stitching)
        self.ui.displayStitchingPushButton.clicked.connect(self.plot_stitching_results)
        self.ui.displayStitchingClearPlots.clicked.connect(self.main_window.clear_plots)

        self.subscribe(CfgChanged, self._on_cfg_changed_extension)

    def _on_cfg_changed_extension(self, evt: CfgChanged) -> None:
        """A tile extension changed: the availability of the 'auto' overlap may have changed"""
        if any(k == 'sample' or k.startswith('sample.channels') for k in evt.changed_keys):
            self._update_auto_overlap_availability()

    def _update_auto_overlap_availability(self) -> None:
        """
        'auto' overlap is read from the OME metadata, only available for .ome.tif tiles.
        For other tiles, force manual overlaps in the channel pages.
        """
        try:
            sample_channels = self.main_window.experiment_controller.get_config_view()['sample']['channels']
        except (KeyError, TypeError, AttributeError):
            return  # Config not loaded yet
        for channel in self._get_channels():
            if channel not in self.params.channel_params:
                continue
            rigid = self.params[channel].stitching_rigid  # None if the layout comes from another channel
            if rigid is None:
                continue
            extension = str(sample_channels.get(channel, {}).get('extension', ''))
            has_ome = supports_auto_overlap(extension)
            rigid.set_auto_overlap_allowed(has_ome, reason=f'"auto" overlap needs OME metadata (.ome.tif tiles), '
                                                           f'but channel "{channel}" uses "{extension}" tiles: set the overlap manually.')

    def _after_channels_reconciled(self, desired_channels: list[str]) -> None:
        self._refresh_ui()
        self.update_plotable_channels()

    def _bind_params_signals(self) -> None:  # WARNING: not really params signals but hack necessary to update the UI
        self._refresh_ui()  # Force refresh on initial setup

        # self.subscribe(UiChannelsChanged, self.params.reconcile_children_from_view)
        # self.subscribe(UiChannelsChanged, self._refresh_ui)
        #   - page changes
        self.ui.channelsParamsTabWidget.currentChanged.connect(lambda _idx: self._refresh_ui())

    def _refresh_ui(self, event=None) -> None:
        """Keep layout combobox in sync with channels"""
        chans = self._get_channels()

        run_chans_widget = self.ui.runChannelsCheckableListWidget
        run_chans_widget.blockSignals(True)
        run_chans_widget.set_items(chans)
        for ch in chans:
            if ch in self.params.channel_params:
                run_chans_widget.set_item_checked(ch, bool(self.params[ch].shared.run))
        run_chans_widget.blockSignals(False)

        self._update_auto_overlap_availability()

        # refresh the layout combobox for the active page
        active_channel = self.ui.channelsParamsTabWidget.current_channel()
        if active_channel and active_channel in self.params.channel_params:
            self.params[active_channel].shared.refresh_layout_channel_items()

    def _set_params(self) -> None:
        self.params = StitchingParams(self.ui, event_bus=self._bus,
                                      get_view=self.main_window.experiment_controller.get_config_view,
                                      apply_patch=self.main_window.experiment_controller.apply_ui_patch)
                                      # self.ui.channelsParamsTabWidget is deduced from the UI

    def _get_channels(self) -> list[str]:
        return self.sample_manager.get_stitchable_channels()

    def _bind_channel(self, page_widget: QWidget, channel: str) -> None:
        """
        Bind the signal/slots of the UI elements for `channel` which are not
        automatically set through the params object attribute
        """
        buttons_functions = [
            ('previewStitchingPushButton', self.preview_stitching_dumb, {'color': True}),
            ('stitchingPreviewLevelsPushButton', self.preview_stitching_dumb, {'color': False}),
            ('stitchingPreviewRigidPushButton', self.preview_stitching_smart, {'asset_sub_type': 'aligned_axis'}),
        ]
        for btn_name, func, kwargs in buttons_functions:
            self._bind_btn(btn_name, func, channel, page_widget, **kwargs)
        self.ui.runChannelsCheckableListWidget.set_item_checked(channel, self.params[channel].shared.run)

    def set_run_channel(self, _, state: bool, channel: str) -> None:
        """
        Set the channels to run the stitching on

        Parameters
        ----------
        state : bool
            Whether the channel is checked
        channel : str
            The name of the channel
        """
        self.params[channel].shared.run = state

    def prompt_conversion(self, channel: str) -> str | None:
        """
        Prompt the user to convert the tiles to npy for efficiency

        Parameters
        ----------
        channel : str
            The channel to convert
        """
        if not self.sample_manager.has_npy(channel):
            choices = ['Yes', 'No', 'Cancel']
            choice = option_dialog('Convert tiles', 'This operation is much slower with tiff files. '
                                                    'Convert to npy for efficiency ?',
                                   options=choices)
            if choice == choices.index('Yes'):  # The tiles of this channel only, as asked
                self.wrap_step('Converting tiles', self.worker.prepare_channel_raw_data, step_args=[channel],
                               n_steps=0, abort_func=self.worker.stop_process, save_cfg=False, nested=False)
            elif choice == choices.index('Cancel'):
                return 'cancel'
        return None

    def preview_stitching_dumb(self, channel: str, color: bool) -> None:
        """
        Preview the stitching based only on a *dumb* overlay of the tiles
        i.e. only using the fixed guess overlap

        Parameters
        ----------
        channel : str
            The channel to preview
        color : bool
            Whether to stitch in chessboard or continuous grayscale
        """
        choice = self.prompt_conversion(channel)
        if choice == 'cancel':
            return
        stitched = self.worker.stitch_overlay(channel, color)
        if color:
            overlay = [pg.image(stitched)]
        else:  # TODO: make DataViewer work with 2D color
            overlay = plot_3d.plot(stitched, lut='flame', min_max=(100, 5000))
        self.main_window.setup_plots(overlay)

    def preview_stitching_smart(self, channel: str, asset_sub_type: str = 'aligned_axis') -> None:
        """
        Preview the stitching based on the actual stitching variable, rigid by default.

        Parameters
        ----------
        channel : str
            The channel to preview
        asset_sub_type : str
            One of ('aligned_axis', 'aligned', 'placed')
        """
        choice = self.prompt_conversion(channel)
        if choice == 'cancel':
            return
        n_steps = 1  # The rigid alignment
        self.wrap_step('Stitching', self.worker.align_channel_rigid,
                       step_args=[channel], step_kw_args={'_force': True},
                       n_steps=n_steps, abort_func=self.worker.stop_process)
        overlay = [pg.image(self.worker.plot_layout(channel=channel, asset_sub_type=asset_sub_type))]
        self.main_window.setup_plots(overlay)

    def run_stitching(self) -> None:
        """Run the actual stitching steps based on the values in the config file (set from the UI)."""
        stitcher = self.worker
        channels = stitcher.channels_to_stitch()
        if any(stitcher.should_convert_tiles(channel) for channel in channels):
            # Before the progress dialog of the stitching, in one of its own. Only what the run requires
            self.wrap_step('Converting tiles', stitcher.convert_tiles_required_to_stitch, step_args=[channels],
                           n_steps=0, abort_func=stitcher.stop_process, save_cfg=False, nested=False)
            if stitcher.stopped:
                return
        try:
            self.wrap_step('Stitching', stitcher.stitch, n_steps=stitcher.n_steps_to_run(channels),
                           abort_func=stitcher.stop_process, close_when_done=False)
        except MissingRequirementException as err:
            error_msg = str(err).replace('\n', '<br>')
            self.main_window.print_status_msg(f'Stopped stitching because of missing requirements: {error_msg}')

        self.update_plotable_channels()
        self.main_window.progress_watcher.finish()

    def update_plotable_channels(self) -> None:
        self.ui.plotChannelsCheckableListWidget.clear()
        for chan in self.sample_manager.stitchable_channels:
            # if not self.params[chan].skip:
            if self.sample_manager.get('stitched', channel=chan).exists():
                self.ui.plotChannelsCheckableListWidget.add_item(chan)
                # self.ui.plotChannelsCheckableListWidget.set_item_checked(chan, self.params[chan].plot)

    def plot_stitching_results(self, _) -> None:
        """Plot the stitched image in 3D in the viewer"""
        mode = self.ui.stitchingPlotModeComboBox.currentText()
        channels = self.ui.plotChannelsCheckableListWidget.get_checked_items() or []
        if not channels:
            return self.main_window.print_status_msg('No channels selected to plot')
        self.wrap_plot(self.worker.plot_stitching_results, channels=channels,
                       mode=mode, parent=self.main_window.centralWidget())


class RegistrationTab(PreProcessingTab['RegistrationProcessor']):
    pipeline_name = 'registration'  # WARNING: does that belong here (multiple change locations) ?
    channels_ui_name = 'registration_params'

    def __init__(self, main_window, tab_idx: int, sample_manager=None):
        super().__init__(main_window, 'registration_tab', tab_idx)
        self.sample_manager = sample_manager

        self.landmark_selector: LandmarksSelectorDialog | None = None

        self.advanced_controls_names: list[str] = [
            'advancedAtlasSettingsGroupBox',
            'channel.registrationRunResamplingPushButton',
            'channel.parameterFilesLabel',
            'channel.paramsFilesListWidget',
            'channel.addParamFilePushButton',
            'channel.removeParamFilePushButton',
            'channel.selectLandmarksPushButton',
            'channel.selectLandmarksPushButtonInfoToolButton',
            'channel.landmarksWeightsGroupBox',
            'channel.movingSelfRadioButton',  # Its points cannot be transformed yet (see ReversedRegistrationWarning)
        ]

    def _bind(self) -> None:
        """
        Bind the signal/slots of the UI elements which are not
        automatically set through the params object attribute
        """
        self.ui.registerPushButton.clicked.connect(self.run_registration)
        self.ui.plotRegistrationResultsPushButton.clicked.connect(self.plot_registration_results)
        self.ui.registrationGoToSampleOrientationPushButton.clicked.connect(self.go_to_reference_channel_orientation)

        self.__populate_atlas_comboboxes()

        self.subscribe(ChannelDefaultsChanged, self._on_bus_partner_defaults)
        self.subscribe(UiAlignWithChanged, self.handle_align_with_changed)

    def __populate_atlas_comboboxes(self) -> None:
        """Populate atlas and structure tree combo boxes from config"""
        add_missing_combobox_items(self.ui.atlasIdComboBox, ATLAS_NAMES_MAP.keys())
        add_missing_combobox_items(self.ui.structureTreeIdComboBox, STRUCTURE_TREE_NAMES_MAP.keys())

    def _after_channels_reconciled(self, desired_channels: list[str]) -> None:
        for ch in desired_channels:
            self.__update_channel_combo_boxes(ch)
        self.__update_reference_channel_combo_box()
        self._update_plotable_channels()

    def __update_reference_channel_combo_box(self) -> None:
        """Any channel of the registration can be the reference channel"""
        combo_box = self.ui.referenceChannelComboBox
        populate_combobox(combo_box, reference_channel_choices(self.worker.all_channels))
        with QSignalBlocker(combo_box):  # Showing the reference channel of the config is not an edit
            combo_box.setCurrentText(align_with_to_ui(self.worker.sample_manager.reference_channel_setting))

    def _on_channel_removed(self, channel_name: str) -> None:
        self._update_plotable_channels()

    def _on_bus_partner_defaults(self, event: ChannelDefaultsChanged) -> None:
        channel = self.ui.channelsParamsTabWidget.current_channel()
        if not channel or channel not in event.partners:
            return
        self.__update_channel_combo_boxes(channel)

    def __update_channel_combo_boxes(self, channel: str, page_widget: QWidget | None = None) -> None:
        """Update list of possible channels in combo boxes"""
        if page_widget is None:
            page_widget = self.ui.channelsParamsTabWidget.get_channel_widget(channel)
        if page_widget is None:
            raise ClearMapValueError(f'page_widget cannot be None for {channel=}')
        other_channels = list(set(self.worker.all_channels_to_register) - {channel})
        populate_combobox(page_widget.alignWithComboBox, align_with_choices(other_channels))

        partner_channel = self.worker.get_align_with(channel)

        # Showing the partner of the config is not an edit: no signal, or it would be written back to the config
        with QSignalBlocker(page_widget.alignWithComboBox):
            page_widget.alignWithComboBox.setCurrentText(align_with_to_ui(partner_channel))

    def _bind_params_signals(self) -> None:
        self.subscribe(UiRequestLandmarksDialog, self.launch_landmarks_dialog)
        self.subscribe(RegistrationStatusChanged, self._update_plotable_channels)
        for channel in self.worker.channels:
            self.__update_channel_combo_boxes(channel)
        self.__update_reference_channel_combo_box()
        self._update_plotable_channels()

    def _set_params(self) -> None:
        self.params = RegistrationParams(self.ui, event_bus=self._bus,
                                         get_view=self.main_window.experiment_controller.get_config_view,
                                         apply_patch=self.main_window.experiment_controller.apply_ui_patch)

    def _get_channels(self) -> list[str]:
        return self.sample_manager.pipeline_ready_channels  # All channels so we can decide whether to register in UI

    def _setup_channel(self, page_widget: QWidget, channel: str) -> None:
        self.__update_channel_combo_boxes(channel, page_widget)
        # alignment_files = [page_widget.paramsFilesListWidget.item(i).text() for i in
        #                    range(page_widget.paramsFilesListWidget.count())]  # no shortcut for standard QListWidget
        page_widget.paramsFilesListWidget = replace_widget(
            page_widget.paramsFilesListWidget,
            FileDropListWidget(page_widget,
                               page_widget.addParamFilePushButton,
                               page_widget.removeParamFilePushButton),
            page_widget.registrationChannelGridLayout)
        # page_widget.paramsFilesListWidget.addItems(alignment_files)  # Transfer existing files to new widget

    def _bind_channel(self, page_widget: QWidget, channel: str) -> None:
        """
        Bind the signal/slots of the UI elements for `channel` which are not
        automatically set through the params object attribute
        """
        # TODO: set value of comboboxes to good defaults
        page_widget.paramsFilesListWidget.itemsChanged.connect(self.params[channel].handle_params_files_changed)
        # self.params[channel].handle_params_files_changed()  # Force update
        page_widget.registrationRunResamplingPushButton.clicked.connect(
            functools.partial(self.resample_channel, channel))

    def go_to_reference_channel_orientation(self) -> None:
        """
        Show the orientation of the reference channel (the one aligned with the atlas) in the sample tab,
        that of the channel page shown there while no channel is the reference
        """
        reference_channel = self.sample_manager.reference_channel_setting
        if reference_channel not in self.sample_manager.channels:  # Undecided or no reference
            reference_channel = None
        self.publish(UiRequestShowChannelOrientation(channel_name=reference_channel))

    def setup_atlas(self) -> None:
        """Setup the atlas that corresponds to the orientation and cropping of the sample"""
        self.worker.setup_atlases()

    def clear_landmarks(self, channel: str) -> None:
        self.worker.clear_landmarks(channel)
        # TODO: use landmark_selector

    def launch_landmarks_dialog(self, event: UiRequestLandmarksDialog) -> None:
        if event.page_index < 0:  # The page of the channel is gone
            return
        channel = self.params.get_channel_name(event.page_index)
        # We have to keep reference to make it persistent but should be per channel
        self.landmark_selector = LandmarksSelectorDialog(
            fixed_image_path=self.worker.get_fixed_image(channel).path,
            moving_image_path=self.worker.get_moving_image(channel).path,
            fixed_image_landmarks_path=self.worker.get_elx_asset('fixed_landmarks',
                                                                  channel=channel).path,
            moving_image_landmarks_path=self.worker.get_elx_asset('moving_landmarks',
                                                                   channel=channel).path)
        self.landmark_selector.plot(lut=self.main_window.preference_editor.params.lut,
                                    parent=self.main_window.centralWidget())
        self.main_window.setup_plots(self.landmark_selector.data_viewers.values())

    def write_registration_landmark_coords(self, channel: str) -> None:
        """Write the corresponding landmarks to file for use in landmark optimised registration"""
        self.landmark_selector.write_coords()
        self.landmark_selector.dlg.close()
        self.landmark_selector = None

    def handle_align_with_changed(self, event: UiAlignWithChanged) -> None:
        channel = event.channel_name
        align_with = event.align_with
        if align_with == channel:
            raise ValueError(f'Cannot align {channel=} with itself')  # FIXME: popup instead of crashing whole app (QT anyway)
        if align_with is None:
            # Remove registration pipeline from channel
            return

        sample_mgr = self.sample_manager
        workspace = sample_mgr.workspace
        if not sample_mgr.workspace_ready:
            warnings.warn('Workspace not setup, cannot add registration pipeline')
            return

        if channel not in workspace:
            # The sample config is the truth: let the SampleManager (the only one to add sample channels)
            # bring the workspace in line with it. A no-op if it already is.
            sample_mgr.sync_workspace()
            workspace = sample_mgr.workspace
        if channel not in workspace:  # Config incomplete (path or data type): the worker registers it when it joins
            warnings.warn(f'Channel "{channel}" is not in the workspace yet (incomplete sample channels: '
                          f'{sample_mgr.incomplete_channels}): its registration assets are added once it is.')
            return
        self.worker.register_channel_in_workspace(channel)
        self.worker.parametrize_assets()

    def resample_channel(self, channel: str) -> None:
        self.worker.reset_stopped()
        self.main_window.make_progress_dialog('Registering', n_steps=2,
                                              abort=self.worker.stop_process, parent=self.main_window)
        self.setup_atlas()
        self.main_window.progress_watcher.increment_main_progress()
        self.sample_manager.delete_resampled_files(channel)
        self.wrap_step(f'Resampling {channel} for registration', self.worker.resample_channel,
                       step_kw_args={'channel': channel, 'increment_main': False})
        self.main_window.progress_watcher.finish()
        self.main_window.print_status_msg(f'Channel {channel} resampled for registration')

    def run_registration(self) -> None:
        """Run the actual registration between the sample and the reference atlas."""
        if not self._b_spline_step_settled():
            return
        # TODO: compute n_steps (part of processor; n_channels * n_steps_per_channel)
        self.worker.reset_stopped()
        self.main_window.make_progress_dialog('Registering', n_steps=4,
                                              abort=self.worker.stop_process, parent=self.main_window)
        self.setup_atlas()
        for i, channel in enumerate(self.params.keys()):
            if self.params[channel].resample:
                asset = self.worker.get('stitched', channel=channel)
                if not asset.exists():
                    asset = self.worker.get('raw', channel=channel)
                    if asset.is_tiled and not asset.is_complete:
                        self.main_window.progress_watcher.finish()
                        self.main_window.print_status_msg(f'Registration skipped because of missing tiles for {channel=}')
                        return
                try:
                    self.wrap_step(f'Resampling {channel} for registration', self.worker.resample_channel,
                                   bypass_exceptions=[FileExistsError], # FIXME: ResampledFileExistsError with recovery ??
                                   step_kw_args={'channel': channel, 'increment_main': (i != 0)})
                except FileExistsError:  # REFACTOR: factorise with the above
                    option_idx = option_dialog('Files exist',
                                               f'Resampled files exist for {channel}, do you want to: ',
                                               ['Delete and retry', 'Skip resampling and continue'])
                    if option_idx == 0:
                        self.sample_manager.delete_resampled_files(channel)
                        self.wrap_step(f'Resampling {channel} for registration', self.worker.resample_channel,
                                       step_kw_args={'channel': channel, 'increment_main': (i != 0)})
                    else:
                        continue
                if self.worker.stopped:  # Aborted: the whole registration stops
                    self.main_window.progress_watcher.finish()
                    self.main_window.print_status_msg('Registration aborted')
                    return
        self.main_window.wrap_in_thread(self.worker.align)  # FIXME: why not wrap_step
        self.main_window.progress_watcher.finish()
        self.main_window.print_status_msg('Registered')  # The plotable channels follow RegistrationStatusChanged

    def _b_spline_step_settled(self) -> bool:
        """
        Ask about the channels aligned with the atlas without a B-spline step, if any: add the step to their files,
        align them anyway, or cancel the registration. True to register.
        """
        channels_missing_b_spline = self.worker.channels_aligned_with_the_atlas_without_a_b_spline_step()
        if not channels_missing_b_spline:
            return True
        answers = list(_BSplineStepAnswer)  # In the order of the buttons
        answer_index = option_dialog('Alignment with the atlas without a B-spline step',
                                     f'{", ".join(channels_missing_b_spline)}: aligned with the atlas by an affine transform only, too '
                                     f'coarse for the annotation of the brain regions. Do you want to:',
                                     [answer.value for answer in answers], parent=self.main_window)
        if answer_index is None:  # The dialog was closed
            return False
        answer = answers[answer_index]
        if answer is _BSplineStepAnswer.ADD_THE_STEP:
            channels_patch = {channel: self.worker.alignment_files_extended_with_the_b_spline_step(channel)
                              for channel in channels_missing_b_spline}
            self.main_window.experiment_controller.apply_ui_patch({'registration': {'channels': channels_patch}})
        return answer is not _BSplineStepAnswer.CANCEL

    def _update_plotable_channels(self, event=None) -> None:
        if not self.worker.setup_complete:  # The channels to plot must be in the workspace
            return

        registered_channels = [ch for ch in self.params.keys() if self.worker.channel_was_registered(ch)]
        populate_combobox(self.ui.plotChannelComboBox, registered_channels)

    def plot_registration_results(self) -> None:
        """
        Plot the result of the registration between 2 channels. Either side by side or as a composite

        If the composite checkbox is checked, the two images are overlayed.
        Otherwise, they are displayed side by side
        """
        channel = self.params.shared_params.plot_channel
        composite = self.params.shared_params.plot_composite
        self.main_window.clear_plots()
        dvs, titles = self.worker.plot_registration_results(
            channel=channel, composite=composite, parent=self.main_window.centralWidget())
        self.main_window.setup_plots(dvs, graph_names=titles)
        if not composite:
            link_dataviewers_cursors(dvs)


class CellCounterTab(PostProcessingTab["CellDetector"]):
    """
    The tab responsible for the cell detection and cell coordinates alignment
    """
    channels_ui_name = 'cell_map_params'
    pipeline_name = 'cell_map'
    workers_are_global = False

    def __init__(self, main_window, tab_idx: int, sample_manager=None):
        super().__init__(main_window, 'cell_map_tab', tab_idx)

        self.sample_manager = sample_manager

        # pg.PlotWidget | None — updated by __plot_histograms
        self.cell_intensity_histogram: pg.PlotWidget | None = None
        self.cell_size_histogram: pg.PlotWidget | None = None

        self.advanced_controls_names: list[str] = [
            'channel.detectionShapeGroupBox',
            'channel.hMaxSinglet',
            'channel.cellMapPerformanceGroupBox',
            'channel.distanceFromSurfaceLabel',
            'channel.distanceFromSurfaceFrame',
            'channel.weigtsSourceLabel',
            'channel.voxelizationWeightsComboBox',
        ]

    # def get_worker(self, channel: Optional[str | Tuple[str, str]] = None,
    #                substep: Optional[str] = None) -> CellDetector:  # To help linter, we specialise
    #     return super().get_worker(channel, substep=substep)

    def on_selected(self) -> None:
        if not self.sample_manager.workspace:
            self.main_window.print_warning_msg('Workspace not initialised')
            return
        # WARNING: a channel to detect without path yet has a page, but is not in the workspace:
        #  its worker is not set up so it has no cells to count
        channels_in_workspace = self.sample_manager.complete_channels_to_detect
        for ch in self._get_channels():
            if ch in channels_in_workspace:
                self.update_cell_number(ch)

    def _bind(self) -> None:
        pass

    def _bind_params_signals(self) -> None:  # Execute at the end of finalise_set_params
        pass

    def _set_params(self) -> None:
        self.params = CellMapParams(self.ui, self.sample_params, event_bus=self._bus,
                                    get_view=self.main_window.experiment_controller.get_config_view,
                                    apply_patch=self.main_window.experiment_controller.apply_ui_patch)

    def _get_channels(self) -> list[str]:
        return self.params.relevant_channels

    def _setup_channel(self, page_widget: QWidget, channel: str) -> None:
        """
        Called once per channel page, before binding.
        Here we replace the placeholder with our BlockProcessingWidget.
        """
        bp_widget = BlockProcessingWidget(parent=page_widget)
        page_widget.detectionBlockProcessingWidget = replace_widget(
            page_widget.detectionPerfPlaceholder, bp_widget,
            layout=page_widget.cellDetectionPerfVerticalLayout)
        page_widget.voxelizationWeightsComboBox.clear()
        page_widget.voxelizationWeightsComboBox.addItems(
            ['None', 'size', 'source', 'x', 'xt', 'y', 'yt', 'z', 'zt', 'hemisphere'])

    def _on_channel_added(self, channel: str) -> None:
        """
        This is called at the end of add_channel_tab.
        At this point:
          - channel UI page exists
          - main CellMapParams knows the channel
        """
        page_widget = self.get_channel_ui(channel)
        if page_widget is None:
            return
        # Make sure the BlockProcessingWidget exists for this page
        if not hasattr(page_widget, 'detectionBlockProcessingWidget'):
            self._setup_channel(page_widget, channel)

        self.params.add_perf_channel(channel)

    def _bind_channel(self, page_widget: QWidget, channel: str) -> None:
        """
        Bind the signal/slots of the UI elements for `channel` which are not
        automatically set through the params object attribute
        """
        page_widget.toolBox.currentChanged.connect(self.handle_tool_tab_changed)
        page_widget.runCellMapColocalizationCompatibleCheckBox.setVisible(False)
        buttons_functions = [
            ('detectionPreviewTuningOpenPushButton', self.plot_debug_cropping_interface),  # TODO: add load icon
            ('detectionPreviewTuningCropPushButton', self.create_tuning_sample),
            ('detectionPreviewPushButton', self.run_tuning_cell_detection),
            ('previewCellFiltersPushButton', self.preview_cell_filter),
            ('runCellMapPushButton', self.run_channel),

            ('cellMapPlotVoxelizationPushButton', self.plot_cell_map_results),
            ('cellMap3dScatterOnRefPushButton', functools.partial(self.plot_labeled_cells_scatter, raw=False)),
            ('cellMap3dScatterOnStitchedPushButton', functools.partial(self.plot_labeled_cells_scatter, raw=True)),
        ]
        for btn_name, func in buttons_functions:
            self._bind_btn(btn_name, func, channel, page_widget)

    def make_colocalization_compatible(self, channel: str) -> None:
        page_widget = self.ui.channelsParamsTabWidget.get_channel_widget(channel)
        page_widget.runCellMapColocalizationCompatibleCheckBox.setVisible(True)
        self.params[channel].colocalization_compatible = True

    def setup_cell_param_histogram(self, cells: 'pd.DataFrame', plot_item: pg.PlotWidget | None,
                                   key: str = 'size', x_log: bool = False) -> pg.PlotWidget:
        """
        Plots the histogram of the cell parameter defined by key.

        Parameters
        ----------
        cells : pd.DataFrame
            The Cells dataframe containing one row per detected cell
        plot_item : pg.PlotWidget | None
            Existing widget to reuse; creates a new one if None.
        key : str
            The key (cell attribute) in the dataframe to plot.
             One of 'size' or 'source'
        x_log : bool
            X axis is logarithmic
        """
        values = cells[key].values
        hist, bin_edges = np.histogram(values, bins=20)
        if plot_item is None:
            widget = pg.plot(hist, bin_edges[:-1], pen=pg.mkPen(DarkPalette.COLOR_ACCENT_2))
        else:
            widget = plot_item
            widget.plot(hist, bin_edges[:-1], pen=pg.mkPen(DarkPalette.COLOR_ACCENT_2), clear=True)
        widget.setBackground(DarkPalette.COLOR_BACKGROUND_2)
        widget.setLogMode(x=x_log)
        return widget

    def voxelize(self, channel: str) -> None:
        """Creates the cell density plot"""
        if self.sample_manager.get('cells', channel=channel, postfix='filtered').exists():
            worker = self.get_worker(channel)
            self.wrap_step('Voxelization', worker.voxelize,
                           step_kw_args={'weights_column': self.params[channel].voxelization_weights},
                           abort_func=worker.stop_process, nested=False)
        else:
            self.main_window.popup('Could not run voxelization, missing filtered cells table. '
                                   'Please ensure that cell filtering has been run.', base_msg='Missing file')

    def plot_debug_cropping_interface(self, channel: str) -> None:
        """Plot the orthoslicer to select a subset of the sample for cell detection tests"""
        self.plot_slicer('detectionSubset', self.ui.channelsParamsTabWidget.get_channel_widget(channel),
                         self.params[channel], channel)

    def handle_tool_tab_changed(self, tab_idx: int) -> None:
        """
        Triggered when a new sub tab (tooltab) of the cell detection tab is selected.
        It will either plot the cell parameter distributions or update the cell count display.

        Parameters
        ----------
        tab_idx : int
        """
        channel = self.ui.channelsParamsTabWidget.current_channel()
        if tab_idx == 1:
            self.__try_plot_histograms(channel)
        elif tab_idx == 3:
            self.update_cell_number(channel)

    def __try_plot_histograms(self, channel: str) -> None:
        for sample_type in ('normal', 'debug'):
            old_status = self.sample_manager.workspace.debug
            try:
                self.sample_manager.workspace.debug = sample_type == 'debug'
                self.__plot_histograms(channel)
                break  # Exit as soon as any cells df is found
            except FileNotFoundError:
                end = 'skipping' if sample_type == 'debug' else 'trying debug'
                print(f'Could not find {sample_type} cells dataframe file, {end}')
            finally:
                self.sample_manager.workspace.debug = old_status
        else:
            self.main_window.popup('No cells file found, cannot display histograms yet')

    def __plot_histograms(self, channel: str) -> None:
        worker = self.get_worker(channel)
        cells_df, _ = worker.get_coords(coord_type='raw')
        self.cell_size_histogram = self.__plot_histogram(channel, cells_df, 'size', self.cell_size_histogram)
        self.cell_intensity_histogram = self.__plot_histogram(channel, cells_df, 'source', self.cell_intensity_histogram)

    def __plot_histogram(self, channel: str, cells_df: 'pd.DataFrame',
                         key: str, histogram: pg.PlotWidget | None) -> pg.PlotWidget:
        histogram = self.setup_cell_param_histogram(cells_df, histogram, key)
        page = self.get_channel_ui(channel)
        label_name, controls_name = CELL_FILTER_HISTOGRAM_WIDGETS[key]
        position = list(CELL_FILTER_HISTOGRAM_WIDGETS).index(key)
        ensure_inline_histogram(histogram, label=getattr(page, label_name), controls=getattr(page, controls_name),
                                row=2 * position, layout=page.cellDetectionThresholdsLayout)
        return histogram

    def run_tuning_cell_detection(self, channel: str) -> None:
        """Run the cell detection on a subset of the sample which was previously selected"""
        detector = self.get_worker(channel)
        self.wrap_step('Cell detection preview', detector.run_cell_detection,
                       step_kw_args={'tuning': True},
                       abort_func=detector.stop_process)
        if detector.stopped:
            return
        with self.debug_mode(channel, True):
            self.plot_detection_results(channel)

    def detect_cells(self, channel: str) -> None:  # TODO: merge w/ above w/ tuning option
        """Run the cell detection on the whole sample"""
        detector = self.get_worker(channel)
        coloc_compatible = self.params[channel].colocalization_compatible
        self.wrap_step('Detecting cells', detector.run_cell_detection,
                       step_kw_args={'tuning': False,
                                     'save_shape': self.params[channel].save_shape or coloc_compatible,
                                     'save_as_binary_mask': coloc_compatible},  # FIXME: seems to crash
                       abort_func=detector.stop_process)
        if detector.stopped:
            return
        if not self.sample_manager.get('cells', channel=channel, asset_sub_type='raw').exists():
            print('Cell detection aborted or failed. Exiting')
            return
        self.update_cell_number(channel)

    def post_process_cells(self, channel: str) -> None:  # WARNING: some plots in .post_process_cells() without UI params
        worker = self.get_worker(channel)
        self.wrap_step('Post processing cells', worker.post_process_cells, abort_func=worker.stop_process)
        if worker.stopped:  # TODO: check if we need a warning popup
            return
        self.update_cell_number(channel)

    def update_cell_number(self, channel: str) -> None:
        """Update the cell count number displayed based on the detected/filtered cell files"""
        worker = self.get_worker(channel)
        if worker is None:
            return
        params = self.params[channel]
        params.n_detected_cells = format_long_nb(worker.get_n_detected_cells())
        params.n_filtered_cells = format_long_nb(worker.get_n_filtered_cells())

    # def reset_detected(self):
    #     self.cell_detector.detected = False

    def plot_detection_results(self, channel: str) -> None:
        """Display the different steps of the cell detection in a grid to evaluate the filters"""
        dvs = self.wrap_plot(self.get_worker(channel).preview_cell_detection,
                             parent=self.main_window.centralWidget(), arrange=False, sync=True)
        if len(dvs) == 1:
            self.main_window.print_warning_msg('Preview not run, '
                                               'will only display stitched image for memory usage reasons')
        else:
            link_dataviewers_cursors(dvs)

    def plot_cell_filter_results(self, channel: str) -> None:
        """Plot the cells as colored dots on top of the raw image fraction used for tests"""
        self.wrap_plot(self.get_worker(channel).plot_filtered_cells, smarties=True, busy_title='Preparing cell markers')

    def plot_labeled_cells_scatter(self, channel: str, raw: bool = False) -> None:
        """
        Plot the cells as colored symbols on top of either the raw stitched (not aligned) image
        or the resampled (aligned) image
        """
        self.wrap_plot(self.get_worker(channel).plot_cells_3d_scatter_w_atlas_colors, raw=raw,
                       busy_title='Preparing cell markers')

    def __filter_cells(self, channel: str, is_last_step: bool = True) -> None:
        if self.sample_manager.get('cells', channel=channel, asset_sub_type='raw').exists():
            detector = self.get_worker(channel)
            self.wrap_step('Filtering cells', detector.filter_cells, n_steps=2 + (1 - is_last_step),
                           abort_func=detector.stop_process, close_when_done=False)
            self.wrap_step('Voxelizing', detector.voxelize, step_args=['filtered'],
                           step_kw_args={'weights_column': self.params[channel].voxelization_weights},
                           save_cfg=False, close_when_done=is_last_step)  # , main_thread=True)
        self.update_cell_number(channel)
        self.plot_cell_filter_results(channel)

    def preview_cell_filter(self, channel: str) -> None:  # TEST: circular calls
        with self.debug_mode(channel, True):
            self.__filter_cells(channel)

    def filter_cells(self, channel: str) -> None:
        self.__filter_cells(channel, is_last_step=False)
        detector = self.get_worker(channel)
        if detector.stopped:
            return
        self.wrap_step('Aligning', detector.atlas_align, abort_func=detector.stop_process, save_cfg=False)
        if detector.stopped:
            return
        detector.export_collapsed_stats()

    def run_cell_map(self) -> None:
        """Run the whole pipeline at once"""
        for channel in self.params.relevant_channels:
            self.run_channel(channel)

    def run_channel(self, channel: str) -> None:
        """Run the whole pipeline at once for a single channel"""
        self.update_cell_number(channel)
        detector = self.get_worker(channel)
        params = self.params[channel]
        if params.detect_cells:
            self.detect_cells(channel)
            if detector.stopped:
                return
        if params.filter_cells:
            self.post_process_cells(channel)
            if detector.stopped:
                return
        if params.voxelize:
            self.voxelize(channel)
            if detector.stopped:
                return
        if params.plot_when_finished:
            self.plot_cell_map_results(channel)

    def plot_cell_map_results(self, channel: str) -> None:
        """Plot the voxelization (density map) result"""
        self.wrap_plot(self.get_worker(channel).plot_voxelized_counts, arrange=False)


class TractMapTab(PostProcessingTab['TractMapProcessor']):
    """The tab responsible for the tract map processing and visualization."""
    pipeline_name = 'tract_map'
    channels_ui_name = 'tract_map_params'
    workers_are_global = False

    def __init__(self, main_window, tab_idx: int, sample_manager=None):
        super().__init__(main_window, 'tract_map_tab', tab_idx)
        self.sample_manager = sample_manager
        self.advanced_controls_names: list[str] = [# 'channel.tractMapAdvancedGroupBox'
            'performanceGroupBox',
        ]

    def _bind(self) -> None:
        self._build_performance_ui()

    def _bind_params_signals(self) -> None:
        pass

    def _build_performance_ui(self) -> None:
        gb = self.ui.performanceGroupBox  # FIXME: per channel ?

        if hasattr(gb, 'binarizationPerf'):
            return  # idempotent

        layout = gb.layout()

        def register_bp_widget(parent, title: str, layout) -> BlockProcessingWidget:
            widget = BlockProcessingWidget(parent=parent, title=title)
            layout.addWidget(widget)
            return widget

        def register_n_procs_widget(parent, label: str, layout) -> NProcessesWidget:
            widget = NProcessesWidget(parent=parent, label=label)
            layout.addWidget(widget)
            return widget

        # N processes only:
        # --- binarization
        gb.binarizationPerf = register_n_procs_widget(gb, label='Binarization n_processes', layout=layout)
        # --- where
        gb.wherePerf = register_n_procs_widget(gb, label='Where n_processes', layout=layout)

        # Full block_processing:
        # --- transform
        gb.transformBlock = register_bp_widget(gb, title='Transform block processing', layout=layout)
        # --- label
        gb.labelBlock = register_bp_widget(gb, title='Label block processing', layout=layout)

    def _set_params(self) -> None:
        self.params = TractMapParams(self.ui, self.sample_params, event_bus=self._bus,
                                     get_view=self.main_window.experiment_controller.get_config_view,
                                     apply_patch=self.main_window.experiment_controller.apply_ui_patch)

    def _get_channels(self) -> list[str]:
        return self.params.relevant_channels

    def _bind_channel(self, page_widget: QWidget, channel: str) -> None:
        buttons_functions = [
            ('tractMapComputeClippRangePushButton', self.compute_clipping_range),
            ('tractMapComputePixelsPercentRangePushButton', self.intensities_to_percentiles),
            ('tractMapPlotBinarizationThresholdsPushButton', self.plot_binarization_thresholds),
            ('tractMapPreviewTuningOpenPushButton', self.plot_debug_cropping_interface),
            ('tractMapPreviewTuningCropPushButton', self.create_tuning_sample),
            ('tractMapPreviewPushButton', self.run_tuning_tract_map),
            ('runTractMapPushButton', self.run_tract_map),
            ('tractMapPlotBinaryPushButton', self.plot_binary),
            ('tractMapPlotVoxelizationPushButton', self.plot_tract_map_results),
            ('tractMap3dScatterOnRefPushButton', functools.partial(self.plot_labeled_tracts_scatter, raw=False)),
            ('tractMap3dScatterOnStitchedPushButton', functools.partial(self.plot_labeled_tracts_scatter, raw=True)),
            # TODO: self.voxelize
        ]
        for btn_name, func in buttons_functions:
            self._bind_btn(btn_name, func, channel, page_widget)

    def run_tuning_tract_map(self, channel: str) -> None:
        # self.run_tract_map(channel, tuning=True)
        self.ui.channelsParamsTabWidget.get_channel_widget(channel).toolBox.setCurrentIndex(3)

    def run_tract_map(self, channel: str) -> None:
        tuning = self.ui.channelsParamsTabWidget.get_channel_widget(channel).tractMapStepsUseDebugCheckBox.isChecked()
        processor = self.get_worker(channel)

        with self.debug_mode(channel, debug_status=tuning):
            self.run_channel(channel, tuning=tuning)
            if processor.stopped:
                return

    def binarize_channel(self, channel: str) -> None:
        processor = self.get_worker(channel)
        self.wrap_step('Binarization', processor.binarize,
                       step_args=self.params[channel].clip_range,
                       abort_func=processor.stop_process)

    def extract_coordinates(self, channel: str, tuning: bool) -> None:
        processor = self.get_worker(channel)
        self.wrap_step('Extracting coordinates', processor.mask_to_coordinates,
                       step_kw_args={'as_memmap': True},
                       abort_func=processor.stop_process)
        if tuning:
            processor.shift_coordinates()

    def transform_coordinates(self, channel: str) -> None:
        processor = self.get_worker(channel)
        self.wrap_step('Transforming coordinates', processor.parallel_transform,
                       abort_func=processor.stop_process)

    def label_coordinates(self, channel: str) -> None:
        processor = self.get_worker(channel)
        self.wrap_step('Labeling coordinates', processor.label,
                       abort_func=processor.stop_process)

    def export_df(self, channel: str) -> None:
        processor = self.get_worker(channel)
        self.wrap_step('Exporting coordinates', processor.export_df,
                       step_kw_args={'asset_sub_type': None},
                       abort_func=processor.stop_process)

    def run_channel(self, channel: str, tuning: bool) -> None:
        params = self.params[channel]
        steps = [
            (params.binarize, lambda: self.binarize_channel(channel)),
            (params.extract_coordinates, lambda: self.extract_coordinates(channel, tuning=tuning)),  # mask to coords
            (params.transform_coordinates, lambda: self.transform_coordinates(channel)),
            (params.label_coordinates, lambda: self.label_coordinates(channel)),
            (params.voxelize, lambda: self.voxelize(channel)),
            (params.export_df, lambda: self.export_df(channel)),
        ]
        enabled_steps = [(label, fn) for (enabled, fn), label in zip(
            steps,
            ['Binarization', 'Coordinates', 'Transform',
             'Labeling', 'Voxelization', 'Export']) if enabled]

        if not enabled_steps:
            return

        processor = self.get_worker(channel)
        # Prime the watcher with total step count before any step runs
        n_steps = len(enabled_steps)
        processor.prepare_watcher_for_substep(n_steps, pattern=processor.block_re, title=f'Tract map ({channel})',
                                              increment_main=False)  # steps call increment_main themselves

        for _, fn in enabled_steps:
            fn()
            processor = self.get_worker(channel)  # re-fetch in case of reload
            if processor.stopped:
                return

    def voxelize(self, channel: str) -> None:
        worker = self.get_worker(channel)
        if worker.get('binary', asset_sub_type='coordinates_transformed').exists():
            self.wrap_step('Voxelization', worker.voxelize, abort_func=worker.stop_process, nested=False)
        else:
            self.main_window.popup('Could not run voxelization, missing transformed coordinates.',
                                   base_msg='Missing file')

    def plot_debug_cropping_interface(self, channel: str) -> None:
        """Plot the ortho-slicer to select a subset for tracts detection tests"""
        self.plot_slicer('detectionSubset', self.ui.channelsParamsTabWidget.get_channel_widget(channel),
                         self.params[channel], channel)

    def create_tuning_sample(self, channel: str) -> None:
        """Create an array from a subset of the sample to perform tests on"""
        super().create_tuning_sample(channel)
        self.sample_manager.workspace.debug = False  # FIXME

    def compute_clipping_range(self, channel: str) -> None:
        processor = self.get_worker(channel)
        # TODO: use wrap_step but must include return
        pixel_percents = self.params[channel].clipping_percents

        def _compute():
            low_intensity, high_intensity = processor.compute_clip_range(pixel_percents)
            self.params[channel].clip_range = [low_intensity, high_intensity]

        # To get pbar
        self.wrap_step('Compute clipping range', _compute, abort_func=processor.stop_process,
                       main_thread=True, nested=False)

    def intensities_to_percentiles(self, channel: str) -> None:
        """Convert the intensities to percentiles"""
        processor = self.get_worker(channel)
        low_intensity, high_intensity = self.params[channel].clip_range

        def _compute():
            low_percent, high_percent = processor.intensities_to_percentiles(low_intensity, high_intensity)
            self.params[channel].clipping_percents = [low_percent, high_percent]

        # To get pbar
        self.wrap_step('Intensities to percentiles', _compute, abort_func=processor.stop_process,
                       main_thread=True, nested=False)

    def plot_binary(self, channel: str) -> None:
        page = self.ui.channelsParamsTabWidget.currentWidget()
        debug = page.tractMapDebugCheckBox.isChecked()
        self.wrap_plot(self.get_worker(channel).plot_binary, debug=debug)

    def plot_binarization_thresholds(self, channel: str) -> None:
        page = self.ui.channelsParamsTabWidget.currentWidget()
        low_level_spin_box = page.binarizationThresholdsLowSpinBox_1
        high_level_spin_box = page.binarizationThresholdsHighSpinBox_2
        self.wrap_plot(self.get_worker(channel).plot_binarization_levels,
                       low_level_spin_box, high_level_spin_box)

    @GenericTab.ui_plot('Tract map voxelization')
    def plot_tract_map_results(self, channel: str):
        return self.get_worker(channel).plot_voxelized_counts()

    def plot_labeled_tracts_scatter(self, channel: str, raw: bool = False) -> None:
        self.main_window.clear_plots()
        tract_mapper = self.get_worker(channel)
        page = self.ui.channelsParamsTabWidget.get_channel_widget(channel)
        coords_source_is_debug = page.tractMapDebugCheckBox.isChecked()
        coords_target_is_debug = page.tractMapTargetDebugCheckBox.isChecked()
        self.wrap_plot(tract_mapper.plot_tracts_3d_scatter_w_atlas_colors, raw=raw,
                       coordinates_from_debug=coords_source_is_debug,
                       plot_onto_debug=coords_target_is_debug)


class VasculatureTab(PostProcessingTab['BinaryVesselProcessor']):
    """
    Tab for vasculature binarization, graph extraction and analysis.

    Two distinct workers are accessed via substep:
      - substep='binary'  → BinaryVesselProcessor
      - substep='graph'   → VesselGraphOrchestrator

    ..note::
        get_worker() is @overloaded so call sites resolve to the correct type automatically.
    """
    pipeline_name = 'vasculature'
    channels_ui_name = 'vasculature_params'
    workers_are_global = True
    _workers_sub_steps = ('binary', 'graph')

    def __init__(self, main_window, tab_idx: int, sample_manager=None):
        super().__init__(main_window, 'vasculature_tab', tab_idx)

        self.sample_manager = sample_manager

        self.advanced_controls_names: list[str] = [
            'channel.binarizationPerformanceGroupBox',
            'graphPerformanceGroupBox',
        ]

    # ---- setup --------------------------------------------------------------

    def _bind(self) -> None:
        """
        Bind the signal/slots of the UI elements which are not
        automatically set through the params object attribute
        """
        # WARNING: cannot go in __init__ because needs to come after setup of tab ui
        self.filters_list_widget = GraphFilterList(layout=self.ui.filterParamsVerticalLayout, parent=self.ui)
        # ######################################## BINARIZATION ##############################
        # WARNING: some buttons need channels so setup when processor is defined
        self.ui.binarizationCombinePushButton.clicked.connect(self.combine)

        self.ui.binarizationPlotSideBySidePushButton.clicked.connect(
            functools.partial(self.plot_binarization_results, plot_side_by_side=True))
        self.ui.binarizationPlotOverlayPushButton.clicked.connect(
            functools.partial(self.plot_binarization_results, plot_side_by_side=False))

        # ######################################## GRAPH ##############################
        self.ui.buildGraphSelectAllCheckBox.stateChanged.connect(self.__select_all_graph_steps)
        self.ui.buildGraphPushButton.clicked.connect(self.build_graph)
        self.ui.unloadGraphsPushButton.clicked.connect(self.unload_temporary_graphs)

        self.ui.postProcessVesselTypesPushButton.clicked.connect(self.post_process_graph)

        # ######################################## DISPLAY ##############################
        # slicer
        self.ui.graphSlicerButtonBox.connectOpen(self.plot_graph_type_processing_chunk_slicer)

        self.ui.plotGraphPickRegionPushButton.clicked.connect(self.pick_region)
        self.ui.plotGraphChunkPushButton.clicked.connect(self.display_graph_chunk_from_cfg)
        self.ui.plotGraphClearPlotPushButton.clicked.connect(self.main_window.clear_plots)

        self.ui.addFilterPushButton.clicked.connect(self.add_graph_filter)
        self.ui.applyFiltersPushButton.clicked.connect(self.apply_graph_filters)
        self.subscribe(UiVesselGraphFiltersChanged, self.update_file_suffix)

        self.ui.voxelizeGraphPushButton.clicked.connect(self.voxelize)
        self.ui.plotGraphVoxelizationPushButton.clicked.connect(self.plot_voxelization)
        self.ui.runAllVasculaturePushButton.clicked.connect(self.run_all)

        self.ui.saveStatsPushButton.clicked.connect(self.save_stats)

        self._setup_graph_perf()  # TODO: check if best place to call

    def _set_params(self) -> None:
        self.params = VesselParams(self.ui, self.sample_params, event_bus=self._bus,
                                   get_view=self.main_window.experiment_controller.get_config_view,
                                   apply_patch=self.main_window.experiment_controller.apply_ui_patch)

    def _setup_graph_perf(self) -> None:
        """
        Create graph construction performance widgets in graphPerformanceGroupBox.
        Idempotent.
        """
        gp_bx = self.ui.graphPerformanceGroupBox
        if hasattr(self.ui, 'skeletonizeNProcessesWidget'):
            return   # Idempotent

        layout = gp_bx.layout()  # graphPerformanceGroupBoxVLayout

        for attr_name, label in (('skeletonizeNProcessesWidget', 'Skeletonize n_processes'),
                                 ('buildGraphNProcessesWidget', 'Build graph n_processes'),
                                 ('cleanGraphNProcessesWidget', 'Clean graph n_processes'),
                                 ('reduceGraphNProcessesWidget', 'Reduce graph n_processes')):
            widget = NProcessesWidget(gp_bx, label=label)
            layout.addWidget(widget)
            setattr(self.ui, attr_name, widget)

    def _get_channels(self) -> list[str]:
        return self.sample_manager.get_channels_by_pipeline('TubeMap', as_list=True)

    def _bind_channel(self, page_widget: QWidget, channel: str) -> None:
        self._bind_btn('binarizePushButton',self.binarize_and_postprocess_channel,
                       channel, page_widget)

    def _setup_channel(self, page_widget: QWidget, channel: str) -> None:
        """
        Per-channel setup (called after channel page UI exists, before binding).
        We build the performance widgets for binarization steps here, so perf params can bind to them.
        """
        # Try to locate a sensible container; prefer a dedicated groupbox if the .ui has one.
        gp_bx = getattr(page_widget, 'binarizationPerformanceGroupBox', None)
        if gp_bx is None:
            # TODO print error in app
            return

        # Idempotent setup
        if hasattr(page_widget, 'binarizationBlockProcessingWidget'):
            return  # idempotent

        v_layout = gp_bx.layout()

        def register_bp_widget(title: str) -> BlockProcessingWidget:
            widget = BlockProcessingWidget(gp_bx, title=title)
            v_layout.addWidget(widget)
            return widget

        # --- binarize: full block_processing ---
        page_widget.binarizationBlockProcessingWidget = register_bp_widget('Binarize block processing')
        # --- smooth: full block_processing ---
        page_widget.smoothingBlockProcessingWidget = register_bp_widget('Smoothing block processing')

        # --- binary_fill: ONLY n_processes ---
        page_widget.binaryFillingNProcessesSpinBox = NProcessesWidget(gp_bx, label='Binary filling n_processes')
        v_layout.addWidget(page_widget.binaryFillingNProcessesSpinBox)

        # --- deep_fill: full block_processing ---
        page_widget.deepFillingBlockProcessingWidget = register_bp_widget('Deep filling block processing')

        if hasattr(page_widget, 'placeholderWidget'):
            delete_widget(page_widget.placeholderWidget)

    def _on_channel_added(self, channel: str) -> None:
        """
        Called once the channel page exists and has been setup/bound.
        Creates perf params and wires pipeline widget → config.
        """
        page_widget = self.get_channel_ui(channel)
        if page_widget is None:
            return
        if not hasattr(page_widget, 'binarizationBlockProcessingWidget'):
            self._setup_channel(page_widget, channel)
        self.params.add_perf_channel(channel)

    def add_graph_filter(self) -> None:
        filter_widget = self.filters_list_widget.add_filter_row()

        # FIXME: splash not shown
        splash, pbar = make_splash(message='Loading graph ', font_size=25)
        splash.show()
        # update_pbar(self.app, progress_bar, 20)
        QApplication.processEvents()  # Paint the splash before blocking the main thread
        worker = self.get_worker(substep='graph')
        # update_pbar(self.app, progress_bar, 100)
        splash.finish(self.main_window)
        self.params.graph_params.add_graph_filter_params(
            filter_widget, worker.graph_annotated)
        self.params.visualization_params.set_weight_choices(weight_choices(worker.graph_annotated))

    def apply_graph_filters(self) -> None:
        """
        Take the current filter values and AND/OR choices into account (they do not notify their changes):
        refreshes the density file suffix.
        """
        self.params.graph_params.notify_filters_changed()

    def update_file_suffix(self, event: UiVesselGraphFiltersChanged) -> None:
        """Update the file suffix for the filtered graph"""
        graph_params = self.params.graph_params
        suffix_line_edit = self.ui.fileSuffixLineEdit
        suffix_line_edit.clear()
        suffix_line_edit.setPlaceholderText('')
        if graph_params.n_filters == 0:
            return
        try:
            suffix_line_edit.setText(graph_params.compute_filter_suffix())
        except ValueError as err:  # e.g. a value that cannot be in a file name. The voxelization will raise
            suffix_line_edit.setPlaceholderText(str(err))

    def unload_temporary_graphs(self) -> None:
        """Unload the temporary vasculature graph objects to free up RAM"""
        self.get_worker(substep='graph').unload_temporary_graphs()

    # ####################### BINARY  #######################

    def binarize_and_postprocess_channel(self, channel: str, stop_on_error: bool = False) -> None:
        """
        Run the enabled binarization steps for `channel` in pipeline order.

        Parameters
        ----------
        channel : str
            Channel name to process.
        stop_on_error : bool
            Whether to stop the process if an error occurs.
        """
        # TODO: n_steps = self.params.binarization_params.n_steps
        worker: 'BinaryVesselProcessor' = self.get_worker(substep='binary')
        try:  # They are combined voxel for voxel
            worker.check_inputs_pixel_aligned(require_stitched=True)
        except (ChannelsNotPixelAlignedError, MissingRequirementException) as err:
            handle_exception(err, parent=self.main_window, context=f'Cannot binarize {channel}')
            return

        # Determine step order from the worker
        steps_obj = worker.steps[channel]
        asset_to_gui = {v: k for k, v in BinaryVesselProcessorSteps._GUI_STEP_TO_ASSET.items()}

        # Resolve enabled state from config (each *_channel method checks run flag)
        # and order from config step_order
        ordered_gui_steps = [asset_to_gui[stp] for stp in steps_obj.steps
                             if stp not in BinaryVesselProcessorSteps._lifecycle_steps]

        steps = []
        for step_name in ordered_gui_steps:
            # WARNING: The parallel cython loops inside fill_channel cannot run from child thread
            method_name, run_on_main_thread = BinaryVesselProcessorSteps._BINARIZE_STEP_MAP[step_name]
            steps.append((functools.partial(self._run_binarization_step, getattr(worker, method_name), channel,
                                            run_on_main_thread), worker))
        try:
            run_until_aborted(steps)
        except ClearMapVRamException:  # The user chose to abort (see _run_binarization_step)
            if stop_on_error:
                raise

    def _run_binarization_step(self, method: Callable, channel: str, run_on_main_thread: bool) -> None:
        """
        Run one binarization step of `channel`. When the graphics card does not have enough free memory
        (the worker raises ClearMapVRamException), offer to retry, e.g. once the user has freed some.

        Raises
        ------
        ClearMapVRamException
            If the VRAM is insufficient and the user aborts.
        """
        worker: 'BinaryVesselProcessor' = self.get_worker(substep='binary')
        while True:
            try:
                self.wrap_step('Vessel binarization', method, step_args=[channel], abort_func=worker.stop_process,
                               main_thread=run_on_main_thread, bypass_exceptions=(ClearMapVRamException,))
                return
            except ClearMapVRamException as err:
                self.main_window.print_warning_msg(str(err))
                if abort_retry_popup(INSUFFICIENT_V_RAM_TITLE, str(err)) != QMessageBox.Retry:
                    raise

    def combine(self) -> None:
        """Combine binarized channels into a single mask."""
        worker = self.get_worker(substep='binary')
        self.wrap_step('Combining channels', worker.combine_binary, abort_func=worker.stop_process)

    def plot_binarization_results(self, plot_side_by_side: bool = True) -> None:
        """
        Plot the thresholded images resulting from the binarization at the steps specified
        by the comboboxes in the UI.

        Parameters
        ----------
        plot_side_by_side: bool
            Whether to plot the images side by side (True) or overlay them (False).
        """
        steps, channels = self.params.get_selected_steps_and_channels()
        worker = self.get_worker(substep='binary')
        self.wrap_plot(worker.plot_results, steps, channels=channels,
                       side_by_side=plot_side_by_side, arrange=False, parent=self.main_window)

    # ###########################  GRAPH  #############################

    def __select_all_graph_steps(self, state) -> None:
        for chk_bx in (self.ui.buildGraphSkeletonizeCheckBox, self.ui.buildGraphBuildCheckBox,
                       self.ui.buildGraphCleanCheckBox, self.ui.buildGraphReduceCheckBox,
                       self.ui.buildGraphTransformCheckBox, self.ui.buildGraphRegisterCheckBox):
            chk_bx.setCheckState(state)  # TODO: check that not tristate

    def run_all(self) -> None:
        """Run the complete vasculature pipeline."""
        binary_worker = self.get_worker(substep='binary')
        graph_worker = self.get_worker(substep='graph')
        steps = [(functools.partial(self.binarize_and_postprocess_channel, channel, stop_on_error=True), binary_worker)
                 for channel in binary_worker.channels_to_binarize]
        steps += [(self.combine, binary_worker), (self.build_graph, graph_worker),
                  (self.post_process_graph, graph_worker), (self.voxelize, graph_worker)]
        try:
            run_until_aborted(steps)
        except ClearMapVRamException:  # TODO: check if we should popup
            return

    def build_graph(self) -> None:
        """Run the pipeline to build the vasculature graph"""
        # TODO: n_steps = 4

        title = 'Building vessel graph'
        worker = self.get_worker(substep='graph')
        wrap_graph_step = functools.partial(self.wrap_step, title, abort_func=worker.stop_process)
        steps = [(functools.partial(wrap_graph_step, worker.skeletonize_and_build_graph, main_thread=True,
                                    step_kw_args={'binary_processor': self.get_worker(substep='binary')}), worker),
                 (functools.partial(wrap_graph_step, worker.clean_graph), worker),
                 (functools.partial(wrap_graph_step, worker.reduce_graph), worker)]
        if not run_until_aborted(steps):
            return
        try:
            self.wrap_step(title, worker.register, abort_func=worker.stop_process)
        except MissingRequirementException:
            pass  # Already raise by wrap_step

    def plot_graph_type_processing_chunk_slicer(self) -> None:  # Refactor: rename
        """
        Plot the ortho-slicer to pick a sub part of the graph to display.

         .. warning::
            Depending on the display options, the whole graph may not fit in memory
        """
        self.plot_slicer('graphConstructionSlicer', self.ui, self.params.visualization_params,
                         channel=self.get_worker(substep='graph').compound_channel)
        # TODO: check iif best option is to
        #   average the parent channels

    def display_graph_chunk(self, graph_step: str) -> None:
        """
        Display a chunk of the graph selected with the slicer

        Parameters
        ----------
        graph_step : str
            The name of the step to display (from 'raw', 'cleaned', 'reduced', 'annotated')
        """
        self.wrap_plot(self.get_worker(substep='graph').visualize_graph_annotations,
                       self.params.visualization_params.slicing,
                       plot_type=self.params.visualization_params.plot_type,
                       graph_step=graph_step, show=False)
        self.main_window.perf_monitor.stop()

    def display_graph_chunk_from_cfg(self) -> None:  # REFACTOR: split ?
        self.display_graph_chunk(self.params.visualization_params.graph_step)

    def plot_graph_structure(self) -> None:
        """Plot a subregion of the vasculature graph corresponding to a brain structure"""
        structure_id = self.params.visualization_params.structure_id
        if structure_id is not None:
            aligner = self.exp_controller.get_worker('registration')
            annotator = aligner.source_annotator  # Orientation-independent lookup
            color = annotator.find(structure_id, key='id')['rgb']
            self._plot_graph_structure(structure_id, color)
        else:
            print('No structure ID')
        self.main_window.structure_selector.close()

    def post_process_graph(self) -> None:
        """Post process the graph by filtering, tracing and removing capillaries"""
        worker = self.get_worker(substep='graph')
        self.wrap_step('Post processing vasculature graph', worker.post_process,
                       abort_func=worker.stop_process)  # TODO: n_steps = 8

    def pick_region(self) -> None:
        """Open a dialog to select a brain region and plot it"""
        picker = self.main_window.structure_selector
        picker.structure_selected.connect(self.params.visualization_params.set_structure_id)
        picker.onAccepted(self.plot_graph_structure)
        picker.onRejected(picker.close)
        picker.show()

    def _plot_graph_structure(self, structure_id, structure_color) -> None:
        dvs = self.wrap_plot(self.get_worker(substep='graph').plot_graph_structure,
                             structure_id, self.params.visualization_params.plot_type)
        if dvs:
            self.main_window.perf_monitor.stop()

    def voxelize(self) -> None:
        """Run the voxelization (density map) on the vasculature graph, weighted and filtered as set in the UI"""
        worker = self.get_worker(substep='graph')
        graph_params = self.params.graph_params
        visualization_params = self.params.visualization_params
        voxelization_params = {}
        if visualization_params.weight is not None:
            voxelization_params['weight'] = visualization_params.graph_weight(worker.graph_annotated)
        if graph_params.n_filters:
            voxelization_params['filters'] = graph_params.graph_filters(worker.graph_annotated)
            voxelization_params['operators'] = graph_params.combine_operators
        self.wrap_step('Running voxelization', worker.voxelize, step_kw_args=voxelization_params)#, main_thread=True)

    @GenericTab.ui_plot('Plotting vasculature graph voxelization')
    def plot_voxelization(self, _=None):
        """
        Plot the density map of the current graph filters

        Parameters
        ----------
        _ : bool, optional
            The ``checked`` state sent by the ``clicked`` signal (and forwarded by ``ui_plot``).
            Unused, accepted so that the button can be connected directly.
        """
        graph_params = self.params.graph_params
        return self.get_worker(substep='graph').plot_voxelization(
            self.main_window.centralWidget(), weight=self.params.visualization_params.graph_weight(graph=None),
            filters=graph_params.graph_filters(graph=None), operators=graph_params.combine_operators)

    def save_stats(self) -> None:
        """Save the stats of the graph to a feather file"""
        self.wrap_step('Saving stats', self.get_worker(substep='graph').write_vertex_table)


class ColocalizationTab(PostProcessingTab['ColocalizationProcessor']):
    pipeline_name = 'colocalization'
    channels_ui_name = 'colocalization_params'
    workers_are_global = False
    # The channel tabs are named after the config entries: str(PairKey(a, b, oriented=pairs_oriented))
    pairs_oriented = compound_is_oriented('Colocalization')

    def __init__(self, main_window, tab_idx: int, sample_manager):
        super().__init__(main_window, 'colocalization_tab', tab_idx)
        self.sample_manager = sample_manager
        # FIXME: on tab click, assert that all channels detected

    def _set_params(self) -> None:
        self.params = ColocalizationParams(self.ui, self.sample_params, event_bus=self._bus,
                                           get_view=self.main_window.experiment_controller.get_config_view,
                                           apply_patch=self.main_window.experiment_controller.apply_ui_patch)

    def _get_channels(self):  # intentional override: returns pairs, not list[str]
        """
        The pairs of complete channels to detect (e.g. [('Ch0','Ch1'), ('Ch0','Ch2'), ...]). Permutations
        are excluded. A channel which is not complete yet (path, data type) cannot be colocalized.

        Note: return type is intentionally ``list[tuple[str, str]]`` rather than
        ``list[str]`` — _desired_channel_pages is overridden to handle this.
        """
        return self.sample_manager.complete_colocalization_pairs()

    def _bind(self) -> None:
        pass

    def _bind_params_signals(self) -> None:
        pass

    def _desired_channel_pages(self) -> list[tuple[PageKey, str]]:  # override: a page is a page of a pair
        registry = self.sample_manager.channel_registry
        pages = []
        for channel_a, channel_b in self.sample_manager.complete_colocalization_pairs():
            pair_key = PairKey(channel_a, channel_b, oriented=self.pairs_oriented)
            pages.append((tuple(registry.resolve(channel) for channel in pair_key.as_tuple()), str(pair_key)))
        return pages

    def _bind_channel(self, page_widget: QWidget, channel: str) -> None:
        channel_a, channel_b = PairKey.from_string(channel, oriented=self.pairs_oriented).as_tuple()
        chan_args = {'channel_a': channel_a, 'channel_b': channel_b}
        buttons_functions = [
            ('colocalizationRunPushButton', functools.partial(self.run_colocalization_for_pair, **chan_args)),  # TODO: add load icon
            ('colocalizationPlotPushButton', functools.partial(self.plot, **chan_args)),
            ('colocalizationPlotSaveFilteredTablePushButton', functools.partial(self.save_filtered_table, **chan_args)),
            ('colocalizationVoxelizeFilteredTablePushButton', functools.partial(self.voxelize_filtered_table, **chan_args)),
        ]
        for btn_name, func in buttons_functions:
            getattr(page_widget, btn_name).clicked.connect(func)

        group = QButtonGroup(page_widget)
        group.addButton(page_widget.colocalizationChannelAFirstRadioButton)
        group.addButton(page_widget.colocalizationChannelBFirstRadioButton)
        group.setExclusive(True)
        self._name_direction_radio_buttons(page_widget, channel_a, channel_b)

    @staticmethod
    def _name_direction_radio_buttons(page_widget: QWidget, channel_a: str, channel_b: str) -> None:
        """Label the direction radio buttons with the comparison they stand for (first → second)"""
        page_widget.colocalizationChannelAFirstRadioButton.setText(f'{channel_a} → {channel_b}')
        page_widget.colocalizationChannelBFirstRadioButton.setText(f'{channel_b} → {channel_a}')

    def sort_channels(self, channel_a: str, channel_b: str) -> tuple[str, str]:
        """
        Return the channels ordered based on the state of the direction radio buttons

        Parameters
        ----------
        channel_a: str
            The name of the first channel
        channel_b: str
            The name of the second channel

        Returns
        -------
        tuple[str, str]
            (first_channel, second_channel) as chosen by the user
        """
        pair_key = str(PairKey(channel_a, channel_b, oriented=self.pairs_oriented))
        page_widget = self.ui.channelsParamsTabWidget.get_channel_widget(pair_key)
        if page_widget.colocalizationChannelAFirstRadioButton.isChecked():
            return channel_a, channel_b
        else:
            return channel_b, channel_a

    def run_colocalization_for_pair(self, channel_a: str, channel_b: str) -> None:
        processor = self.get_worker((channel_a, channel_b))
        if processor:
            processor.compute_colocalization(*self.sort_channels(channel_a, channel_b))

    def plot(self, channel_a: str, channel_b: str) -> None:
        processor = self.get_worker((channel_a, channel_b))
        if processor:
            sorted_chan_a, sorted_chan_b = self.sort_channels(channel_a, channel_b)
            self.wrap_plot(processor.plot_nearest_neighbors, channel_a=sorted_chan_a, channel_b=sorted_chan_b)

    def save_filtered_table(self, channel_a: str, channel_b: str) -> None:
        processor = self.get_worker((channel_a, channel_b))
        if processor:
            processor.save_filtered_table(*self.sort_channels(channel_a, channel_b))

    def voxelize_filtered_table(self, channel_a: str, channel_b: str) -> None:
        processor = self.get_worker((channel_a, channel_b))
        if processor:
            processor.voxelize_filtered_table(*self.sort_channels(channel_a, channel_b))


###################################### GROUPS  #################################

class GroupAnalysisTab(BatchTab):
    def __init__(self, main_window, tab_idx: int, *, group_controller: 'AnalysisGroupController'):
        super().__init__(main_window, tab_idx)
        self.group_controller = group_controller

        self.advanced_controls_names: list[str] = [
            'computeSdAndEffectSizeCheckBox',
            #'densitySuffixTextFilterLabel',
            #'densitySuffixTextFilterLineEdit'
        ]

    def _set_params(self) -> None:
        self.params = GroupAnalysisParams(self.ui,
                                          preferences=self.main_window.preference_editor.params,
                                          event_bus=self._bus,
                                          get_view=self.group_controller.get_config_view,
                                          apply_patch=self.group_controller.apply_patch)
        self.params.set_pipelines(['CellMap', 'TractMap', 'TubeMap', 'Colocalization'])
        self.params.params_dict['pipeline'].notify_apply = (
            lambda: self.group_controller.set_pipeline(self.params.pipeline))

        # The groups of the widget, not of the config: they are only there once applied
        def _channels_provider(density_suffix: str | None) -> list[str | tuple[str, ...]]:
            return self.processor.find_analysable_channels(density_suffix=density_suffix, groups=self.params.groups)

        def _suffixes_provider() -> list[str]:
            return self.processor.find_available_density_suffixes(groups=self.params.groups)

        self.params.set_channels_provider(_channels_provider)
        self.params.set_suffixes_provider(_suffixes_provider)
        self.params.set_on_plot_group(self.plot_density_maps)

        # self.subscribe(UiBatchResultsFolderChanged, self.group_controller.set_group_base_dir)
        # FIXME: UiBatchResultsFolderChanged should completely restart group mode
        self.subscribe(UiBatchGroupsChanged, self.handle_groups_changed)

    def handle_groups_changed(self, event: UiBatchGroupsChanged) -> None:
        pass # in theory cfg already commited with REPLACE
        # self.group_controller.set_groups(self.params.groups)  # REFACTOR: use events data

    @property
    def processor(self):
        return self.group_controller.density_orchestrator

    def _setup_workers(self) -> None:
        results_folder = self.params.get('results_folder')

        # ---- auto-default from experiment src_folder / preferences ----
        if not results_folder:
            results_folder = self._infer_default_results_folder()
            if results_folder:
                self.params.results_folder = str(results_folder)

        if self.params.results_folder is not None:
            # self.group_controller.set_group_base_dir(self.params.results_folder)
            self.group_controller.set_groups(self.params.groups)

        self.group_controller.set_progress_watcher(self.main_window.progress_watcher)
        self.group_controller.set_thread_wrapper(self.main_window.wrap_in_thread)

    def _bind(self) -> None:
        """
        Bind the signal/slots of the UI elements which are not
        automatically set through the params object attribute
        """
        super()._bind()
        self.ui.runPValsPushButton.clicked.connect(self.run_p_vals)
        self.ui.plotPValsPushButton.clicked.connect(self.plot_p_vals)
        self.ui.batchStatsPushButton.clicked.connect(self.make_group_stats_tables)

        self.subscribe(UiBatchResultsFolderChanged, self._on_results_folder_changed)
        self.subscribe(UiBatchGroupsChanged, self.handle_groups_changed)

    def _on_results_folder_changed(self, event: UiBatchResultsFolderChanged) -> None:
        """Keep coordinator base_dir in sync when user changes results folder."""
        folder = event.results_folder
        if folder:
            self.group_controller.set_group_base_dir(folder)

    @property
    def channel(self) -> str | tuple[str, ...]:
        """The channel picked in the tab (see GroupAnalysisParams.channel)"""
        channel = self.params.channel
        if channel is None:
            raise MissingRequirementException(f'No channel has a density map for the suffix '
                                              f'"{self.params.density_suffix}" in the first sample of the groups.')
        return channel

    @GenericTab.ui_plot('Plotting density maps')
    def plot_density_maps(self, group_name: str):
        return self.processor.plot_density_maps(
            self.params.groups[group_name],
            channel=self.channel,
            density_suffix=self.params.density_suffix,
            parent=self.main_window.centralWidget())

    def run_p_vals(self) -> None:
        self.main_window.print_status_msg('Computing p_val maps')

        comparisons = self.params.selected_comparisons

        if not comparisons:
            self.main_window.popup('No comparisons selected')
            return
        channel = self.channel

        # TODO: set abort callback
        # Busy rather than progress dialog: the progress is that of each comparison, which reports none
        try:
            with self.busy_dialog('Computing the p value maps', f'{len(comparisons)} comparison(s)'):
                self.processor.compute_p_values(comparisons,
                                                channels=[channel],
                                                advanced=self.params.compute_sd_and_effect_size,
                                                density_files_suffix=self.params.density_suffix)
        except GroupStatsError as err:
            self.main_window.popup(str(err), base_msg='Cannot proceed with analysis')
        self.main_window.signal_process_finished()

    @ui_task_progress(lambda s: 'Group stats', lambda s: len(s.params.selected_comparisons))
    def make_group_stats_tables(self) -> None:
        self.main_window.clear_plots()
        tables_by_pair = self.processor.compute_stats_tables(self.params.selected_comparisons, channel=self.channel,
                                                             density_suffix=self.params.density_suffix, save=True)
        dvs = [DataFrameWidget(tables[self.channel]).table for tables in tables_by_pair.values()]
        self.main_window.setup_plots(dvs)  # TODO: use wrap_plot

    @GenericTab.ui_plot('Plotting p_val maps', busy_title='Loading the p value maps')
    def plot_p_vals(self, *_, **__):
        selected_comparisons = self.params.selected_comparisons
        if not selected_comparisons:
            self.main_window.popup('No comparisons selected')
            return []
        return self.processor.plot_p_value_maps(
            comparisons=selected_comparisons,
            channel=self.channel,
            suffix=self.params.density_suffix,
            advanced=self.params.compute_sd_and_effect_size,
            parent=self.main_window.centralWidget())

    def run_df_plots(self, plot_function: Callable, plot_kw_args: dict) -> list:
        self.main_window.clear_plots()
        dvs = self.processor.run_plots(plot_function, self.params.selected_comparisons,
                                       channel=self.channel, plot_kw_args=plot_kw_args)
        self.main_window.setup_plots(dvs)
        return dvs

    def plot_volcanoes(self) -> None:  # TODO: check plot wraps
        self.run_df_plots(plot_volcano, {'group_names': None, 'p_cutoff': 0.05, 'show': False, 'save_path': ''})

    def plot_histograms(self, fold_threshold: int = 2) -> None:  # TODO: check plot wraps
        sample_dir = self.processor._any_sample_in(self.params.group_names[0])
        annotator = self.processor._get_annotator(sample_dir, self.channel)
        aba_df = annotator.df
        # aba_json_df_path = annotation.default_label_file  # FIXME: aba_json needs fold levels
        self.run_df_plots(plot_sample_stats_histogram,
                          {'aba_df': aba_df, 'sort_by_order': True, 'value_cutoff': 0,
                           'fold_threshold': fold_threshold, 'fold_regions': True, 'show': False})


class BatchProcessingTab(BatchTab):
    def __init__(self, main_window, tab_idx: int, *, group_controller: 'AnalysisGroupController | None' = None):
        super().__init__(main_window, tab_idx)
        # FIXME: use GroupOrchestratorBase derived class
        self.group_controller = group_controller
        self.processor: BatchProcessor = BatchProcessor(self.main_window.progress_watcher)

    def _set_params(self) -> None:
        self.params = BatchProcessingParams(self.ui,
                                            preferences=self.main_window.preference_editor.params,
                                            event_bus=self._bus,
                                            get_view=self.group_controller.get_config_view,
                                            apply_patch=self.group_controller.apply_patch)

    def _setup_workers(self) -> None:
        results_folder = self.params.get('results_folder')

        if not results_folder:
            results_folder = self._infer_default_results_folder()
            if results_folder:
                self.params.results_folder = str(results_folder)

        if results_folder and self.group_controller:
            self.group_controller.set_group_base_dir(results_folder)

        self.processor.params = self.params

    def _bind(self) -> None:
        """
        Bind the signal/slots of the UI elements which are not
        automatically set through the params object attribute
        """
        super()._bind()
        self.ui.batchRunPushButton.clicked.connect(self.run_batch_process)
        self.subscribe(UiBatchResultsFolderChanged, self._on_results_folder_changed)

    def run_batch_process(self) -> None:
        self.main_window.make_progress_dialog('Analysing samples', n_steps=0, maximum=0)  # TODO: see abort callback
        self.main_window.wrap_in_thread(self.processor.process_folders)
        self.main_window.progress_watcher.finish()

    def _on_results_folder_changed(self, event: UiBatchResultsFolderChanged) -> None:
        folder = event.results_folder
        if folder and self.group_controller:
            self.group_controller.set_group_base_dir(folder)


DATA_TYPE_TO_TAB_CLASS: dict[str | None, type | None] = {  # WARNING: not all data types are covered
    'nuclei': CellCounterTab,
    'cells': CellCounterTab,
    'vessels': VasculatureTab,
    'veins': VasculatureTab,
    'arteries': VasculatureTab,
    'myelin': TractMapTab,
    'autofluorescence': RegistrationTab,
    'no-pipeline': None,
    'undefined': None,
    None: None,
}
