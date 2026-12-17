=========
Changelog
=========

3.1.6
-----

Bug fixes, and less memory for the cell detection. The configuration files of 3.1.5 stay valid: ``sample.yml`` gains
an optional ``raw_data_folder`` (sample tab, below). Stitch again the channels stitched with 3.1.0 to 3.1.5 (first item
below).

- Stitching: the wobbly placement applies the offsets the wobbly alignment measured. Since 3.1.0 every slice of
  every tile kept its rigid position: the offsets along the tiling axis, which the rigid alignment cannot measure,
  and the drift of the tiles from slice to slice were lost, so the tiles of a channel stitched with the wobbly steps
  (the default) could be misplaced by several pixels at their seams. Stitch these channels again, and the channels
  which use their layout (the rigid alignment can be skipped: its result is reused), then compute again what was
  computed from them.
- Stitching: with the overlaps of the tiles on ``auto`` (read from the OME metadata) and the projection thickness on
  ``auto``, the defaults, the rigid alignment failed since 3.1.0 ("slice indices must be integers or None"): the
  metadata give the overlap in fractions of a pixel. The overlap is rounded to whole pixels again, as in 2.1 and 3.0;
  3.1.0 to 3.1.5 truncated it for the layout, so it may be one pixel larger than with these versions.
- Stitching: a pre-stitched image in another format than the stitched image of its channel (a ``.tif`` kept as
  ``.npy``) is converted. It was linked under the name of the ``.npy`` file, which could then not be read.
- Registration: channels created together with their data types (``Auto detect raw file patterns`` in the sample tab)
  follow the reference channel. They kept an undecided partner and the parameter files of a channel aligned with
  another one, so the reference channel, once aligned with the atlas by hand, was aligned by an affine transform only,
  too coarse to annotate the brain regions. A partner set to or from the atlas by hand brings the default parameter
  files of the new partner, unless the files were set by hand.
- Registration: before aligning a channel with the atlas without a B-spline step, ``Run registration`` asks: add the
  B-spline step to its parameter files, proceed anyway, or cancel. This also repairs the experiments set up before.
- Sample tab: ``Auto detect raw file patterns`` finds the tiles in the folders below the sample folder, down to 3
  levels (e.g. ``raw/<channel>/``): it looked in the direct sub-folders only, and found nothing there. It skips the
  folders ClearMap writes and the hidden ones, and finds a folder with exactly the minimum number of tiles set in the
  preferences (it needed more). The wizard shows the folder it scans and can scan another one, e.g. on another disk:
  it is saved as ``raw_data_folder`` in ``sample.yml``, relative to the sample folder or absolute, and the paths of the
  channels outside the sample folder are written absolute.
- Cell detection: a worker needs about 40 % less memory (measured on a block of a synthetic sample), so larger blocks
  or more processes fit in the same memory, and the detection runs about 3 times faster on that sample. With
  scikit-image 0.21 or later, the seeds of the watershed of the shape detection were 64-bit integers, which doubled the
  memory of that step: they are 32-bit again, as scikit-image made them before 0.21. The colocalization counts the
  voxels of its labels the same way. The size of a cell is an integer number of voxels in the tables (the same number,
  it was stored as a decimal).
- Cell detection without the shape detection: the intensities are measured around the centers of the cells. The
  detection stopped with an error.
- Cell map and tract map: the debug subset selected in the viewer is saved in the config (``test_set_slicing``), and so
  is the slicing of the graph selected in the vasculature tab. Only the values typed in their boxes were saved.
- Group analysis: the comparisons checked are saved in ``group_analysis.yml`` (none was), and a change of the groups
  keeps them checked (they were unchecked).
- Group analysis: ``Run`` computes the p values of the channel picked in the tab only. It computed every channel with a
  density map, and failed on a sample without the map of one of them. A sample without the density map of a
  comparison, or whose map has another size, is named in the error with its own map (the map of the last sample was
  named for every sample).
- Upgrade of an experiment from 3.0:

  - a channel acquired with its partner (``intrinsically aligned`` in 3.0) no longer stops the experiment from
    opening ("is not valid under any of the given schemas");
  - the binarization settings of the vasculature channels (clip range, threshold, steps) are kept: they were
    replaced by the defaults, without a warning;
  - the vein radii of the vessel type postprocessing are converted to µm with the resolution of the vessels channel
    (a fixed 1.9 µm per voxel was used);
  - the performance settings of 3.0 (processes and block sizes, in the machine config, the tract map and the
    colocalization) are kept: 3.1 used its defaults.

  An experiment upgraded with 3.1.0 to 3.1.5 can be upgraded again from its ``.cfg`` files, which the upgrade keeps:
  move its ``.yml`` config files out of its folder and open it (the changes made in 3.1 since are lost).
- First launch: the machine config of 3.0 (verbosity, start folder, temporary folder, elastix path, ...) is carried
  over to 3.1, instead of the defaults. A user who already launched 3.1 keeps the machine config 3.1 wrote: set it
  again in the preferences.
- Preferences: the verbosity Warning and Fatal are accepted: a machine config with either could not be loaded.
- macOS: a value typed in a box, not confirmed with Return or Tab, is used by the button clicked next, e.g. a run.
  Buttons do not take the focus on macOS, so the box kept it and its value was ignored.
- Start-up: the GUI starts from a clone whose compiled extensions were not built (``python setup.py build_ext
  --inplace``): they are compiled at first use, which makes that start slower. It stopped on "No module named
  ...ArrayProcessingCode".
- Which ClearMap runs: Help > About, the console at start-up, the top of the logs of each experiment and the technical
  details of the error dialog give the version, commit and folder of the ClearMap which runs, and its Python; the error
  dialog asks before including them. The technical details write the home folder ``~``, in the error and its
  traceback too. The commit is read from git in a clone, and an installed copy knows the commit it was built from
  (``setup.py`` records it, also from the zip of a commit). ``install_gui.sh`` no longer writes
  ``ClearMap/config/commit_info.py``.
- Launcher: the menu entry starts ``clearmap-ui`` in the conda environment the installer created (it activated an
  environment named ``ClearMapUi`` and ran ``clear_map_ui``, so it could start another install of ClearMap, or
  nothing). Run ``install_gui.sh`` again to update the menu entry.
- Scripts: ``detect_shape`` with ``seeds_as_labels=True`` gives the watershed its seeds as a NumPy array: seeds of
  another type were taken for a number of seeds.

3.1.5
-----

Bug fixes; the configuration files of 3.1.4 are unchanged. One deprecation: ``Asset.exists`` is a method (below).

- Abort: the Abort button stops the running tasks of a step at once (the pools of processes and the external
  programs), and a step stopped this way shows no error dialog.
- Failures in parallel steps: a failed block, file, tile pair or slice stops the step at once with its own error
  (stitching, block processing, conversion of the tiles), and a worker which died is reported as an error, not as a
  cancel (stitching, cell detection).
- Opening an experiment converts no tiles and imports no channel: the GUI asks first. A channel which is stitched is
  not offered for the conversion of its tiles, ``Run stitching`` converts only the tiles its run needs, and the
  conversion shows its progress tile by tile. Editing the path of a channel no longer opens the data import dialog
  each time the field loses focus.
- Stitching: placing a layout whose wobbly alignment did not run says so and names the tiles; the overlay preview of
  tif tiles shows the tiles, not a black image; checking or unchecking a channel to stitch saves its run in the config.
- Registration: a failed elastix registration raises an error which names its log. A reference channel which is not
  aligned with the atlas is refused before the alignment, and the alignment warns when the reference channel is not
  the autofluorescence channel. When the partner of a channel changes to or from the atlas, its parameter files follow
  the defaults of the new partner (the atlas needs the B-spline step), unless they were set by hand; aligning with the
  atlas without a B-spline step warns. The progress of an alignment counts the B-spline iterations. ``View atlas`` and
  the mini brain no longer need the registration to be set up.
- Post-processing (cell map, tract map, tube map, colocalization): a step which reads the stitched image or another
  result checks that it exists before it starts, and names the step which makes it. Smoothing and filling a vessel
  channel no longer need its stitched image. A tuning cell detection which fails before detecting no longer leaves the
  experiment in debug mode.
- Tube map: a binarization asked for its ``binary_status`` writes it; building the graph of channels which were never
  combined, or plotting a binarization result which is missing, names the missing files; reducing a graph with more
  vertices than edges no longer indexes its edges with vertex ids.
- Files: a tiled or stacked file pattern lists the files on disk each time it is asked (the files written after its
  first listing were missed).
- Log files: ``info.log``, ``errors.html`` and ``progress.log`` are files of the workspace; the progress log of a group
  analysis is written in its results folder.
- GUI: the performance monitor reads the GPU in a thread (no file left in ``/tmp``, no pool broken by a Ctrl+C).
- Scripts and visualization: the colocalization check reports a channel whose cells table is missing;
  ``plot_regular_polygon`` centres the view only when ``center_view`` is true.

Deprecation: ``Asset.exists`` is a method, as ``Path.exists`` and ``Source.exists``: call it, ``asset.exists()``.
Reading it as before (``if asset.exists:``) still works and gives the same answer, with a ``DeprecationWarning``; a
later release will refuse it.

3.1.4
-----

Bug fixes only; the configuration files and the results of 3.1.3 are unchanged.

- Registration: two channels which are both acquired with a third channel are pixel aligned.
- Upgrade of a 2.1 experiment: the files of a sample which was not aligned are renamed (the missing elastix folders
  made the renaming fail); with ``use_id_as_prefix``, the elastix folders are renamed and the sample id is not
  repeated in the names of the ``arteries`` and ``autofluorescence`` files; no doubled underscore is left where the
  channel word was removed from a file name.
- Installer and settings: the paths to the external programs (elastix) are read from, and written to, the machine
  configuration of this version (``machine.yml``), not ``machine_params_v3_0.cfg``.
- GUI: a text field is read as its text (the tile extensions are parsed explicitly, not evaluated), and an empty field
  is the empty string.
- GUI: a results folder which is not set is ``null`` in the config (an empty string is still read as not set), and the
  folder dialogs open in the home folder when no start folder is set, not in a folder named ``None``.

3.1.3
-----

Bug fixes and updates for newer libraries; the configuration files and the results of 3.1.2 are unchanged.

- GUI: a warning at start when the NVIDIA driver does not answer, with a diagnosis of a driver and kernel module out of
  sync (#191).
- Setup: the extensions are rebuilt when Python, NumPy or Cython changed since their last build.
- GUI: the staged imports resolve a relative import of a package to the package itself.
- Group analysis: the volcano and histogram plots are made in any Qt application, not only one named ``ClearMap``.
- Visualization: the random label colormaps read their colours with ``pyplot.get_cmap`` (``cm.get_cmap`` is gone).
- Colocalization: ``footprint_rectangle`` replaces ``cube``, removed in scikit-image 0.27.
- Scripts: ``bin_props`` histograms each region with the bins of all the regions; a line of ``TubeMap.py`` and an
  import of ``StatisticsPointList.py`` are fixed.

3.1.2
-----

Bug fixes only; the configuration files and the results of 3.1.1 are unchanged.

- GUI: opening an experiment (or a group of experiments) written by ClearMap 3.1.x no longer reports "Old version
  detected" and offers to upgrade it. The check compared the ``clearmap_version`` of the configs with the version of the
  package, but the configs only change with the major.minor of ClearMap, so 3.1.1 flagged its own configs. A config
  written by a newer ClearMap than the one which reads it is refused with an error which names both versions.

3.1.1
-----

Bug fixes only; the configuration files and the results of 3.1.0 are unchanged.

- Stitching: a tile pattern which matches no file stops with an error which names the pattern (#193).
- Reading planes from a list of files: the planes of a list land at positions 0..n-1 of the result, and a numbering
  with gaps (planes 0, 20, 40, ...) is read by position (#73).
- ``Workspace.info()`` no longer fails on tile patterns with string tags and prints plain integers for the tile range
  (#58).
- CellMap: measuring the intensity after a disabled step is refused. It used to give the intensity of the source (#60).
- Vasculature: ``skeletonize(..., radii=True)`` no longer fails on an unexpected ``out_dtype`` argument, and
  ``graph_from_skeleton`` refuses an array which is not 3D and says what it received (#75, #76).

3.1.0
-----

New features
~~~~~~~~~~~~

**New pipelines and analyses**

- **TractMap**: analyse myelinated tracts. Binarization with percentile clipping, coordinate extraction, transformation to
  the atlas (in parallel), labeling, voxelization and export, with a tab and plots of the binary file.
- **Colocalization**: compare two channels, from a tab or with the example script. Large samples are processed
  through memory maps.
- **Group analysis**: choose the density maps by pipeline, channel and density suffix, split densities by filtering
  criteria, and get p-value maps.

**Vasculature (TubeMap)**

- **Reorder the binarization steps** in the GUI.
- Faster graph extraction (parallel) and graph cleaning, with lengths kept and consistent units for the radii.
- Chain several graph filters, including for voxelization.
- A dedicated **veins channel**.

**CellMap**

- The advanced ``h_max`` parameter and the option to remove the crust are available.
- Weight the voxelization with a column of the cell table.
- Preview the cell detection on a subset, and stop it.

**Stitching and registration**

- Stock elastix 5.3 and later works (binary point files on every platform).
- Registration with landmarks. Choose which channel moves, relative to the channel (radio buttons).
- Stitching: ``auto`` overlaps are read from the OME metadata of the tiles, a single row or column of tiles can be
  previewed, tiles stored as one file per Z plane are stacked, and a "Convert to ClearMap" button prepares a raw source.

**Samples and channels**

- Any number of channels, with data types. Add, remove and rename them at will.
- Settings for the performance (processes, block sizes) are set per sample and per pipeline.

**Clusters and scripts**

- ``python -m ClearMap.run`` runs a pipeline without the GUI, with a Slurm job script, and ClearMap runs over SSH.
- The number of processes follows the CPUs of the job, never more: the defaults written for a workstation run
  unedited in a job. Progress is logged when there is no GUI.
- ``register()`` and ``stitch()`` run the whole registration and the whole stitching from a script.

Problems that are gone
~~~~~~~~~~~~~~~~~~~~~~

- Several experiment load crashes.
- Progress bar overshoot ("step 5/4").
- Stitching: the layout was not saved when the wobbly stitching was skipped,
  and tiles that are not OME failed the ``auto`` overlap.
- Renaming or removing a channel left stale pages in the tabs, and a rename could overwrite a file silently.
- After an Abort, the next runs stopped after their first step (CellMap, TractMap, stitching and the registration button).
- Adding a vasculature graph filter, or voxelizing with several graph filters, crashed. So did editing a group name.
- Registration: the landmark weights were not converted for elastix, and channels aligned in a loop ran forever.
- About 340 bug fixes in all.

What makes your life easier
~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Drop an experiment or group folder on the window** to open it: experiment or cohort mode is detected for you.
- **Errors explain themselves**: errors are now displayed as dialogs with a title, a hint and
buttons that make sense (retry, skip, abort, reset the workspace), with the technical details one click away.
- **Renaming a channel renames its files**, after you have checked the list (untick or edit each rename; Cancel is
  the default). The renames are all done or all undone.
- Channels processed together (TubeMap, colocalization) are checked to match pixel for pixel before they are combined.
- Using a registration computed the other way warns you.
- The configuration is validated and errors are caught early. Older configuration files are converted to the
  3.1 format.
- Faster start. Reoriented atlases are shared between experiments.
- A screenshot tool in the viewer, busy dialogs while heavy plots are prepared, warnings in yellow and errors in red.
- For clusters: ``CLEARMAP_TMP`` or ``TMPDIR`` sets the temporary folder, ``CLEARMAP_TARGET_ARCHITECTURE`` the CPU the
  compiled code is built for, ``CLEARMAP_CFG_DIR`` the folder of your configuration.

Known limits
~~~~~~~~~~~~

- Windows: elastix works with the stock releases; the graph library (``graph_tool``) and the installer are not ported yet.
  Planned for v3.4.
- NumPy 2 is not supported yet; use NumPy 1.x. Planned for v3.2.
