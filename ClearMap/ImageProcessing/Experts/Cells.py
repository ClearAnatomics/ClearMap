# -*- coding: utf-8 -*-
"""
Cells
=====

Expert cell image processing pipeline.

This module provides the basic routines for processing immediate early
gene data. 

The routines are used in the :mod:`ClearMap.Scripts.CellMap` pipeline.
"""
__author__ = 'Christoph Kirst <christoph.kirst.ck@gmail.com>'
__license__ = 'GPLv3 - GNU General Public License v3 (see LICENSE.txt)'
__copyright__ = 'Copyright © 2020 by Christoph Kirst'
__webpage__ = 'https://idisco.info'
__download__ = 'https://github.com/ClearAnatomics/ClearMap'

import gc
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np

import cv2
import pandas as pd
import scipy.ndimage.filters as ndf
import scipy.ndimage as ndi

import ClearMap.IO.IO as clearmap_io

from ClearMap.ParallelProcessing.Block import Block
import ClearMap.ParallelProcessing.BlockProcessing as bp
import ClearMap.ParallelProcessing.DataProcessing.ArrayProcessing as ap

import ClearMap.ImageProcessing.IlluminationCorrection as ic
import ClearMap.ImageProcessing.Filter.StructureElement as se
import ClearMap.ImageProcessing.Filter.FilterKernel as fk

import ClearMap.Analysis.Measurements.maxima_detection as md
import ClearMap.Analysis.Measurements.shape_detection as sd
import ClearMap.Analysis.Measurements.MeasureExpression as me

import ClearMap.Utils.Timer as tmr
from ClearMap.IO import io_ops, source_geometry
from ClearMap.ImageProcessing.Experts.utils import initialize_sinks, run_step, print_params
from ClearMap.ImageProcessing.LocalStatistics import local_percentile

from ClearMap.Utils.exceptions import ClearMapValueError
from ClearMap.Utils.utilities import sanitize_n_processes, available_cpu_count, handle_deprecated_args

###############################################################################
# ## Default parameter
###############################################################################

default_cell_detection_parameter = dict(
    # flatfield
    illumination_correction=dict(flatfield=None,
                                 scaling='mean'),

    # background removal
    background_correction=dict(shape=(10, 10),
                               form='Disk',
                               save=False),

    # equalization
    equalization=None,

    # difference of gaussians filter
    dog_filter=dict(shape=None,
                    sigma=None,
                    sigma2=None),

    # extended maxima detection
    maxima_detection=dict(h_max=None,
                          shape=5,
                          threshold=0,
                          saturation=None,
                          saturated_size_max=30,
                          valid=True,
                          save=False),

    # cell shape detection
    shape_detection=dict(threshold=700,
                         relative_cut=None,
                         relative_cut_sigma=None,
                         save=False),

    # cell intensity detection
    intensity_detection=dict(method='max',
                             shape=3,
                             measure=['source', 'background_correction']),
)
"""Parameter for the cell detection pipeline. 
See :func:`detect_cells` for details."""


default_cell_detection_processing_parameter = dict(
    size_max=100,
    size_min=50,
    overlap=32,
    axes=[2],
    optimization=True,
    optimization_fix='all',
    verbose=None,
    processes=None
)
"""Parallel processing parameter for the cell detection pipeline. 
See :func:`ClearMap.ParallelProcessing.BlockProcessing.process` for details."""       


###############################################################################
# ## Cell detection
###############################################################################

@handle_deprecated_args({'workspace': 'cancel_token'}, since='3.1.5', hard=True)
def detect_cells(source, sink=None, cell_detection_parameter=default_cell_detection_parameter,
                 processing_parameter=default_cell_detection_processing_parameter, cancel_token=None):
    """Cell detection pipeline.

    Arguments
    ---------
    source : source specification
        The source of the stitched raw data.
    sink : sink specification or None
        The sink to write the result to. If None, an array is returned.
    cell_detection_parameter : dict
        Parameter for the binarization. See below for details.
    processing_parameter : dict
        Parameter for the parallel processing.
        See :func:`ClearMap.ParallelProcessing.BlockProcessing.process` for
        description of all the parameter.
    cancel_token : CancelToken or None
        The cancel token of the processor: a cancel (the Abort button) stops the detection.

    Returns
    -------
    sink : Source
        The result of the cell detection.

    Notes
    -----
    Effectively this function performs the following steps:
        * illumination correction via :func:`~ClearMap.ImageProcessing.IlluminationCorrection.correct_illumination`
        * background removal
        * difference of Gaussians (DoG) filter
        * maxima detection via :func:`~ClearMap.Analysis.Measurements.MaximaDetection.find_extended_maxima`
        * cell shape detection via :func:`~ClearMap.Analysis.Measurements.ShapeDetection.detect_shape`
        * cell intensity and size measurements via:
            :func:`~ClearMap.ImageProcessing.Measurements.ShapeDetection.find_intensity`,
            :func:`~ClearMap.ImageProcessing.Measurements.ShapeDetection.find_size`.


    The parameters for each step are passed as sub-dictionaries to the
    cell_detection_parameter dictionary.

    * If None is passed for one of the steps this step is skipped.
    * Each step also has an additional parameter 'save' that enables saving
        of the result of that step to a file to inspect the pipeline.


    Illumination correction
    -----------------------
    illumination_correction : dict or None
        Illumination correction step parameter.

        flatfield : array or str
            The flat field estimate for the image planes.

        background : array or None
            A background level to assume for the flatfield correction.

        scaling : float, 'max', 'mean' or None
            Optional scaling after the flat field correction.

        save : str or None
            Save the result of this step to the specified file if not None.

    See also :func:`ClearMap.ImageProcessing.IlluminationCorrection.correct_illumination`


    Background removal
    ------------------
    background_correction : dict or None
        Background removal step parameter.

        shape : tuple
            The shape of the structure element to estimate the background.
            This should be larger than the typical cell size.

        form : str
            The form of the structure element (e.g. 'Disk')

        save : str or None
            Save the result of this step to the specified file if not None.

    Equalization
    ------------
    equalization : dict or None
        Equalization step parameter.
        See also :func:`ClearMap.ImageProcessing.LocalStatistics.local_percentile`

        percentile : tuple
            The lower and upper percentiles used to estimate the equalization.
            The lower percentile is used for normalization, the upper to limit the
            maximal boost to a maximal intensity above this percentile.

        max_value : float
            The maximal intensity value in the equalized image.

        selem : tuple
            The structural element size to estimate the percentiles.
            Should be larger than the larger vessels.

        spacing : tuple
            The spacing used to move the structural elements.
            Larger spacings speed up processing but become locally less precise.

        interpolate : int
            The order of the interpolation used in constructing the full
            background estimate in case a non-trivial spacing is used.

        save : str or None
          Save the result of this step to the specified file if not None.


    DoG Filter
    ----------
    dog_filter : dict or None
        Difference of Gaussian filter step parameter.

        shape : tuple
            The shape of the filter.
            This should be near the typical cell size.

        sigma : tuple or None
             The std of the inner Gaussian.
             If None, determined automatically from shape.

        sigma2 : tuple or None
             The std of the outer Gaussian.
             If None, determined automatically from shape.

        save : str or None
            Save the result of this step to the specified file if not None.


    Maxima detection
    ----------------
    maxima_detection : dict or None
        Extended maxima detection step parameter.

        h_max : float or None
            The 'height' for the extended maxima.
            If None, simple local maxima detection is used.

        shape : tuple
            The shape of the structural element for extended maxima detection.
            This should be near the typical cell size.

        threshold : float or None
            Only maxima above this threshold are detected. If None, all maxima
            are detected.

        saturation : float or None
            The value from which the pixels of the source are saturated, for instance
            65535 for a 16-bit camera. Each group of touching saturated pixels then has a
            flat top, which gives one cell, at its center. If None, the saturated cells are
            treated as the others: the background correction breaks their flat top, and they
            are found off their center and sometimes several times.
            See :func:`~ClearMap.Analysis.Measurements.maxima_detection.flatten_saturated`.

        saturated_size_max : int or None
            The largest group of saturated pixels that is a single cell. The larger ones
            are treated as if saturation was None. If None, there is no limit, and saturated
            cells that touch are merged.

        valid : bool
            If True, only detect cell centers in the valid range of the blocks with
            overlap.

        save : str or None
          Save the result of this step to the specified file if not None.


    Shape detection
    ---------------
    shape_detection : dict or None
        Shape detection step parameter.

        threshold : float
            Cell shape is expanded from maxima if pixels are above this threshold
            and not closer to another maxima.

        relative_cut : float or None
            If not None, trim each cell to the pixels of the image before the
            DoG filter that are at or above this fraction of the cell's own
            value, so cell size no longer grows with brightness. 0.5 finds the
            edge of a blurred nucleus. Use a low threshold with it.

        relative_cut_sigma : float, tuple or None
            Gaussian sigma in pixels to smooth the image the cell's value is
            read from, so a single bright pixel does not set the cut. About half
            the point spread width.

        save : str or None
          Save the result of this step to the specified file if not None.


    Intensity detection
    -------------------
    intensity_detection : dict or None
        Intensity detection step parameter.

        method : {'max'|'min','mean'|'sum'}
            The method to use to measure the intensity of a cell.

        shape : tuple or None
            If no cell shapes are detected a disk of this shape is used to measure
            the cell intensity.

        save : str or None
            Save the result of this step to the specified file if not None.

    References
    ----------
    [1] Renier, Adams, Kirst, Wu et al., "Mapping of Brain Activity by Automated Volume Analysis of Immediate Early Genes.", Cell 165, 1789 (2016)
    [1] Kirst et al., "Mapping the Fine-Scale Organization and Plasticity of the Brain Vasculature", Cell 180, 780 (2020)
    """

    # initialize sink
    initialize_sinks(cell_detection_parameter, source_geometry.shape(source), source_geometry.order(source))

    cell_detection_parameter.update(verbose=processing_parameter.get('verbose', False))

    n_processes = sanitize_n_processes(processing_parameter.get('processes'))
    n_threads = max(1, int(available_cpu_count() / n_processes))  # Number of threads so that * n_processes, fills CPUs

    sink_location = clearmap_io.location(sink) if sink is not None else None
    sink_path = Path(sink_location) if sink_location is not None else None
    result_directory = Path(tempfile.mkdtemp(prefix='cells_blocks_',
                                             dir=sink_path.parent if sink_path is not None else None))

    try:
        results = bp.process(detect_cells_block, source, sink=None, function_type='block', return_result=True,
                             return_blocks=False, parameter=cell_detection_parameter, cancel_token=cancel_token,
                             result_directory=result_directory, **{**processing_parameter, **{'n_threads': n_threads}})

        # merge results
        results = pd.concat((pd.read_feather(r) for r in results), ignore_index=True)

        # save results
        if sink is None:
            return results
        else:
            results.to_feather(sink)
            return sink

    finally:
        shutil.rmtree(result_directory, ignore_errors=True)


def detect_cells_block(source, parameter=default_cell_detection_parameter,
                       n_threads=None, result_directory=None):
    """Detect cells in a Block.

    Returns
    -------
    pandas.DataFrame or str
        If ``result_directory`` is None, returns a DataFrame with explicit
        cell-property columns.

        If ``result_directory`` is provided, writes the block table to a
        per-block Feather file and returns the file path.
    """

    # Release the previous crop's intermediate arrays before retrying with a larger halo.
    while True:
        result = _detect_cells_crop(source, parameter, n_threads, result_directory)
        if not isinstance(result, Block):
            return result
        source = result


def _expand_clipped_maxima(source, labels, count):
    """Grow only cut faces reached by a maximum that intersects the valid region."""
    lower, upper = list(source.lower), list(source.upper)
    present = None
    for axis, extent in enumerate(source.source.shape):
        for face, boundary in ((0, lower[axis] == 0), (-1, upper[axis] == extent)):
            if boundary:
                continue
            edge = labels.take(face, axis=axis)
            if not edge.any():
                continue
            if present is None:
                present = np.zeros(count + 1, dtype=bool)
                present[labels[source.valid.slicing]] = True
                present[0] = False
            if present[edge].any():
                step = source.shape[axis]
                if face == 0:
                    lower[axis] = max(0, lower[axis] - step)
                else:
                    upper[axis] = min(extent, upper[axis] + step)

    if tuple(lower) == tuple(source.lower) and tuple(upper) == tuple(source.upper):
        return None

    # Keep ownership and output file identity fixed as the crop grows.
    crop = tuple(map(slice, lower, upper))
    valid = tuple(slice(lo + a - new, lo + b - new)
                  for lo, a, b, new in zip(source.lower, source.valid.lower, source.valid.upper, lower))
    return Block(source=source.source, slicing=crop, valid_slicing=valid, iteration=source.iteration,
                 index=source.index, blocks_shape=source.blocks_shape)


def _expand_clipped_saturated(source, saturation, size_max):
    """Grow the crop if it cuts a small saturated group of the valid region: every block has to see it whole."""
    saturated = np.asarray(source.array) >= saturation
    if not saturated.any():
        return None
    groups, count = ndi.label(saturated, structure=np.ones((3,) * 3, dtype=bool))
    if size_max is not None:
        groups[np.bincount(groups.ravel())[groups] > size_max] = 0
    return _expand_clipped_maxima(source, groups, count)


def _detect_cells_crop(source, parameter, n_threads, result_directory):
    saturation_parameter = parameter.get('maxima_detection') or {}
    if saturation_parameter.get('saturation') is not None and saturation_parameter.get('valid'):
        expanded = _expand_clipped_saturated(source, saturation_parameter['saturation'],
                                             saturation_parameter.get('saturated_size_max', 30))
        if expanded is not None:
            return expanded

    # initialize parameter and slicing
    if parameter.get('verbose'):
        prefix = 'Block %s: ' % (source.info(),)
        total_time = tmr.Timer(prefix)
    else:
        prefix = ''

    base_slicing = source.valid.base_slicing
    valid_slicing = source.valid.slicing
    valid_lower = source.valid.lower
    valid_upper = source.valid.upper
    lower = source.lower

    results = {}
    centers = None

    steps_to_measure = {}  # FIXME: rename
    parameter_intensity = parameter.get('intensity_detection')
    if parameter_intensity:
        parameter_intensity = parameter_intensity.copy()
        measure = parameter_intensity.pop('measure', [])
        measure = measure if measure else []
        valid_measurement_keys = list(default_cell_detection_parameter.keys()) + ['source']
        for m in measure:
            if m not in valid_measurement_keys:
                raise KeyError(f'Unknown measurement: {m}')
            if m != 'source' and not parameter.get(m):
                # A disabled step returns its input (see run_step): the measure would silently be that of the source
                raise ClearMapValueError(f'Cannot measure the intensity after the step "{m}": it is disabled '
                                         f'({m}={parameter.get(m)!r}). Enable the step or remove "{m}" from the '
                                         f'"measure" list of intensity_detection.')
            steps_to_measure[m] = None
    else:
        measure = []

    if 'source' in steps_to_measure:
        steps_to_measure['source'] = source

    default_step_params = {'parameter': parameter, 'steps_to_measure': steps_to_measure, 'prefix': prefix,
                           'base_slicing': base_slicing, 'valid_slicing': valid_slicing}

    # WARNING: if param_illumination: previous_step = source, not np.array(source.array)
    corrected = run_step('illumination_correction', np.array(source.array),
                         ic.correct_illumination, **default_step_params)

    background = run_step('background_correction', corrected, remove_background,
                          remove_previous_result=True, **default_step_params)

    equalized = run_step('equalization', background, equalize, remove_previous_result=True,
                         extra_kwargs={'mask': None}, **default_step_params)

    dog = run_step('dog_filter', equalized, dog_filter,  # TODO: DoG filter != .title()
                   remove_previous_result=True, **default_step_params)

    # Maxima detection
    parameter_maxima = parameter.get('maxima_detection')
    parameter_shape = parameter.get('shape_detection')

    if parameter_shape or parameter_intensity:
        if not parameter_maxima:
            print(f'{prefix}Warning: maxima detection needed for shape and intensity detection!')
            parameter_maxima = {}

    if parameter_maxima:
        parameter_maxima = dict(parameter_maxima)  # A copy: blocks processed without subprocess share the parameter
        valid = parameter_maxima.pop('valid', None)
        saturation = parameter_maxima.pop('saturation', None)
        saturated_size_max = parameter_maxima.pop('saturated_size_max', 30)
        if saturation is not None:
            cut_faces = [(axis, face) for axis, extent in enumerate(source.source.shape)
                         for face, cut in ((0, source.lower[axis] > 0), (-1, source.upper[axis] < extent)) if cut]
            dog = md.flatten_saturated(dog, source.array, saturation, size_max=saturated_size_max, cut_faces=cut_faces)
        maxima = run_step('maxima_detection', dog, md.find_maxima, extra_kwargs={'verbose': parameter.get('verbose')},
                          remove_previous_result=False,
                          **{**default_step_params, 'parameter': {**parameter, 'maxima_detection': parameter_maxima}})
        # center of maxima
        if parameter_maxima['h_max']:
            centers = md.find_center_of_maxima(source.array, maxima=maxima, verbose=parameter.get('verbose'))
        else:
            if parameter_shape:
                threshold = parameter_shape.get('threshold', 0)
                print(f'{prefix}masking maxima centers by (dog > {threshold}) for shape detection')
                mask = dog > threshold
                maxima = maxima * mask

            # We treat the eventuality of connected components of size>1 in the mask (maxima>0);
            # the choice of the structure matrix for connectivity could need discussion.
            # with no further adaptation the maxima_labeling consumes too much memory
            maxima_labels, count = ndi.label(maxima, structure=np.ones((3,) * 3, dtype='bool'))
            if valid and count:
                expanded = _expand_clipped_maxima(source, maxima_labels, count)
                if expanded is not None:
                    return expanded
            centers = np.vstack(md.label_representatives(maxima_labels)).transpose()
            # we could come back to the ancient version
            # centers = ap.where(maxima, processes=n_threads).array 
        del maxima

        # The cells of this block are those centered in its valid region. The centers in the overlap with the
        # neighbouring blocks still seed the shape detection, so that a cell at the border of the valid region
        # does not flood its neighbour's territory; they are dropped from the results at the end.
        if valid:
            valid = np.ones(len(centers), dtype=bool)
            for c, l, u in zip(centers.T, valid_lower, valid_upper):
                valid = np.logical_and(valid, np.logical_and(l <= c, c < u))
        else:
            valid = None
    else:
        valid = None

    # cell shape detection  # FIXME: may use centers without assignment
    if parameter_shape:
        if parameter.get('verbose'):
            timer = tmr.Timer(prefix)
        try:
            binary = parameter_shape.get('as_binary_mask', False)
            shape_kwargs = dict(verbose=parameter.get('verbose'), processes=n_threads, return_sizes=True,
                                reference=equalized)
            if binary:
                # Keep labels for per-cell measurements, with the same boundaries as a binary watershed.
                shape_kwargs.update(as_binary_mask=False, watershed_line=True)

            def shape_to_save(result):
                return result[0] > 0 if binary else result[0]

            shape, sizes = run_step('shape_detection', dog, sd.detect_shape, args=[centers],
                                    presave_parser=shape_to_save, extra_kwargs=shape_kwargs,
                                    remove_previous_result=True, **default_step_params)
        except ClearMapValueError as err:
            if str(err) == 'An uint array with 0 values will lead to inconsistent results, consider a histogram transform or dtype conversion.':
                warnings.warn('This block is likely to contain corrupted data, an empty output will be provided for this block.')
                centers = centers[:0]
                sizes = np.array([], dtype=int)
                shape = None
                valid = None
            else:
                raise

        if parameter.get('verbose'):
            timer.print_elapsed_time('Shape detection')

        valid = sizes > 0 if valid is None else valid & (sizes > 0)
        results['size'] = sizes
    else:
        shape = None

    # cell intensity detection
    if parameter_intensity:
        parameter_intensity, timer = print_params(parameter_intensity, 'intensity_detection', prefix,
                                                  parameter.get('verbose'))

        # The radius of the ball to measure in when there are no cell shapes. Not a parameter of sd.find_intensity
        parameter_intensity.pop('save', None)
        r = parameter_intensity.pop('shape', None)
        if r is None:
            r = 3
        elif isinstance(r, (tuple, list)):
            r = r[0]

        for m in measure:
            if shape is not None:
                max_label = centers.shape[0]
                intensity = sd.find_intensity(steps_to_measure[m], label=shape,
                                              max_label=max_label, **parameter_intensity)
            else:  # WARNING: prange but me.measure_expression not parallel since processes=1
                image = np.asarray(io_ops.read(steps_to_measure[m]))  # measure_expression refuses a Block
                intensity = me.measure_expression(image, centers, search_radius=r,
                                                  **parameter_intensity, n_processes=1, verbose=False).array

            results[m] = intensity

        if parameter.get('verbose'):
            timer.print_elapsed_time('Intensity detection')

    # FIXME: extract DF creation
    if centers is None:
        centers = np.zeros((0, 3), dtype=int)

    if valid is not None:
        centers = centers[valid]
        results = {k: v[valid] for k, v in results.items()}
    # correct coordinate offsets of blocks
    centers = centers + lower

    # create named result table
    results = {'x': centers[:, 0], 'y': centers[:, 1], 'z': centers[:, 2], **results}

    if parameter_shape and 'size' not in results:  # TODO: check if required
        results['size'] = np.zeros(len(centers), dtype=int)

    for m in measure:
        if m not in results:
            results[m] = np.zeros(len(centers))

    results = pd.DataFrame(results)

    if result_directory is not None:
        result_directory.mkdir(exist_ok=True)

        block_id = source.iteration
        if block_id is None:
            block_id = 0

        result_path = result_directory / f'cells_block_{block_id:04d}.feather'
        results.to_feather(result_path)

        if parameter.get('verbose'):
            print(f'{prefix}Wrote block cell table: {result_path}, rows={len(results):d}, '
                  f'columns={list(results.columns)}', flush=True)

        results = result_path

    if parameter.get('verbose'):
        total_time.print_elapsed_time('Cell detection')

    gc.collect()

    return results


###############################################################################
# ## Cell detection processing steps
###############################################################################

def remove_background(source, shape, form='Disk'):
    selem = se.structure_element(shape, form=form, ndim=2)  # FIXME: use skimage kernel
    selem = np.array(selem).astype('uint8')
    removed = np.empty(source.shape, dtype=source.dtype)
    for z in range(source.shape[2]):
        # img[:,:,z] = img[:,:,z] - grey_opening(img[:,:,z], structure=structureElement('Disk', (30,30)))
        # img[:,:,z] = img[:,:,z] - morph.grey_opening(img[:,:,z], structure=structureElement('Disk', (150,150)))
        removed[:, :, z] = source[:, :, z] - np.minimum(source[:, :, z],
                                                        cv2.morphologyEx(source[:, :, z], cv2.MORPH_OPEN, selem))
    return removed


def dog_filter(source, shape, sigma=None, sigma2=None):
    if shape is not None:
        fdog = fk.filter_kernel(ftype='dog', shape=shape, sigma=sigma, sigma2=sigma2)
        fdog = fdog.astype('float32')
        filtered = ndf.correlate(source, fdog)
        filtered[filtered < 0] = 0
        return filtered
    else:
        return source


def detect_maxima(source, h_max=None, shape=5, threshold=None, verbose=False):  # FIXME: use to refactor
    # extended maxima
    maxima = md.find_maxima(source, h_max=h_max, shape=shape, threshold=threshold, verbose=verbose)

    # center of maxima
    if h_max:
        centers = md.find_center_of_maxima(source, maxima=maxima, verbose=verbose)
    else:
        centers = ap.where(maxima).array  # FIXME: prange

    return centers


def equalize(source, percentile=(0.5, 0.95), max_value=1.5, selem=(200, 200, 5), spacing=(50, 50, 5),
             interpolate=1, mask=None):
    equalized = local_percentile(source, percentile=percentile, mask=mask, dtype=float,
                                 selem=selem, spacing=spacing, interpolate=interpolate)
    normalize = 1/np.maximum(equalized[..., 0], 1)
    maxima = equalized[..., 1]
    ids = maxima * normalize > max_value
    normalize[ids] = max_value / maxima[ids]
    equalized = np.array(source, dtype=float) * normalize
    return equalized


###############################################################################
# ## Cell filtering
###############################################################################


def filter_cells(source, sink, thresholds):
    """
    Filter an array of detected cells according to the thresholds.

    Arguments
    ---------
    source : str, array or Source
        The source for the cell data.
    sink : str, array or Source
        The sink for the results.
    thresholds : dict
        Dictionary of the form {name : threshold} where name refers to the
        column in the cell data and threshold can be None, a float
        indicating a minimal threshold or a tuple (min, max) where min, max can be
        None or a minimal and maximal threshold value. Both bounds are inclusive, so
        that a cell at the saturation value of the dtype passes a default max filter.

    Returns
    -------
    sink : str, array or Source
        The thresholded cell data.
    """
    source = io_ops.open_ro(source)

    cells_mask = np.ones(source.shape[0], dtype=bool)
    for filter_name, thrsh in thresholds.items():
        if thrsh is not None:
            if not isinstance(thrsh, (tuple, list)) and isinstance(thrsh, (int, float)):
                thrsh = (thrsh, None)
            if thrsh[0] is not None:  # high pass
                cells_mask = np.logical_and(cells_mask, thrsh[0] <= source[filter_name])
            if thrsh[1] is not None:  # low pass (inclusive)
                cells_mask = np.logical_and(cells_mask, source[filter_name] <= thrsh[1])
    cells_filtered = source[cells_mask]

    return io_ops.write(sink, cells_filtered)


###############################################################################
# ## Tests
###############################################################################

def _test():
    """Tests."""
