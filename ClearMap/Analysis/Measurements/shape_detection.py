# -*- coding: utf-8 -*-
"""
ShapeDetection
==============

Module with routines for shape and size detection of objects such as cells.

Note
----
The shape detection is based on a seeded and masked watershed. The module is 
based on the ndimage library. For faster implementation of intensity 
and radial measurements see the modules listed below.

See also
--------
:mod:`ClearMap.Analysis.Measurements.MeasureExpression` and 
:mod:`ClearMap.Analysis.Measurements.radius_measurements`
"""
__author__ = 'Christoph Kirst <christoph.kirst.ck@gmail.com>'
__license__ = 'GPLv3 - GNU General Public License v3 (see LICENSE.txt)'
__copyright__ = 'Copyright © 2020 by Christoph Kirst'
__webpage__ = 'https://idisco.info'
__download__ = 'https://github.com/ClearAnatomics/ClearMap'

import math
import sys
import warnings

import numpy as np

import skimage.morphology


import ClearMap.Utils.Timer as tmr
import ClearMap.Utils.HierarchicalDict as hdict
from ClearMap.IO import io_ops
from ClearMap.Utils.exceptions import ClearMapValueError

# The labels of the watershed. scikit-image < 0.21 cast its markers to int32; from 0.21 the labels keep the dtype of the
# markers, and every array of the watershed which holds labels with them (the masked markers, the padded output, its
# cropped copy): int64 markers made the cell detection peak about 1.45 times higher
WATERSHED_LABEL_DTYPE = np.int32
# Voxels counted by one np.bincount of count_voxels_by_label, which copies them as int64 (8 MiB). As fast as one plane
# of a cell detection block at a time (130 k voxels) and much faster for small planes; larger chunks are slower
LABEL_COUNTING_CHUNK_VOXELS = 2 ** 20

##############################################################################
# Cell shape detection
##############################################################################

# version for python >=3.11
def labeled_pixels_from_centers(centers, weights, shape):
    """label the pixels specify by the centers with the weights.

    Parameters
    ----------
    centers : np.ndarray
        (n_points,dim) array with points coords, its dtype is the one of weights
    weights : np.ndarray
        (n_points,) shaped array
    shape : tuple
        the shape of the output array.
    """
    if sys.version_info < (3, 11):
        raise RuntimeError('This function requires Python 3.11 or higher.')

    if centers.shape[0] != weights.shape[0]:
        raise ValueError(f'The number of weights must equal the number of points. '
                         f'got {weights.shape[0]} weights and {centers.shape[0]} points')
    
    if len(shape) != centers.shape[1]:
        raise ValueError(f'Received shape, points with points.shape[1] != len(shape) '
                         f'got {len(shape)} shape and {centers.shape[1]} points')
    
    out = np.zeros(shape, dtype=weights.dtype)
    transposed = centers.transpose()
    out[*transposed] = weights

    return out

# For python < 3.11
# def labeled_pixels_from_centers(centers,weights,shape):
#     """label the pixels specify by the centers with the weights.
#
#     This is restricted to 3d shapes for now, a code that will work with python >=3.11
#     is commented out for now
#
#     Parameters
#     ----------
#     centers : np.ndarray
#         (n_points,dim) array with points coords, its dtype is the one of weights
#     weights : np.ndarray
#         (n_points,) shaped array
#     shape : tuple
#         the shape of the output array.
#     """
#
#     if centers.shape[0]!=weights.shape[0]:
#         raise ValueError("The number of weights must equal the number of points.")
#
#     if len(shape)!=centers.shape[1]:
#         raise ValueError("Received shape, points with points.shape[1] != len(shape) ")
#
#     B = np.zeros(shape,dtype = weights.dtype)
#     xs,ys,zs = centers.transpose()
#     B[xs,ys,zs]=weights
#     return B

def detect_shape(source, seeds, threshold=None, verbose=False, processes=None, as_binary_mask=False, return_sizes=False, seeds_as_labels = False, watershed_line=True):
    """Detect object shapes by generating a labeled image from seeds.

    Optionally, the output is replaced by to a mere binary mask and the
    distinct shapes sizes are also returned.

    Parameters
    ----------
    source : array, str or Source
        Source image.
    seeds : array, str or Source
        Cell centers as point coordinates if seeds_as_labels is False. See below otherwise.
    threshold : float or None
        Threshold to determine mask for watershed, pixel below this are
        treated as background. If None, the seeds are expanded indefinitely.
    verbose :bool
        If True, print progress info.
    as_binary_mask : bool, optional
        If the first output is to be the mask of all shapes, by default False.
    return_sizes : bool, optional
        If the sizes of the various shapes are to be returned too, by default False.
    seeds_as_labels: bool, optional
        Defaults to False. If True the input seeds is considered to be a labeled image w/
        the initial basins.
    watershed_line: bool, optional
        Defaults to True. If True the watershedding is made with a line of background pixels
        inbetween the labeled regions. The value True is forced if as_binary_mask is True.
        
    Returns
    -------
    shapes : array
        Labeled image, where each label indicates an object. Optionally replaced
        by shapes>0, see above.

    sizes : (optional) the sizes of the shapes, in the same order are the seeds.
    """
    # if we as_binary_mask=True, there is only one reasonable choice for watershed_line
    watershed_line = as_binary_mask or watershed_line
    if verbose:
        timer = tmr.Timer()
        hdict.pprint(head='Shape detection', threshold=threshold)
  
    source = io_ops.read(source)
    seeds = io_ops.open_ro(seeds)
    mask = None if threshold is None else source > threshold
    max_label = int(np.asarray(seeds).max(initial=0)) if seeds_as_labels else seeds.shape[0]
    if max_label > np.iinfo(WATERSHED_LABEL_DTYPE).max:
        raise ClearMapValueError(f'Shape detection labels its seeds as {np.dtype(WATERSHED_LABEL_DTYPE)}, which holds '
                                 f'labels up to {np.iinfo(WATERSHED_LABEL_DTYPE).max}; got {max_label} seeds. '
                                 f'Detect the shapes in smaller blocks.')
    if seeds_as_labels:  # An array: the watershed takes anything else for a number of seeds. No copy if int32 already
        peaks = np.asarray(seeds).astype(WATERSHED_LABEL_DTYPE, copy=False)
    else:
        peaks = labeled_pixels_from_centers(seeds, np.arange(1, max_label + 1, dtype=WATERSHED_LABEL_DTYPE),
                                            source.shape)

    # We check that source has no 0 value otherwise the map source -> -source is not necessarily decreasing, e.g. for source.dtype=uint16.
    if np.any(source == 0) and np.issubdtype(source.dtype,np.unsignedinteger):
        max_val = np.ma.minimum_fill_value(source)
        print('Received uint source array with 0 values. To avoid inconsistent results in watershedding, '
              'we need to shift the source intensity by 1 prior to taking its opposite.')
        if not source.max() < max_val:
            source = np.clip(source, a_min=None, a_max=max_val-1)
            warnings.warn(f'Received an uint source using the full range of available values. '
                          f'We had to clip upper values to {max_val-1} before shifting intensity by 1.')
        source += 1

    if verbose:
        print('Shape detection: before watershed', flush=True)

    try:  # REFACTOR: do once at module level
        shapes = skimage.morphology.watershed(-source, peaks, mask=mask, watershed_line=watershed_line)
    except AttributeError:
        shapes = skimage.segmentation.watershed(-source, peaks, mask=mask, watershed_line=watershed_line)

    if verbose:
        print('Shape detection: after watershed, before unique check', flush=True)

    n_shape_labels = np.unique(shapes).size
    if verbose:
        print(f'Shape detection: after unique(shapes): {n_shape_labels}', flush=True)

    n_peak_labels = np.unique((peaks if mask is None else peaks * mask)).size
    if verbose:
        print(f'Shape detection: after unique(peaks/mask): {n_peak_labels}', flush=True)

    if n_shape_labels != n_peak_labels:
        labeled_pixels_str = ('there was no zero labeled pixel' if np.count_nonzero(shapes == 0) == 0 else
                              'there was some zero labeled pixel')
        raise RuntimeError(f'watersheding yields unexpected results: the seed number was {np.unique(peaks*mask).size-1} '
                           f'and the number of labeled region in output was {np.unique(shapes).size} '
                           f'counting the zero labeled region. However, {labeled_pixels_str}')

    if verbose:
        timer.print_elapsed_time('Shape detection')

    if return_sizes:
        max_label = shapes.max()
        sizes = find_size(shapes, max_label=max_label)
    
        if as_binary_mask:
            return (shapes > 0), sizes
        else:
            return shapes, sizes
    else:
        if as_binary_mask:
            return shapes > 0
        else:
            return shapes

def count_voxels_by_label(labels, *, max_label):
    """
    The number of voxels of each label of a labelled image

    The labels are counted a chunk of planes at a time (along the first axis), about LABEL_COUNTING_CHUNK_VOXELS
    voxels per chunk, or max_label + 1 when there are more labels: each np.bincount makes a result of max_label + 1
    counts, which costs no more than its chunk then. One np.bincount of the whole image would copy it as int64 (twice
    an int32 image), and summing an image of ones over the labels with scipy.ndimage.sum would copy the labels and the
    ones (8.5 times a uint16 block of the cell detection).

    Arguments
    ---------
    labels : array or Source
        Non-negative integer labels, of any shape.
    max_label : int
        The highest label counted; higher labels are ignored.

    Returns
    -------
    counts : array of int64
        counts[i] is the number of voxels labelled i, for i from 0 to max_label.
    """
    labels = np.asarray(labels)
    voxels_per_plane = int(np.prod(labels.shape[1:]))  # 1 for a 1D array: chunks of voxels
    planes_within_the_budget = LABEL_COUNTING_CHUNK_VOXELS // voxels_per_plane
    planes_for_the_labels = math.ceil((max_label + 1) / voxels_per_plane)
    chunk_planes = max(1, planes_within_the_budget, planes_for_the_labels)
    counts = np.zeros(max_label + 1, dtype=np.int64)
    for start in range(0, labels.shape[0], chunk_planes):
        chunk = labels[start:start + chunk_planes]  # A view; its ravel too when the labels are C-contiguous
        counts += np.bincount(chunk.ravel(), minlength=max_label + 1)[:max_label + 1]
    return counts


def find_size(label, max_label=None, verbose=False):
    """
    Find size given object shapes as a labled image

    Arguments
    ---------
    label : array, str or Source
        Labeled image in which each object has its own label.
    max_label : int or None
        Maximal label to include, if None use all label.
    verbose : bool
        Print progress info.

    Returns
    -------
    sizes : array of int64
        The number of voxels of each label, from 1 to max_label.
    """

    if verbose:
        timer = tmr.Timer()
        hdict.pprint(head='Size detection:', max_label=max_label)

    label = io_ops.open_ro(label)

    if max_label is None:
        max_label = int(label.max())

    sizes = count_voxels_by_label(label, max_label=max_label)[1:]

    if verbose:
        timer.print_elapsed_time(head='Size detection')

    return sizes


def _labelled_voxels(source, label, max_label):
    """The labels and the values of the voxels labelled 1 to max_label, in C order"""
    flat_labels = np.asarray(label).ravel()
    labelled = np.flatnonzero(flat_labels)
    labelled = labelled[flat_labels[labelled] <= max_label]
    return flat_labels[labelled], np.asarray(source).ravel()[labelled]


def _sum_by_label(labels, values, max_label):
    """The sum of each label 1 to max_label, in float64. The values of a label are added in C order (np.bincount), the
    order of scipy.ndimage.sum: float sums are equal to its sums to the last bit"""
    return np.bincount(labels, weights=values, minlength=max_label + 1)[1:]


def _mean_by_label(labels, values, max_label):
    """The mean of each label in float64: the sum over the count, NaN for a label without voxels"""
    counts = count_voxels_by_label(labels, max_label=max_label)[1:]
    return _sum_by_label(labels, values, max_label) / counts.astype(np.float64)


def _max_by_label(labels, values, max_label):
    """The maximum of each label, in the dtype of the values: NaN for a label with a NaN (np.maximum), 0 for a label
    without voxels"""
    maxima = np.zeros(max_label + 1, dtype=values.dtype)  # A label without voxels keeps 0
    maxima[labels] = values  # Each label starts from one of its own values (any of them)
    # np.maximum.at applies np.maximum in place for each voxel in turn, also when an index repeats (a label has many
    # voxels): maxima[labels[i]] = np.maximum(maxima[labels[i]], values[i]). The buffered
    # maxima[labels] = np.maximum(maxima[labels], values) would keep the last voxel of each label, not its maximum
    np.maximum.at(maxima, labels, values)
    return maxima[1:]


def _min_by_label(labels, values, max_label):
    """The minimum of each label, in the dtype of the values: NaN are skipped unless a label has only NaN (np.fmin), 0
    for a label without voxels"""
    minima = np.zeros(max_label + 1, dtype=values.dtype)  # A label without voxels keeps 0
    minima[labels] = values  # Each label starts from one of its own values (any of them)
    np.fmin.at(minima, labels, values)  # In place for each voxel in turn, as np.maximum.at in _max_by_label
    return minima[1:]


def find_intensity(source, label, max_label=None, method='sum', verbose=False):
    """
    Find integrated intensity given object shapes as labeled image.

    Arguments
    ---------
    source : array, str, or Source
      Source to measure intensities from.
    label : array, str, or Source
      Labeled image with a separate label for each object.
    max_label : int or None
      Maximal label to include. If None, use all.
    method : {'sum', 'mean', 'max', 'min'}
      Method to use to measure the intensities in each object's area.
    verbose : bool
      If True, print progress information.

    Returns
    -------
    intensities : array
      Measured intensities.
    """
    method = method.lower()
    if verbose:
        timer = tmr.Timer()
        hdict.pprint(head='Intensity detection:', max_label=max_label, method=method)

    source = io_ops.read(source)
    label = io_ops.open_ro(label)

    if max_label is None:
        max_label = label.max()
    max_label = int(max_label)

    # Each measure reads the labelled voxels only, a few percent of a block. scipy.ndimage.sum, mean, maximum and
    # minimum would read the whole block, and sort it for the maximum and the minimum (7 times a uint16 block)
    measure_functions = {
        'sum': _sum_by_label,
        'mean': _mean_by_label,
        'max': _max_by_label,
        'min': _min_by_label,
    }
    if method not in measure_functions:
        raise ClearMapValueError(f'Unknown intensity method {method!r}, expected one of {sorted(measure_functions)}')
    labels, values = _labelled_voxels(source, label, max_label)
    intensities = measure_functions[method](labels, values, max_label)

    if verbose:
        timer.print_elapsed_time(head='Intensity detection')

    return intensities
