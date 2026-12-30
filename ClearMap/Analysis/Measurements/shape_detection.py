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

import sys
import warnings

import numpy as np

import skimage.measure
import skimage.morphology
import scipy.ndimage
import scipy.ndimage.measurements


import ClearMap.Utils.Timer as tmr
import ClearMap.Utils.HierarchicalDict as hdict
from ClearMap.IO import io_ops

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

def seed_pixels(seeds):
    """
    Integer pixel coordinates of seeds.

    Fractional coordinates, such as the centers of mass of the maxima found with
    an h-max transform, are truncated, as the voxelization previously used for
    the seeds did. Integer coordinates are returned as they are.

    Arguments
    ---------
    seeds : array
        Seed coordinates, one row per seed.

    Returns
    -------
    pixels : array
        Integer seed coordinates.
    """
    points = np.asarray(seeds)
    if not np.issubdtype(points.dtype, np.integer):
        points = np.trunc(points).astype(int)
    return points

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

def detect_shape(source, seeds, threshold=None, verbose=False, processes=None, as_binary_mask=False, return_sizes=False, seeds_as_labels = False, watershed_line=True,
                 relative_cut=None, relative_cut_sigma=None, reference=None):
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
    relative_cut : float or None
        If not None, trim each object to the pixels at or above this fraction
        of its own reference value (see :func:`cut_relative`), so its size no
        longer grows with its brightness. Use a low threshold with it, so the
        watershed does not cut objects short first. Not with seeds_as_labels.
    relative_cut_sigma : float, tuple or None
        Gaussian sigma in pixels to smooth the image the reference value is
        read from. Use about half the point spread width.
    reference : array, str, Source or None
        Image to cut, e.g. the image before the DoG filter (in the cell detection, the
        equalized image, or the background corrected one without equalization).
        If None, use source.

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
        hdict.pprint(head='Shape detection', threshold=threshold,
                     relative_cut=relative_cut, relative_cut_sigma=relative_cut_sigma)
  
    source = io_ops.read(source)
    seeds = io_ops.open_ro(seeds)
    mask = None if threshold is None else source > threshold
    if relative_cut is not None:
        if seeds_as_labels:
            raise ValueError('The relative cut needs the seeds as points, not as labels.')
        _check_relative_cut(relative_cut, relative_cut_sigma)
        # Read before the shift of an unsigned source below, which changes source in place
        cut_image = source if reference is None else io_ops.read(reference)
        if np.may_share_memory(cut_image, source):  # e.g. the reference is the source if the DoG filter is disabled
            cut_image = cut_image.copy()
    if seeds_as_labels:
        peaks = seeds
    else:
        # The centers of the maxima found with h_max are fractional: the seeds are the pixels they fall in
        peaks = labeled_pixels_from_centers(seed_pixels(seeds), np.arange(1, seeds.shape[0]+1), source.shape)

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

    if relative_cut is not None:
        points = seed_pixels(seeds)
        shapes = cut_relative(shapes, points, cut_image, relative_cut, sigma=relative_cut_sigma)

    if verbose:
        timer.print_elapsed_time('Shape detection')

    if return_sizes:
        # One size per seed: a seed below the threshold, or cut away, has no shape, and its size is 0, not missing
        max_label = shapes.max() if seeds_as_labels else max(int(shapes.max()), seeds.shape[0])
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

def _check_relative_cut(fraction, sigma):
    if not 0 < fraction <= 1:
        raise ValueError(f'The relative cut must be a fraction above 0 and up to 1, got {fraction}.')
    if sigma is not None and np.any(np.asarray(sigma) < 0):
        raise ValueError(f'The smoothing of the relative cut cannot be negative, got {sigma}.')


def cut_relative(label, seeds, image, fraction, sigma=None):
    """
    Trim each labeled object to the pixels at or above a fraction of its own value.

    Object i + 1 belongs to seed i, as in :func:`detect_shape`. Its reference
    value is the image at the seed, smoothed by sigma if given; pixels of the
    object below fraction times that value are removed, as is any part no longer
    connected to the seed. For a blurred object of uniform intensity the edge
    lies at half the interior intensity, so fraction 0.5 recovers its outline
    at any brightness. Labels without a seed are removed.

    Arguments
    ---------
    label : array
        Labeled image, e.g. the result of the watershed in :func:`detect_shape`.
    seeds : array
        Seed coordinates, one row per object, in label order.
    image : array
        Image to cut, e.g. the image before the DoG filter.
    fraction : float
        Fraction of each object's reference value at which to cut, above 0 and up to 1.
    sigma : float, tuple or None
        Gaussian sigma in pixels for smoothing the image the reference value is
        read from. If None, the value at the seed pixel is used.

    Returns
    -------
    label : array
        The labeled image with each object trimmed.
    """
    _check_relative_cut(fraction, sigma)
    label = np.asarray(label)
    image = np.asarray(image)
    points = np.asarray(seeds).reshape(-1, image.ndim)
    n_seeds = len(points)
    if n_seeds == 0:
        return np.zeros_like(label)
    points = np.clip(seed_pixels(points), 0, np.array(image.shape) - 1)

    smoothed = image if sigma is None else scipy.ndimage.gaussian_filter(image.astype(float), sigma)
    level = np.full(max(int(label.max()), n_seeds) + 1, np.inf)
    level[1:n_seeds + 1] = fraction * smoothed[tuple(points.T)]
    keep = (label > 0) & (image >= level[label])

    # Keep only the part of each object connected to its own seed, joining pixels that touch at faces,
    # edges or corners as everywhere else in the cell detection. The components are those of equal labels:
    # a neighbour does not join two parts of an object
    components = skimage.measure.label(np.where(keep, label, 0), background=0, connectivity=keep.ndim)
    at_seed = np.zeros(len(level), dtype=components.dtype)
    at_seed[1:n_seeds + 1] = components[tuple(points.T)]
    keep &= components == at_seed[label]
    return np.where(keep, label, 0)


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
    sizes : array
        Measured intensities
    """

    if verbose:
        timer = tmr.Timer()
        hdict.pprint(head='Size detection:', max_label=max_label)

    label = io_ops.open_ro(label)

    if max_label is None:
        max_label = int(label.max())

    sizes = scipy.ndimage.measurements.sum(np.ones(label.shape, dtype=bool),
                                           labels=label, index=np.arange(1, max_label + 1))

    if verbose:
        timer.print_elapsed_time(head='Size detection')

    return sizes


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

    measure_functions = {
      'sum': scipy.ndimage.measurements.sum,
      'mean': scipy.ndimage.measurements.mean,
      'max': scipy.ndimage.measurements.maximum,
      'min': scipy.ndimage.measurements.minimum
    }

    try:
        intensities = measure_functions[method](source, labels=label, index=np.arange(1, max_label + 1))
    except KeyError:
        raise RuntimeError(f'Unknown method {method}, expected one of {measure_functions.keys()}')

    if verbose:
        timer.print_elapsed_time(head='Intensity detection')

    return intensities
