# -*- coding: utf-8 -*-
"""
ConvolvePointList
=================

Convolution on a subset of points only. 

Paralllel convolution of a kernel at specified points of the source only.
Useful to speed up processing in large arrays and only a smaller number of 
convolution points.

Note
----
  This module is heavily used in the 
  :mod"`~ClearMap.ImageProcessing.Skeletonization` algorithm.
"""
__author__    = 'Christoph Kirst <christoph.kirst.ck@gmail.com>'
__license__   = 'GPLv3 - GNU General Public License v3 (see LICENSE)'
__copyright__ = 'Copyright © 2020 by Christoph Kirst'
__webpage__   = 'http://idisco.info'
__download__  = 'http://www.github.com/ChristophKirst/ClearMap2'


import numpy as np;

import ClearMap.Utils.array_checks as ac

import pyximport;

from ClearMap.IO import dispatch
from ClearMap.IO.source import geometry_utils
from ClearMap.IO.source.Source import element_strides
from ClearMap.Utils.utilities import sanitize_n_processes, available_cpu_count

pyximport.install(setup_args={"include_dirs": [np.get_include()]}, reload_support=True)

import ClearMap.ParallelProcessing.DataProcessing.ConvolvePointListCode as code

###############################################################################
### Convolve point lists
###############################################################################

#TODO: use ArrayProcessing initialization tools 
# dtypes the Cython code (ConvolvePointListCode.pyx) is compiled for (source_t, kernel_t, sink_t).
_DTYPES = (np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.float32, np.float64)


def _prepare(source, kernel, sink, sink_dtype, npts, processes):
  """Validate and coerce the arguments shared by the convolve_3d_* functions.

  Returns
  -------
  source, kernel : arrays
    bool arrays are viewed as uint8.
  sink : array
    The sink (allocated if None) as seen by the user and ``o`` its uint8 view if it is bool.
  o : array
    The array handed to the Cython code.
  processes : int
    The number of processes.
  """
  d = ac.check_dtype(ac.bool_as_uint8(source), _DTYPES, 'source')
  k = ac.check_dtype(ac.bool_as_uint8(kernel), _DTYPES, 'kernel')
  if sink is None:
    sink = np.zeros(npts, dtype=kernel.dtype if sink_dtype is None else sink_dtype)
  if sink.ndim != 1 or sink.shape[0] != npts:
    raise ValueError(f'The sink has shape {sink.shape!r} but expected ({npts:d},)!')
  o = ac.check_dtype(ac.bool_as_uint8(sink), _DTYPES, 'sink')
  return d, k, sink, o, sanitize_n_processes(processes)


def _flatten(source, strides=None):
  """The source as a flat array, and its strides in this flat array.

  A flat index counts the elements in the order of a contiguous source (no copy), and in C order in a non-contiguous
  one, as in ``source.reshape(-1, order='A')``. A non-contiguous source is copied: its own strides are those of the
  array it is taken from, not of the flat array.

  Arguments
  ---------
  source : array
    The source.
  strides : array or None
    Only used for flat sources. For 3D sources, derive strides from the flattened layout.

  Returns
  -------
  flat : array
    The flat source.
  strides : array
    The strides, in elements.
  """
  if not isinstance(source, np.ndarray):
    source = dispatch.as_source(source).as_buffer()
  if source.ndim != 1 or strides is None:
    if geometry_utils.order(source) is None:
      source = np.ascontiguousarray(source)
    strides = element_strides(source)
  strides = ac.as_index_array(strides, 'strides', ndim=1)
  if len(strides) != 3:  # read unchecked by the Cython code
    raise ValueError(f'3 strides are required, found {len(strides):d}: the strides of a flat source must be given!')
  return source.reshape(-1, order='A'), strides


def convolve_3d(source, kernel, points = None, indices = None, x = None, y = None, z = None, sink = None, sink_dtype = None, strides = None, check_border = True, processes = available_cpu_count()):
  """Convolves source with a specified kernel at specific points only.
    
  Arguments
  ---------
  source : array
    3d binary array to convolve.
  kernel : array
    Convolution kernel.
  points : array
    List of points to convolve.
  indices : array
    Indices to convolve.
  x,y,z : array
    Arrays of x,y,z coordinates of points to convolve on
  sink : array
    Optional sink to write result to.
  sink_dtype : dtype)
    Optional type of the sink. If None, the kernel type is used as default.
  strides : array
    The strides of the source in case its given as a 1d list.
  check_border : bool
    If True, check if each kernel element is inside the source array shape.
  processes : int or None
    Number of processes to use.
  
  Returns
  -------
  convolved : array
    List of results of convolution at specified points
    
  Note
  ----
  Either points x,y,z or an index array needs to be given. This function wraps
  more specialized functions
        
  See also
  --------
  convolve_3d_points, convolve_3d_xyz, convolve_3d_indices
  """
    
  if points is not None and points.ndim == 1:
      indices = points;
      points = None;
    
  if points is not None:
    return convolve_3d_points(source, kernel, points, sink = sink, sink_dtype = sink_dtype, check_border = check_border, processes = processes);
  elif indices is not None:
    return convolve_3d_indices(source, kernel, indices, sink = sink, sink_dtype = sink_dtype, strides = strides, check_border = check_border, processes = processes);
  elif x is not None and y is not None and z is not None:
    return convolve_3d_xyz(source, kernel, x, y, z, sink = sink, sink_dtype = sink_dtype, check_border = check_border, processes = processes);
  else:
    raise RuntimeError('Positions expected to be given as points, index or x,y,z arrays');
  


def convolve_3d_points(source, kernel, points, sink = None, sink_dtype = None, check_border = True, processes = available_cpu_count()):
  """Convolves source with a specified kernel at specific points only
  
  Arguments
  ---------
  source : array
    3d binary array to convolve.
  kernel : array
    Convolution kernel.
  points : array
    List of points to convolve.
  sink : array
    Optional sink to write result to.
  sink_dtype : dtype)
    Optional type of the sink. If None, the kernel type is used as default.
  check_border : bool
    If True, check if each kernel element is inside the source array shape.
  processes : int or None
    Number of processes to use.
  
  Returns
  -------
  convolved : array
    List of results of convolution at specified points
  """
  
  points = ac.as_index_array(points, 'points', ndim=2)
  d, k, sink, o, processes = _prepare(source, kernel, sink, sink_dtype, points.shape[0], processes)

  if check_border:
    code.convolve_3d_points(d, k, points, o, processes);
  else:
    code.convolve_3d_points_no_check(d, k, points, o, processes);
  
  return sink;


def convolve_3d_xyz(source, kernel, x, y, z, sink = None, sink_dtype = None, check_border = True, processes = available_cpu_count()):
  """Convolves source with a specified kernel at specific points only
    
  Arguments
  ---------
  source : array
    3d binary array to convolve.
  kernel : array
    Convolution kernel.
  x,y,z : array
    Arrays of x,y,z coordinates of points to convolve on
  sink : array
    Optional sink to write result to.
  sink_dtype : dtype)
    Optional type of the sink. If None, the kernel type is used as default.
  check_border : bool
    If True, check if each kernel element is inside the source array shape.
  processes : int or None
    Number of processes to use.
  
  Returns
  -------
  convolved : array
    List of results of convolution.
  """
  
  x, y, z = (ac.as_index_array(c, name, ndim=1) for c, name in ((x, 'x'), (y, 'y'), (z, 'z')))
  if not (len(x) == len(y) == len(z)):
    raise ValueError(f'The x,y,z coordinates have different sizes: {len(x):d}, {len(y):d}, {len(z):d}!')
  d, k, sink, o, processes = _prepare(source, kernel, sink, sink_dtype, len(x), processes)

  if check_border:
    code.convolve_3d_xyz(d, k, x, y, z, o, processes);
  else:
    code.convolve_3d_xyz_no_check(d, k, x, y, z, o, processes);
  
  return sink;


def convolve_3d_indices(source, kernel, indices, sink = None, sink_dtype = None, strides = None, check_border = True, processes = available_cpu_count()):
  """Convolves source with a specified kernel at specific points given by a flat array index.
    
  Arguments
  ---------
  source : array
    3d binary array to convolve.
  kernel : array
    Convolution kernel.
  indices : array
    Flat indices to convolve, in ``source.reshape(-1, order='A')``.
  sink : array
    Optional sink to write result to.
  sink_dtype : dtype)
    Optional type of the sink. If None, the kernel type is used as default.
  strides : array
    The strides of the source in case its given as a 1d list.
  check_border : bool
    If True, check if each kernel element is inside the source array shape.
  processes : int or None
    Number of processes to use.
  
  Returns
  -------
  convolved : array
    List of results of convolution.
  """
  indices = ac.as_index_array(indices, 'indices', ndim=1)
  source, strides = _flatten(source, strides)
  d, k, sink, o, processes = _prepare(source, kernel, sink, sink_dtype, indices.shape[0], processes)

  if check_border:
    code.convolve_3d_indices(d, strides, k, indices, o, processes);
  else:
    code.convolve_3d_indices_no_check(d, strides, k, indices, o, processes);
  
  return sink;


def convolve_3d_indices_if_smaller_than(source, kernel, indices, max_value, sink = None, strides = None, check_border = True, processes = available_cpu_count()):
  """Convolves source with a specified kernel at specific points given by a flat array indx under conditon the value is smaller than a number
    
  Arguments
  ---------
  source : array
    3d binary array to convolve.
  kernel : array
    Convolution kernel.
  indices : array
    Flat indices to convolve, in ``source.reshape(-1, order='A')``.
  max_value : float
    Checks if the convolution result is smaller than this value.
  sink : array
    Optional sink to write result to.
  strides : array
    The strides of the source in case its given as a 1d list.
  check_border : bool
    If True, check if each kernel element is inside the source array shape.
  processes : int or None
    Number of processes to use.
  
  Returns
  -------
  convolved : array
    List of results of convolution at specified points
  """
  source, strides = _flatten(source, strides)
  d = ac.bool_as_uint8(source)
    
  npts = indices.shape[0];
  
  if sink is None:
    sink = np.zeros(npts, dtype = bool);
  
  if sink.shape[0] != npts:
     raise RuntimeError('The sinkput has not the expected size of %d but %d' % (npts, sink.shape[0]));
  
  if sink.dtype == bool:
    o = sink.view('uint8');
  else:
    o = sink;

  if kernel.dtype == bool:
    k = np.array(kernel, dtype = 'uint8');
  else:
    k = kernel;
  
  if processes is None:
    processes = available_cpu_count();
  
  #print d.dtype, strides.dtype, kernel.dtype, o.dtype
  if check_border:
    print(d.dtype, strides.dtype, k.dtype, indices.dtype, np.array(max_value).dtype, o.dtype)
    code.convolve_3d_indices_if_smaller_than(d, strides, k, indices, max_value, o, processes);
  else:
    code.convolve_3d_indices_if_smaller_than_no_check(d, strides, k, indices, max_value, o, processes);
  
  return sink;



def convolve_3d_find_smaller_than(source, search, indices, max_value, sink = None, processes = available_cpu_count()):
  """Convolves source with a specified kernel at specific points given by a flat array indx under conditon the value is smaller than a number
    
  Arguments:
        source (array): 3d binary array to convolve
        kernel (array): binary orinteger kernel to convolve
        points (array): list of points to convolve given by the flat array coordinates
        max_value (int): if result of convolution is smaller then this value return True otherwise False in the sink array
        processes (int): number of processors
    
  Returns:
        array: list of results of convolution at specified points
    
  Note:
        cython does not support bools -> use view on uint8 as numpy does
  """
  d = source.reshape(-1, order = 'A');
  if source.dtype == bool:
    d = d.view('uint8');
    
  npts = indices.shape[0];
  
  if sink is None:
    sink = np.zeros(npts, dtype = int);
  
  if sink.shape[0] != npts:
     raise RuntimeError('The sinkput has not the expected size of %d but %d' % (npts, sink.shape[0]));
  
  if sink.dtype == bool:
    o = sink.view('uint8');
  else:
    o = sink;
  
  if processes is None:
    processes = available_cpu_count();
  
  code.convolve_3d_find_smaller_than(d, search, indices, max_value, o, processes);
  
  return sink;


###############################################################################
### Tests
###############################################################################

def test():
  import numpy as np
  import ClearMap.ParallelProcessing.DataProcessing.ConvolvePointList as cpl
  
  from importlib import reload
  reload(cpl);
  reload(cpl.code);
  
  #source = np.random.rand(2000,1000,1000) > 0.5;
  source = np.random.rand(100,100,500) > 0.5;
  source[[0,-1],:,:] = 0;
  source[:,[0,-1],:] = 0;
  source[:,:,[0,-1]] = 0;
  pts = np.where(source);
  pts = np.array(pts, dtype = int).T;
  
  #np.save('source.npy', source);
  #np.save('points.npy', pts)
  
  from ClearMap.ImageProcessing.Topology.Topology3d import n6
  n6i = np.array(n6, dtype = int)
  
  import time;
  t0 = time.time();
  result = cpl.convolve_3d(source, n6i, pts, processes=24, check_border = True)
  t1 = time.time();
  print('%f secs' % ((t1-t0)));
  
  import scipy.ndimage
  t0 = time.time();
  good = scipy.ndimage.filters.convolve(np.array(source, dtype = float), np.array(n6, dtype = float), mode = 'constant', cval = 0)
  t1 = time.time();
  print('%f secs' % ((t1-t0)));
  
  x,y,z = pts.T
  if np.all(good[x,y,z].astype(result.dtype) == result):
    print('works')
  else:
    print('error!')
  
  
  ptsi = np.where(source.reshape(-1, order = 'A'))[0];
  t0 = time.time();
  result = cpl.convolve_3d_index(source, n6i, ptsi, processes=24)
  t1 = time.time();
  print('%f secs' % ((t1-t0)));
  
  x,y,z = pts.T
  if np.all(good[x,y,z].astype(result.dtype) == result):
    print('works')
  else:
    print('error!')
  
  ptsi = np.where(source.reshape(-1, order = 'A'))[0];
  t0 = time.time();
  resultc = cpl.convolve_3d_index_if_smaller_than(source, n6i, ptsi, 3, processes=24)
  t1 = time.time();
  print('%f secs' % ((t1-t0)));
  
  np.all(resultc == (result < 3))
  
  
  x,y,z = pts.T
  if np.all(good[x,y,z].astype(result.dtype) == result):
    print('works');
  else:
    print('error!');
  
  #import os
  #os.remove('source.npy');
  #os.remove('points.npy')
