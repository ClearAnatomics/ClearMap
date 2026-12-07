"""
workspace_asset
===============

On-disk asset model for ClearMap workspaces.

Concepts
--------

**Asset**
    A single logical file or folder that belongs to a processing pipeline step.
    Assets can be but are not limited to Sources.
    An :class:`Asset` knows its location on disk, its format, which pipeline it
    belongs to, and whether it currently exists.  It wraps the ClearMap IO layer
    so callers can do ``asset.read()``, ``asset.write(data)``, or
    ``asset.as_source()`` without caring about the underlying format.
    Assets also transparently implement:
    * awareness of the content type (e.g. nuclei, veins, arteries, cells, axons, ...) and hence the algorithms applicable.
    * awareness of the resource type (e.g. data, results, graphs, ...) and hence the sub folder to store the asset in.
    * Transparent compression and decompression
    * alternate extensions.
    * checksums
    * alternate file names (shortcuts)

**TypeSpec** (defined in :mod:`ClearMap.IO.assets_specs`)
    Describes a *kind* of asset independent of any channel — its resource type
    (``'raw'``, ``'processed'``, ``'results'``, …), allowed file extensions, the
    relevant pipelines, and optional sub-types (e.g. ``cells_raw``,
    ``cells_filtered``).  One ``TypeSpec`` instance is shared across all channels
    that have that step.

**ChannelSpec** (defined in :mod:`ClearMap.IO.assets_specs`)
    Describes a *channel* independent of any step — its name (e.g.
    ``'cfos'``), content type (``'nuclei'``, ``'autofluorescence'``, …), and
    ordinal index.  The content type determines which pipeline applies, via the
    mapping in :mod:`ClearMap.IO.assets_constants`.

**Asset type registry** (:data:`~ClearMap.IO.assets_constants.CHANNELS_ASSETS_TYPES_CONFIG`)
    The canonical dictionary that lists every known asset type (``'raw'``,
    ``'stitched'``, ``'cells'``, ``'density'``, …) together with its
    ``TypeSpec`` parameters.  :class:`~ClearMap.IO.workspace2.Workspace2`
    reads this dictionary at construction time and builds the full set of
    ``TypeSpec`` objects for the experiment.

**Resource type → folder mapping** (:data:`~ClearMap.IO.assets_constants.RESOURCE_TYPE_TO_FOLDER`)
    Controls where each resource type lives under the experiment root.
    ``'raw'`` and ``'elastix'`` default to the root directory; ``'results'``,
    ``'graphs'``, etc. go into sub-folders.  Advanced users can override this
    mapping per-workspace via
    :meth:`~ClearMap.IO.workspace2.Workspace2.sync_resource_type_to_folder`.

**AssetCollection**
    Groups all assets that belong to a single channel into one dict-like object.
    A :class:`~ClearMap.IO.workspace2.Workspace2` holds one
    :class:`AssetCollection` per channel (plus a global one keyed ``None`` for
    logs and other non-channel assets).

Asset sub-classes
-----------------
:class:`Asset.__new__` inspects the expression pattern and promotes the
instance to the most specific subclass automatically:

* :class:`TiledAsset` — expression contains ``<X…>`` and/or ``<Y…>`` tags
  (2-D tile grid, e.g. light-sheet mosaic acquisitions).
* :class:`StackedAsset` — expression contains only a ``<Z…>`` tag
  (single z-stack stored as individual planes).
* :class:`ExpressionAsset` — any other tagged expression (parent class of the
  two above; also used directly for non-spatial series).
* :class:`Asset` — plain file or folder, no expression tags.

Typical usage
-------------
Assets are normally obtained through the workspace, not constructed directly::

    ws = Workspace2('/path/to/experiment')
    raw  = ws.get('raw',      channel='cfos')
    stitched = ws.get('stitched', channel='cfos')

    if raw.is_tiled:
        print(raw.file_list[:5])      # list of matching files on disk
        print(raw.tile_grid_shape)    # e.g. {'X': 3, 'Y': 4}

    if stitched.exists:
        data = stitched.read()        # returns numpy array
    else:
        print(stitched.path)          # where it will be written

.. todo::
    * Add support for status (debug, ...) link workspace status to asset status
    * Add asset origin: chained list of parent assets (with the parametrised function to generate them)

.. done::
    * Add support for multiple extensions (glob ?)
    * Check for graphs and other data types
    * Handle identities elegantly
"""
__author__ = 'Charly Rousseau <charly.rousseau@icm-institute.org>'
__license__ = 'GPLv3 - GNU General Public License v3 (see LICENSE.txt)'
__webpage__ = 'https://idisco.info'
__download__ = 'https://github.com/ClearAnatomics/ClearMap'

import math
import os
import warnings
from copy import deepcopy
from functools import cached_property
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable, Any, Optional

import natsort
import numpy as np

from ClearMap.IO import source_geometry
from ClearMap.IO import conversion, dispatch, io_ops
from ClearMap.IO import FileUtils as file_utils
from ClearMap.IO.assets_constants import CONTENT_TYPE_TO_PIPELINE
from ClearMap.IO.assets_specs import TypeSpec, ChannelSpec, StateManager, ChannelId
from ClearMap.config.compound_keys import channel_file_name_token
from ClearMap.IO.source.backends import file_list_backend, registry
from ClearMap.Utils.tag_expression import Expression
from ClearMap.Utils.exceptions import ClearMapAssetError, AssetNotFoundError
from ClearMap.Utils.utilities import property_turned_method

EXISTS_IS_A_METHOD_SINCE_VERSION = '3.1.5'  # Asset.exists was a property before (see property_turned_method)


def expression_is_tiled(expression: Expression | str | None) -> bool:
    """
    Whether a raw data path expression describes tiles, i.e. has an X and/or a Y tag.

    Parameters
    ----------
    expression : Expression | str | None
        The path expression (e.g. ``'tiles/Ex_<Y,2>_<X,2>.tif'``).

    Returns
    -------
    bool

    Raises
    ------
    ValueError
        If ``expression`` is a string that is not a valid tag expression.
    """
    if not expression:
        return False
    if isinstance(expression, str):
        expression = Expression(expression)
    tags = {t.lower() for t in expression.tag_names()}
    return 'x' in tags or 'y' in tags


class Asset:
    """
    An asset is a file or a folder that is part of a workspace.

    Attributes
    ----------
    base_directory : str | Path
        The base directory of the asset. This is the root directory of the workspace.
    type_spec : TypeSpec
        The type specification of the asset. This contains all the information for a step in the pipeline
        regardless of the channel.
    channel_spec : ChannelSpec
        The channel specification of the asset. This contains all the information for a channel.
    expression : str or Expression
        An optional expression that can be used to generate the file name.
        If provided, it will override the default file name.
        If the expression contains x and/or y, the asset is considered tiled.
    sample_id : str
        An optional sample id that can be used to identify the sample.
        If provided, it will be added as a prefix to the file name.
    subdirectory : str
        An optional subdirectory to store the asset in.
        This would override the value computed from the resource type.
    version : int or str
        The version of the asset. If provided, it will be added as a suffix to the file name.
        If supplied as string, it should be convertible to an integer.
    _checksum : str
        The checksum of the asset. If not provided, it will be computed from the file.
    extensions_to_directories : dict
        A dictionary mapping extensions to directories. This is used to store assets with multiple extensions
        in different directories. The key is the extension and the value is the directory.
    """

    def __new__(cls, *args, **kwargs):  # Promote to the most specific subclass possible
        instance = super(Asset, cls).__new__(cls)
        instance.__init__(*args, **kwargs)
        if instance.is_tiled:
            instance = super(Asset, cls).__new__(TiledAsset)
            instance.__init__(*args, **kwargs)
        elif instance.is_stacked:
            instance = super(Asset, cls).__new__(StackedAsset)
            instance.__init__(*args, **kwargs)
        elif instance.is_expression:  # Default case for expression assets
            instance = super(Asset, cls).__new__(ExpressionAsset)
            instance.__init__(*args, **kwargs)
        return instance

    def __init__(self, base_directory,
                 type_spec: TypeSpec,
                 channel_spec: ChannelSpec,
                 expression: str | Expression | None = None,
                 sample_id: str = '',
                 subdirectory: Path | str = '',
                 version: int | str | None = None,
                 checksum: str = '',
                 status_manager: StateManager | None = None,
                 extensions_to_directories: dict | None = None):
        """
        An asset is a file or a folder that is part of a workspace.

        Arguments
        ---------
        base_directory : str | Path
            The base directory of the asset. This is the root directory of the workspace.
            If the type_spec, the expression, the subdirectory or extensions_to_directories define absolute paths,
            this is ignored.
        type_spec : TypeSpec
            The type specification of the asset. This contains all the information for a step in the pipeline
            regardless of the channel.
        channel_spec : ChannelSpec
            The channel specification of the asset. This contains all the information for a channel.
        expression : str or Expression, optional
            An optional expression that can be used to generate the file name.  # TODO: see if can use type_spec name
        sample_id : str
            An optional sample id that can be used to identify the sample.
            If provided, it will be added as a prefix to the file name.
        subdirectory : str
            An optional subdirectory to store the asset in. This would override the value computed from
            the resource type.
            .. warning:: The preferred way to store assets is to use the resource type.
        version : int or str, optional
            The version of the asset. If provided, it will be added as a suffix to the file name.
            If supplied as string, it should be convertible to an integer.
        checksum : str
            The checksum of the asset. If not provided, it will be computed from the file.
        extensions_to_directories : dict, optional
            A dictionary mapping extensions to directories. This is used to store assets with multiple extensions
            in different directories. The key is the extension and the value is the directory.
            .. warning:: This is mostly intended for the raw step of tiled assets.
        """
        if not isinstance(base_directory, (str, Path)):
            raise ValueError(f'base_directory must be a string or a path, got "{type(base_directory)}".')
        self.base_directory = Path(base_directory)  # REFACTOR: from reference to workspace or assetcollection

        self.sample_id = sample_id  # REFACTOR: from reference to workspace or assetcollection
        self.type_spec = type_spec
        self.channel_spec = channel_spec
        self.subdirectory = Path(subdirectory) if subdirectory else None
        self.expression = expression

        self.version = int(version) if isinstance(version, str) else version  # (e.g. 1, 2, ...)
        self._checksum = checksum
        self.extensions_to_directories = extensions_to_directories or {}
        self.status_manager = status_manager
        self.use_sub_dir = False  # Modified on first probe
        # TODO: add list of parent assets with the parametrised function to generate them

    def __str__(self):
        return str(self.path)

    def __repr__(self):
        header = getattr(self, 'header', '{} {}')
        hdr_str = header.format(self.type_spec.resource_type, self.type_spec.name)
        if self.exists():
            if self.is_folder:
                return f'{hdr_str}: directory\n'
            elif self.is_expression:
                return f'{hdr_str}: {self.format_expression()}\n'
            else:  # regular file(s)
                paths_str = '\n'.join([f'{" "*(len(hdr_str) + 2)}{p}' for p in self.all_existing_paths()])
                return f'{hdr_str}: {paths_str}\n'
        else:
            return f'{hdr_str}: no file\n'

    def __fspath__(self):  # pathlike interface
        return str(self.path)

    @property
    def expression(self):
        return self._expression or (self.type_spec.basename if self.type_spec.is_expression() else None)

    @expression.setter
    def expression(self, value):
        if isinstance(value, str):
            value = Expression(value)
        self._expression = value

    @property
    def status(self):
        status = self.status_manager.status if self.status_manager else None
        if status is True:
            status = 'debug'  # Must be a string to build the path
        return status

    def variant(self, sample_id=None, extension=None, version=None, expression=None, sub_type=None):
        """
        Returns a variant of the asset with the given sample_id, extension and version.

        Parameters
        ----------
        sample_id: str
            The sample id to use.
        extension: str
            The extension to use.
        version: int
            The version to use.
        expression: str or Expression or None
            An optional expression to use instead of the default file name.
        sub_type: str or TypeSpec
            The sub type of the asset. This is used to create a variant of the asset with
             a different type specification.
            If a string, the name of a sub type of this asset's type. It need not be declared
            (dynamic sub types, e.g. ``counts_weighted_<weights_column>``), but the type must have sub types.
            If a TypeSpec, it will be used as the type specification for the variant.

        Returns
        -------
        Asset
            The variant of the asset.
        """
        if expression is not None:
            if extension:
                if isinstance(expression, Expression):
                    expression = expression.string()
                expression = Expression(f'{expression}{extension}')
            if not isinstance(expression, Expression):
                expression = Expression(expression)
        else:
            if extension:
                expression = Expression(str(self.with_extension(extension))) if self.is_expression else None
            else:
                expression = self.expression
        if sub_type:
            if isinstance(sub_type, str):
                if not self.type_spec.sub_types:
                    raise ValueError(f'sub_type "{sub_type}" requested but type "{self.type_spec.name}" '
                                     f'has no sub_types.')
                # Dynamic sub-types (e.g. counts_weighted_<weights_column>) are derived from the parent type
                # exactly like the declared ones (see workspace2._build_asset_types)
                type_spec = self.type_spec.get_sub_type(sub_type)
            elif isinstance(sub_type, TypeSpec):
                type_spec = sub_type
            else:
                raise ValueError(f'sub_type must be a string or a TypeSpec, got "{type(sub_type)}".')
        else:
            type_spec = self.type_spec
        type_spec = deepcopy(type_spec)  # (Sub-)type specs are shared: the variant changes its own copy
        if not self.is_expression and extension:
            type_spec.extensions = list(dict.fromkeys([extension] + type_spec.extensions))
        # WARNING: long list, should use keyword arguments
        return Asset(self.base_directory, type_spec, self.channel_spec, expression,
                     sample_id or self.sample_id, self.subdirectory, version or self.version,
                     self._checksum, self.status_manager, self.extensions_to_directories)

    @property
    def name_parts(self):
        return self._name_parts_for(self.channel_spec.name if self.channel_spec else None)

    def _name_parts_for(self, channel: ChannelId | None, with_status: bool = True):
        if self.type_spec.is_expression() or self.type_spec.fixed_file_name:
            return [self.type_spec.basename]
        parts = (self.status if with_status else None, self.sample_id, channel,
                 self.type_spec.name)  # WARNING: if only basename, no asset_sub_type
        return [part for part in parts if part]

    @property
    def base_name(self):  # TODO: private ?
        """
        The base name of the asset. This is the name of the file without the extension.
        This is essentially the concatenation of the specified name parts.

        Returns
        -------
        str
            The base name of the asset.
        """
        return self.base_name_for(self.channel_spec.name if self.channel_spec else None)

    def base_name_for(self, channel: ChannelId | None, with_status: bool = True) -> str:
        """
        The base name this asset would have for another channel (e.g. when its channel is renamed),
        everything else being equal.

        Parameters
        ----------
        channel : ChannelId | None
            The channel (a tuple for a compound channel) to name the asset after.
        with_status : bool
            Whether to start the name with the status of the workspace (e.g. ``debug``), if it has one.

        Returns
        -------
        str
            The base name of the asset, see :attr:`base_name`.
        """
        if isinstance(self.type_spec.basename, str) and self.type_spec.basename.startswith('/'):  # If absolute path, use basename
            name = self.type_spec.basename
        elif isinstance(self.type_spec.basename, Expression):
            if any(tag.ttype == 'S' for tag in self.type_spec.basename.tags):
                raise ClearMapAssetError(f'Expression {self.type_spec.basename} cannot contain S tags. '
                                         f'Found {[tag.name for tag in self.type_spec.basename.tags if tag.ttype == "S"]}'
                                         f'Expression should be parameterized first.')
            else:
                name = self.type_spec.basename.string()
        elif self.type_spec.name == 'raw':  # Use literal for raw because it does not follow ClearMap normalization
            name = self.expression.string()
        else:  # Otherwise, build the name
            name = ''
            for part in self._name_parts_for(channel, with_status):
                if isinstance(part, (list, tuple)):  # channel could be a tuple for compound assets
                    part = channel_file_name_token(part)
                if Expression(part).tags:
                    part = Expression(part)  # FIXME: substitute None width tags
                    values = {}
                    for tag in part.tag_names():
                        if hasattr(self, tag):
                            values[tag] = getattr(self, tag)
                    part = part.string(values=values)
                name += f'{part}_'
            if self.version is not None:
                name += f'v{self.version}_'
            name = name[:-1]  # Remove trailing _

        for ext in self.type_spec.extensions:  # Strip extension if present
            if name.endswith(ext):
                name = name[:-len(ext)]
                break

        return name

    @property
    def existing_extension(self):
        """
        Returns the first existing extension from the list of extensions.

        Returns
        -------
        str | None
            The first existing extension from the list of extensions.
            None if not found on disk.
        """
        # WARNING: do not use path here as it would be circular
        if self.is_folder:
            return None
        # Use tmp_path with an extension to allow with_suffix
        tmp_path = Path(f'{self.base_name}{self.type_spec.default_extension}')
        if not self.base_name.startswith('/'):
            tmp_path = self.directory / tmp_path
        existing_extension = file_utils.find_existing_extension(tmp_path, self.type_spec.extensions)
        return existing_extension

    @property
    def best_extension(self):
        """
        Returns the best extension for the asset.
        If the asset exists on disk with any known extension,
        it returns the first found extension in the order specified in the list of extensions.
        Otherwise, it returns the default extension.

        Returns
        -------
        str
            The best extension for the asset.
        """
        if self.is_expression:  # WARNING: do not use path here as it would be circular. Maybe better option
            return self.type_spec.default_extension
        else:
            return self.existing_extension or self.type_spec.default_extension

    @property
    def directory(self):
        sub_dir = Path(self.type_spec.directory)
        if sub_dir.is_absolute():
            return sub_dir
        else:
            if self.use_sub_dir:
                return self.base_directory / sub_dir
            else:
                base_name = self.base_name + self.type_spec.default_extension  # default_extension to avoid recursion
                if (self.base_directory / base_name).exists():  # compatibility with 3.0.0
                    return self.base_directory
                else:
                    self.use_sub_dir = True
                    return self.base_directory / sub_dir

    @property
    def file_name(self):
        if self.is_expression:
            f_name = self.expression.string()
            for ext in self.type_spec.extensions:
                if f_name.endswith(ext):
                    return f_name
            else:
                return f_name + self.best_extension
        else:
            return self.base_name + self.best_extension

    @property
    def path(self) -> Path:
        """
        Returns the path of the asset with the best extension (whether it exists or not).

        Returns
        -------
        pathlib.Path
            The path with the best extension.
        """
        file_name = self.file_name  # minimize dynamic calls
        if str(file_name).startswith('/'):
            return Path(file_name)
        else:
            return self.directory / file_name

    def available_sub_types(self) -> list[str]:
        """
        The sub-types of this asset that exist on disk.

        Sub-types can be dynamic (e.g. ``counts_weighted_<weights_column>`` for ``density``), so they are not
        necessarily registered in the type spec: the files are the source of truth.

        Returns
        -------
        list[str]
            The sorted sub-type names (e.g. ``['counts', 'counts_wcrust', 'intensities']``).
        """
        prefix = f'{self.base_name}_'
        sub_types = set()
        for ext in self.type_spec.extensions:
            for path in self.directory.glob(f'{prefix}*{ext}'):
                sub_type = path.name[len(prefix):-len(ext)]
                if sub_type:  # '*' can match nothing: '<prefix>.tif' is not a sub-type
                    sub_types.add(sub_type)
        return sorted(sub_types)

    @property
    def existing_path(self):
        """
        Returns the path of the asset with the first existing extension.

        Returns
        -------
        pathlib.Path
            The path with the first existing extension.
            If missing, try to decompress the asset.
            If nothing is found, raise a FileNotFound error.
        """
        path = None
        if not self.exists() and not self.is_expression:
            if self.compressed_path.exists():
                self.decompress()
            else:
                sample_id = self.sample_id
                try:
                    self.sample_id = ''
                    if self.exists():
                        path = self.path
                        warnings.warn(f'Asset "{self.type_spec.name}" exists but without the sample id.')
                finally:
                    self.sample_id = sample_id
                if not path:
                    raise AssetNotFoundError(f'Asset "{self.type_spec.name}" does not exist. '
                                             f'Search location: "{self.path}"')
        else:
            path = self.path
        return path

    def all_existing_paths(self, sort=False):
        """
        Returns all existing paths of the asset.

        Parameters
        ----------
        sort : bool
            Whether to sort the paths.

        Returns
        -------
        list of pathlib.Path
            The paths with the first existing extension.
            If missing, try to decompress the asset.
            If nothing is found, raise a FileNotFound error.
        """
        paths = []
        for ext in self.type_spec.extensions:
            path = self.with_extension(ext)
            expression = Expression(path)
            if expression.n_tags():
                paths.extend(expression.glob(sort=sort))
            if path.exists():
                paths.append(path)
        if sort:
            paths = natsort.natsorted(paths)
        return [Path(p) for p in paths]  # Ensure we don't have a mix of strings and paths

    # FIXME: path_with_extension (not variant)
    def with_extension(self, extension):  # TODO: make explicit whether existing or not
        """
        Returns the path of the asset overwriting the default extension.

        Parameters
        ----------
        extension: str
            The extension to use.

        Returns
        -------
        pathlib.Path
            The path with the given extension whether it exists or not.
        """
        if not self.type_spec.extensions:
            raise ValueError(f'Asset {self.type_spec} has no extensions. It should be a directory.')
        if self.extensions_to_directories:
            path = Path(self.extensions_to_directories[extension]) / self.file_name.withext(extension)
            return path.with_suffix(extension)
        else:
            return self.path.with_suffix(extension)  # TODO: check if this works for expressions

    @property_turned_method(since=EXISTS_IS_A_METHOD_SINCE_VERSION)
    def exists(self):
        """
        Returns whether the asset exists on disk.

        Returns
        -------
        bool
            True if the asset exists, False otherwise.
        """
        return bool(file_utils.find_existing_extension(self.path, self.type_spec.extensions))

    def delete(self, missing_ok=False):
        if missing_ok and not self.exists():
            return
        os.remove(self.existing_path)

    @property
    def is_expression(self):
        return self.expression and self.expression.n_tags() > 0

    @property
    def is_tiled(self):
        return expression_is_tiled(self.expression)

    @property
    def is_stacked(self):
        if not self.is_expression:
            return False
        tags = [t.lower() for t in self.expression.tag_names()]
        return len(tags) == 1 and tags[0] == 'z'

    @property
    def is_regular_file(self):
        return not self.is_folder and not self.is_expression

    @property
    def is_folder(self):
        return self.type_spec.is_folder

    @property
    def is_existing_source(self):  # FIXME: could exist compressed
        """
        Returns whether the asset is a source and exists on disk.

        .. warning:: This is not for e.g. tables.

        Returns
        -------
        bool
        """
        return self.exists() and registry.supports_extension(self.existing_extension)

    @property
    def checksum(self):
        """
        Returns the checksum of the asset. This is computed if not already done.

        Returns
        -------
        str
            The checksum of the asset.
        """
        if not self._checksum:
            self._checksum = file_utils.checksum(self.existing_path, self.type_spec.checksum_algorithm)
        return self._checksum

    @property
    def size(self):
        return self.path.stat().st_size

    def open_ro(self, *args, **kwargs):
        return io_ops.open_ro(self.existing_path, *args, **kwargs)

    @property
    def data_model(self):
        """The data model of the backend handling this asset's file: 'array', 'table' or 'graph'."""
        return dispatch.location_to_backend(self.path).source_class.data_model

    def read(self, *args, **kwargs):
        return io_ops.read(self.existing_path, *args, **kwargs)

    def edit(self, *args, **kwargs):
        if self.data_model == 'graph':
            # Graphs have no edit mode (they are written whole). Kept for compatibility:
            # return the loaded graph; the caller saves it with asset.write(graph). or graph.save()
            return self.read(*args, **kwargs)
        return io_ops.edit(self.existing_path, *args, **kwargs)

    def write(self, data, *args, **kwargs):
        io_ops.write(self.path, data, *args, **kwargs)

    def create(self, *args, **kwargs):
        io_ops.create(self.path, *args, **kwargs)

    def as_source(self, slicing=None, *args, **kwargs):  # FIXME: delegate to ``edit``
        return dispatch.as_source(self.existing_path, slicing=slicing, *args, **kwargs)

    def shape(self):
        if not self.is_expression:
            return source_geometry.shape(self.existing_path)

    def dtype(self):
        if self.is_existing_source and not self.is_expression:
            return source_geometry.dtype(self.existing_path)

    def convert(self, new_extension, processes=None, verbose=False, **kwargs):
        if self.is_existing_source:
            if not new_extension.startswith('.'):
                warnings.warn(f'New extension "{new_extension}" should start with a dot. Adding it automatically.')
                new_extension = f'.{new_extension}'
            conversion.convert(self.existing_path, self.with_extension(new_extension),
                               processes=processes, verbose=verbose, **kwargs)

    def compress(self, algorithm=None):
        algorithm = algorithm or self.type_spec.compression_algorithms[0]
        file_utils.compress(self.existing_path, algorithm)

    def decompress(self, check=True):
        return file_utils.uncompress(self.compressed_path, check=check)

    @property
    def compressed_path(self):
        """
        Returns the path of the compressed asset.

        .. warning:: The compression extension is added to the original extension.

        Returns
        -------
        pathlib.Path
        """
        return self.with_extension(f'{self.path.suffix}.{self.type_spec.compression_algorithms[0]}')

    @property
    def pipeline(self):
        pipeline = CONTENT_TYPE_TO_PIPELINE.get(self.channel_spec.content_type)
        if pipeline is None:
            raise ValueError(f'Unknown data content type {self.channel_spec.content_type}. '
                             f'Cannot determine pipeline')
        return pipeline

    def plot(self, **kwargs):
        from ClearMap.Visualization.Qt import Plot3d as q_plot_3d
        if self.is_existing_source:
            q_plot_3d.plot(self.existing_path, **kwargs)
        else:
            raise ValueError(f'Asset {self} is not a source. Cannot plot it.')

    def create_debug(self, slicing, status=None):
        if status is None:
            status = self.status_manager.status if self.status_manager.status is not None else 'debug'
        self.status_manager.status = False
        source = self.open_ro()
        self.status_manager.status = status
        return self.write(np.asarray(source[slicing], order='F'))

    def all_sub_types(self):
        """
        Returns all sub types of the asset.

        Returns
        -------
        list of str
            The sub types of the asset.
        """
        all_assets = [self] + [self.variant(sub_type=sub_type) for sub_type in self.type_spec.sub_types]
        return all_assets


@runtime_checkable  # Allow isinstance checks
class ExpressionDataset(Protocol):
    """
    Static contract for all expression-based / composite assets.

    Implementations must provide:
      - file_list   : list of files participating in the dataset
      - n_present   : count of existing files
      - n_expected  : count of files that *should* exist logically
      - is_complete : all expected files are present
      - exists      : same semantics as is_complete for composites
    """

    @property
    def file_list(self) -> Sequence[Path]: ...
    @property
    def n_files_present(self) -> int: ...
    @property
    def n_files_expected(self) -> Optional[int]: ...
    @property
    def is_complete(self) -> bool: ...
    def exists(self) -> bool: ...

    # Back-compat / convenience aliases
    @property  # alias for n_files_expected
    def n_tiles(self) -> int: ...


class ExpressionAsset(Asset, ExpressionDataset):
    """
    An asset that is composed of a list of files
    (e.g. tiled or stacked).
    """

    @property
    def is_parametrized(self):
        return not any([tag.ttype == 'S' for tag in self.expression.tags])

    def specify(self, values, extension=None):
        """
        Returns a new asset after specifying the values of the expression.

        Parameters
        ----------
        values : dict
            The values to specify.

        Example
        -------
        # >>> print(asset.type_spec.base_name)
        # '<moving_channel,S>_to_<fixed_channel,S>/result.<N,1>'
        # >>> parametrized_asset = asset.specify({'moving_channel': 'cfos', 'fixed_channel': 'autofluorescence'})
        # >>> print(parametrized_asset.type_spec.base_name)
        # 'cfos_to_autofluorescence/result.<N,1>'

        Returns
        -------
        Asset
            The specified asset.
        """
        expression = Expression(self.expression.string(values))
        extension = extension or self.best_extension
        if not expression.string().endswith(extension):
            expression = Expression(f'{expression.string()}{extension}')

        if any([tag.ttype == 'S' for tag in expression.tags]):
            raise ClearMapAssetError(f'Parametrised Expression {expression} should not contain S tags,'
                                     f' found {[tag.name for tag in expression.tags if tag.ttype == "S"]}')

        type_spec = deepcopy(self.type_spec)
        type_spec.basename = expression

        return Asset(self.base_directory, type_spec, self.channel_spec, expression, self.sample_id,
                     self.subdirectory, self.version, self._checksum, self.status_manager,
                     self.extensions_to_directories)

    @property
    def base_name(self):
        return Path(self.expression.string()).stem

    def delete(self, missing_ok=False):
        if missing_ok and not self.exists():
            return
        for f in self.file_list:
            os.remove(f)

    @property
    def file_list(self) -> list[str]:
        """
        The files that match the expression, listed on disk at each call (tiles can be added or deleted at any time).

        Returns
        -------
        list(str)
            The files, sorted naturally.
        """
        return file_list_backend.file_list(self.path)  # We need path to have the folder
    
    @property
    def existing_extension(self):
        return file_utils.find_existing_extension(self.file_list[0],
                                                  self.type_spec.extensions)

    @property_turned_method(since=EXISTS_IS_A_METHOD_SINCE_VERSION)
    def exists(self):
        """
        Whether all tiles exist on disk.

        Returns
        -------
        bool
            True if all tiles exist, False otherwise.
        """
        return self.is_complete

    @property
    def is_complete(self) -> bool:  # TODO: try with all known extensions
        """
        Whether all tiles exist on disk

        Returns
        -------
        bool
            True if all tiles exist, False otherwise.
        """
        files = self.file_list  # One listing answers the whole question
        if not files:
            warnings.warn(f'No tiles found for channel {self.base_name} with expression {self.expression}')
            return False

        expected = self._n_files_expected(files)
        if expected is None: # Cannot infer expectation -> dataset cannot be considered complete
            return False

        return len(files) == expected

    @property
    def n_files_present(self) -> int:
        return len(self.file_list)

    @property
    def int_tag_names(self) -> list[str]:
        """
        Names of integer-valued tags in this expression, in tag order.
        """
        names: list[str] = []
        for i, t in enumerate(self.expression.tags):
            if t.dtype() is int:
                names.append(t.label(i))
        return names

    @property
    def file_tag_values(self) -> list[dict[str, Any]]:
        """One {tag_name: value} dict per file of file_list (same order): the values of the tags of its name"""
        return self._tag_values(self.file_list)

    def _tag_values(self, files) -> list[dict[str, Any]]:
        return [self.expression.values(f) for f in files]

    @property
    def tag_ranges(self) -> dict[str, range]:
        """The range of the values of each integer tag over the files, as in their names (none without files)"""
        return self._tag_ranges(self.file_list)

    def _tag_ranges(self, files) -> dict[str, range]:
        file_tag_values = self._tag_values(files)
        if not file_tag_values:
            return {}
        return {name: range(min(tag_values[name] for tag_values in file_tag_values),
                            max(tag_values[name] for tag_values in file_tag_values) + 1)
                for name in self.int_tag_names}

    @property
    def n_files_expected(self) -> Optional[int]:
        return self._n_files_expected(self.file_list)

    def _n_files_expected(self, files) -> Optional[int]:
        """
                Theoretical number of files implied by the integer tag ranges
                of the expression.

                We use the expression to parse tag values from all existing
                filenames and infer a contiguous range per integer tag:

                    range(tag) = [min(value), max(value)]   (inclusive)

                Then:

                    n_files_expected = Π_tag (max - min + 1)

                If there are no files at all, we return 0 because the expression
                itself (tag widths) does not encode finite bounds; without any
                samples, we cannot infer how many files *ought* to exist.
                """
        if not files:
            return None

        ranges = self._tag_ranges(files)
        if not ranges:  # We cannot infer any ranges so we assume complete
            return len(files)
        return math.prod(len(tag_range) for tag_range in ranges.values())

    @property
    def tile_shape(self):
        """
        The shape of single tiles.

        Returns
        -------
        tuple(int)
            The shape of the tiles.
        """
        return source_geometry.shape(self.file_list[0])

    @property
    def tag_names(self):
        """
        The tag names of the tiles.

        Returns
        -------
        list(str)
            The tag names of the tiles.
        """
        return self.expression.tag_names()

    @property
    def size(self):
        total_size = 0
        for f in self.file_list:
            total_size += Path(f).stat().st_size
        return total_size

    def read(self, *args, **kwargs):
        raise NotImplementedError('Cannot read a tiled asset. This needs to be implemented in the FileList module')

    def write(self, data, *args, **kwargs):
        raise NotImplementedError('Cannot write a tiled asset. This needs to be implemented in the FileList module')

    def create(self, *args, **kwargs):
        raise NotImplementedError('Cannot create a tiled asset. This needs to be implemented in the FileList module')

    def shape(self):
        if self.is_tiled:
            raise ValueError(f'Asset {self} is tiled. Cannot determine shape without stitching.')
        else:
            files = self.file_list
            tile_shape = source_geometry.shape(files[0])
            return len(files), tile_shape[0], tile_shape[1]

    def convert(self, new_extension, processes=None, verbose=False, **kwargs):
        if self.is_existing_source:
            conversion.convert_files(self.file_list, extension=new_extension,
                                     processes=processes, verbose=verbose, verify=True, **kwargs)

    def format_expression(self):
        """
        Format the expression for display.

        The output is a string with the tag names and values of the expression.
        Of the type:
        [    data] raw           : Raw/raw_<X,2>_<Y,2>.npy {4 files, ('X', 'Y'): (0, 0) -> (1, 1)}

        Returns
        -------
        str
            The formatted expression.
        """
        # find all existing expressions using self.extensions_to_directories
        header = getattr(self, 'header', '{} {}')
        hdr_str = header.format(self.type_spec.resource_type, self.type_spec.name)
        files = self.file_list
        ranges = self._tag_ranges(files)
        tag_names = ', '.join(ranges)
        tile_lower = tuple(tag_range.start for tag_range in ranges.values())
        tile_upper = tuple(tag_range[-1] for tag_range in ranges.values())
        pattern_line = (f'{hdr_str}: {self.expression.string()} {{{len(files)} files,'
                        f' {tag_names}: {tile_lower} -> {tile_upper}}}')
        if self.extensions_to_directories:
            for ext, directory in self.extensions_to_directories.items():
                tmp_expression = Expression(Path(self.expression).with_suffix(ext))
                tmp_asset = Asset(directory, self.type_spec, self.channel_spec,
                                  tmp_expression, self.sample_id, self.subdirectory, self.version,
                                  self._checksum, self.status_manager)
                tmp_output = tmp_asset.format_expression()
                tmp_output = tmp_output.split(':')[1].strip()  # strip the header from tmp_asset output
                pattern_line += f' {tmp_output}'
        return pattern_line


class StackedAsset(ExpressionAsset):
    # TODO: check if we should reimplement tile_shape to z, *tile[0].shape

    @cached_property
    def stack_tag(self):
        """
        The single integer tag driving the stack (currently, only z is supported).
        """
        int_tags = [t for t in self.expression.tags if t.dtype() is int and t.name is not None]
        if len(int_tags) != 1:
            raise ClearMapAssetError(f'StackedAsset expected exactly one integer tag; '
                                     f'got {int_tags} for {self.expression}')
        return int_tags[0]

    @property
    def stack_indices(self) -> np.ndarray:
        """
        Values of the stack axis for each file.
        """
        return self._stack_indices(self.file_list)

    def _stack_indices(self, files) -> np.ndarray:
        vals = []
        name = self.stack_tag.name
        for f in files:
            v = self.expression.values(f)
            vals.append(v[name])
        if not vals:
            return np.empty((0,), dtype=int)
        return np.asarray(vals, dtype=int)

    def _n_files_expected(self, files) -> Optional[int]:
        """
        Theoretical number of slices for a contiguous 1D stack.
        """
        if not files:  # FIXME: why
            return None
        idx = self._stack_indices(files)
        lo, hi = idx.min(), idx.max()
        return int(hi - lo + 1)


class TiledAsset(ExpressionAsset):
    @property
    def tile_grid_tag_names(self) -> list[str]:
        """The names of the integer X and Y tags: the ones of the grid of tiles (not Z, time, channel...)"""
        names: list[str] = []
        for i, t in enumerate(self.expression.tags):
            if t.dtype() is int and t.name is not None:
                if t.name.lower() in ("x", "y"):
                    names.append(t.label(i))
        return names

    def _n_files_expected(self, files) -> Optional[int]:
        """
        The number of tiles.

        Returns
        -------
        int
            The number of tiles.
        """
        if not files:
            return None
        return math.prod(len(axis_range) for axis_range in self._tile_grid_ranges(files).values())

    @property
    def tile_grid_ranges(self) -> dict[str, range]:
        """The range of the X and Y tag values of the files, as in their names (just 0 along an axis without tag)"""
        return self._tile_grid_ranges(self.file_list)

    def _tile_grid_ranges(self, files) -> dict[str, range]:
        if not files:
            raise ValueError(f'No tiles found for asset {self} with expression {self.expression}')
        ranges = self._tag_ranges(files)
        return {axis: ranges.get(axis, range(1)) for axis in 'XY'}

    @property
    def tile_grid_indices(self) -> list[dict[str, int]]:
        """One {'X': column, 'Y': row} dict per file of file_list (same order), counted from the start of the ranges"""
        files = self.file_list
        ranges = self._tile_grid_ranges(files)
        return [{axis: tag_values.get(axis, 0) - ranges[axis].start for axis in 'XY'}
                for tag_values in self._tag_values(files)]

    @property
    def tile_grid_shape(self) -> dict[str, int]:
        """The {'X': n_columns, 'Y': n_rows} of the grid of tiles"""
        return {axis: len(axis_range) for axis, axis_range in self.tile_grid_ranges.items()}


class AssetCollection:  # FIXME: fix how assets are retrieved
    """
    A collection of assets. This groups assets from a given sample that share the same channel
    (and therefore the same data content type).

    Attributes
    ----------
    base_directory: str | List[str]
        The base directory of the workspace.
    sample_id: str
        The sample id (e.g. the name of the sample, unique for an experiment).
    channel_spec: ChannelSpec
        The channel specification of the assets in the collection.
    """
    def __init__(self, base_directory, sample_id, channel_spec=None):
        """
        Initializes the asset collection.

        Parameters
        ----------
        base_directory: str
            The base directory of the workspace.
        sample_id: str
            The sample id (e.g. the name of the sample, unique for an experiment).
        channel_spec: ChannelSpec or dict, optional
            The channel specification of the assets in the collection.
            If dict, it should have the keys 'channel_name' and 'content_type'.
        """
        self._base_directory = base_directory
        self._sample_id = None
        self.sample_id = sample_id
        if isinstance(channel_spec, dict):
            channel_spec = ChannelSpec(**channel_spec)
        self.channel_spec = channel_spec
        self.assets = {}

    @property
    def base_directory(self) -> str:
        return self._base_directory

    @base_directory.setter
    def base_directory(self, value: str | Path):
        new = str(value)
        if self._base_directory != new:  # Update and propagate if different
            self._base_directory = new
            for asset in self.assets.values():
                asset.base_directory = Path(new)

    @property
    def sample_id(self):
        return self._sample_id

    @sample_id.setter
    def sample_id(self, value):
        # if not isinstance(value, str):
        #     raise ClearMapAssetError(f'sample_id must be a string. Got "{type(value)}" instead.')
        if self._sample_id is not None and self._sample_id != value:
            for asset in self.assets.values():
                asset.sample_id = value

        self._sample_id = value

    def __getitem__(self, item):
        try:
            return self.assets[item]
        except KeyError:
            raise KeyError(f'Asset "{item}" not found in collection with "{self.sample_id=}"'
                           f'{self.base_directory=}, {self.channel_spec=}')

    def get(self, item: str, default=None):
        try:
            return self.assets[item]
        except KeyError:
            return default

    def __setitem__(self, key, value):
        if not isinstance(value, Asset):
            raise ClearMapAssetError(f'Value must be an Asset. Got "{type(value)}" instead.')
        self.assets[key] = value

    def __contains__(self, item):
        return item in self.assets

    def __iter__(self):
        return iter(self.assets)

    def keys(self):
        return self.assets.keys()

    def values(self):
        return self.assets.values()

    def items(self):
        return self.assets.items()

    def update(self, assets):
        """
        Updates the collection with the given assets.

        Parameters
        ----------
        assets: iterable or dict of Asset or dict
        """
        if all([isinstance(asset, Asset) for asset in assets]):
            assets = {asset.name: asset for asset in assets}
        elif all([isinstance(asset, dict) for asset in assets.values()]):
            assets = {asset['name']: Asset(**asset) for asset in assets}
        elif all([isinstance(asset, Asset) for asset in assets.values()]):
            pass
        self.assets.update(assets)  # TODO: check if **assets

    def add_asset(self, type_spec: TypeSpec | None = None,
                  asset: Asset | None = None,
                  status_manager: StateManager | None = None,
                  **kwargs):  # FIXME: check what happens if asset exists in other form
        """
        Adds an asset to the collection.

        Parameters
        ----------
        type_spec : TypeSpec
            The type specification of the asset.
        asset : Asset
            The asset to add.
        status_manager : StateManager
            The status manager for the asset.
        kwargs : dict
            Additional parameters to pass to the Asset constructor.


        Raises
        ------
        ClearMapAssetError :
        """
        if type_spec and asset is None:
            asset = Asset(self.base_directory, type_spec,
                          channel_spec=self.channel_spec,
                          sample_id=self.sample_id,
                          status_manager=status_manager,
                          **kwargs)
        else:
            if asset is None:
                raise ClearMapAssetError('Either type_spec or asset must be provided.')
            else:
                if not isinstance(asset, Asset):
                    raise ClearMapAssetError(f'Asset must be an Asset. Got "{type(asset)}" instead.')
                # if asset.base_directory != self.base_directory:   # This could be a warning as it may be intended
                #     raise ClearMapAssetError(f'Asset base directory "{asset.base_directory}" '
                #                              f'does not match collection base directory "{self.base_directory}"')
                if asset.sample_id != self.sample_id:
                    raise ClearMapAssetError(f'Asset sample_id "{asset.sample_id}" '
                                             f'does not match collection sample_id "{self.sample_id}"')
                if asset.channel_spec != self.channel_spec:
                    raise ClearMapAssetError(f'Asset channel "{asset.channel_spec}" '
                                             f'does not match collection channel "{self.channel_spec}"')
        self.assets[asset.type_spec.name] = asset
        if asset.type_spec.sub_types:  # REFACTOR: this is ugly and should be dynamic from the asset
            for sub_type_name, sub_type in asset.type_spec.sub_types.items():  # Create subtypes
                asset_sub_type = Asset(asset.directory, sub_type, asset.channel_spec,
                                       expression=asset.expression, sample_id=self.sample_id,
                                       status_manager=asset.status_manager)
                self.assets[f'{asset.type_spec.name}_{sub_type_name}'] = asset_sub_type
