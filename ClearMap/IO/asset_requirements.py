"""
The assets (files of the workspace) a processing step needs before it runs: RequiredAsset describes one,
``requires_assets`` refuses to run the step if one is missing, before it starts, saying which step makes it.
"""
import functools
import inspect

from ClearMap.Utils.exceptions import AssetNotFoundError, ClearMapValueError

ADVICE_FOR_MISSING_ASSET_TYPE = {
    'stitched': 'Run the stitching, or "Convert to ClearMap format" for a channel which is not tiled. A tuning run '
                'needs the tuning subset: create it first. The results already computed do not need this image.',
    'cells': 'Run the cell detection, then the cell filtering.',
    'density': 'Run the voxelization.',
}


class RequiredAsset:
    """
    An asset (file of the workspace) a step needs. Its channel comes from exactly one of channel_argument,
    channel_attribute or global_asset.

    Parameters
    ----------
    asset_type : str
        The type of the asset (e.g. ``'cells'``, ``'stitched'``).
    asset_sub_type : str, optional
        The sub-type of the asset (e.g. ``'filtered'``).
    extension : str, optional
        The extension of the file, if the asset type has several.
    channel_argument : str, optional
        The argument of the step which gives the channel (e.g. ``'channel'``, ``'channel_a'``).
    channel_attribute : str, optional
        The attribute of the orchestrator which gives the channel (e.g. ``'channel'``, ``'arteries_channel'``).
    global_asset : bool
        Whether the asset belongs to no channel: a global asset of the workspace (e.g. ``'info'``, the log).
    skip_without_channel : bool
        Whether the step does not need the asset when the argument or attribute gives no channel
        (e.g. no arteries channel).
    """
    def __init__(self, asset_type, *, asset_sub_type=None, extension=None,
                 channel_argument=None, channel_attribute=None, global_asset=False, skip_without_channel=False):
        n_channel_sources = sum([channel_argument is not None, channel_attribute is not None, global_asset])
        if n_channel_sources != 1:
            raise ClearMapValueError(f'A required {asset_type} asset takes its channel from exactly one of '
                                     f'channel_argument, channel_attribute or global_asset=True, got '
                                     f'{channel_argument=}, {channel_attribute=}, {global_asset=}')
        self.asset_type = asset_type
        self.asset_sub_type = asset_sub_type
        self.extension = extension
        self.channel_argument = channel_argument
        self.channel_attribute = channel_attribute
        self.global_asset = global_asset
        self.skip_without_channel = skip_without_channel


def requires_assets(required_assets):
    """
    Decorator of a method of an orchestrator: before the method runs, check that each required asset exists
    (all its files, for a tiled asset), in the current status of the workspace (e.g. debug) and for its sample id.

    Parameters
    ----------
    required_assets : list[RequiredAsset]

    Raises
    ------
    ClearMapValueError
        When decorating, if a channel_argument is not an argument of the step.
    AssetNotFoundError
        When the step is called, naming the asset, its channel, the step which needs it and the one which makes it.
    """
    def decorator(func):
        signature = inspect.signature(func)
        for required in required_assets:
            if required.channel_argument is not None and required.channel_argument not in signature.parameters:
                raise ClearMapValueError(f'{func.__qualname__} requires a {required.asset_type} asset of the channel '
                                         f'given by its argument "{required.channel_argument}", which it does not '
                                         f'have', value=list(signature.parameters), expected=required.channel_argument)

        @functools.wraps(func)
        def checked_step(*args, **kwargs):
            instance = args[0]
            call_arguments = signature.bind(*args, **kwargs)
            call_arguments.apply_defaults()
            required_by = f'{type(instance).__name__}.{func.__name__}'
            for required in required_assets:
                channel = _channel_of_the_call(required, instance, call_arguments.arguments)
                if not channel and required.skip_without_channel:
                    continue
                asset = instance.workspace.get(required.asset_type, channel=channel,
                                               asset_sub_type=required.asset_sub_type, extension=required.extension)
                if not asset.exists():
                    raise _missing_asset_error(required, asset, channel, required_by)
            return func(*args, **kwargs)
        return checked_step
    return decorator


def _channel_of_the_call(required, instance, call_arguments):
    if required.global_asset:
        return None
    elif required.channel_argument is not None:
        return call_arguments[required.channel_argument]
    else:
        return getattr(instance, required.channel_attribute)


def _missing_asset_error(required, asset, channel, required_by):
    sub_type = f' ({required.asset_sub_type})' if required.asset_sub_type else ''
    if not asset.is_expression:
        missing = f'{asset.path.name}, which does not exist'
    elif asset.n_files_present == 0:
        missing = f'{asset.path.name}, which no file matches'
    elif asset.n_files_expected is None:
        missing = f'{asset.path.name}, whose number of files cannot be inferred from the {asset.n_files_present} found'
    else:
        missing = f'{asset.path.name}, of which only {asset.n_files_present} of {asset.n_files_expected} files exist'
    of_channel = '' if required.global_asset else f' of channel "{channel}"'
    message = f'{required_by} needs the {required.asset_type}{sub_type} asset{of_channel}: {missing}.'
    advice = ADVICE_FOR_MISSING_ASSET_TYPE.get(required.asset_type)
    if advice is not None:
        message += f' {advice}'
    return AssetNotFoundError(message, asset_path=str(asset.path), asset_type=required.asset_type,
                              asset_sub_type=required.asset_sub_type or '', required_by=required_by)
