# -*- coding: utf-8 -*-
"""
utilities
=========

Various utilities that do not have a specific category
"""

__author__ = 'Charly Rousseau <charly.rousseau@icm-institute.org>'
__license__ = 'GPLv3 - GNU General Public License v3 (see LICENSE.txt)'
__copyright__ = 'Copyright © 2022 by Charly Rousseau'
__webpage__ = 'https://idisco.info'
__download__ = 'https://github.com/ClearAnatomics/ClearMap'

import contextlib
import dis
import inspect
import multiprocessing
import os
import platform
import re
import sys
import threading
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from enum import Enum, IntEnum
import functools
from typing import List

from ClearMap.Utils.exceptions import (CanceledProcessing, ClearMapDeprecationError, ClearMapTypeError,
                                       ClearMapValueError)


# The environment variables with which Slurm tells a job how many CPUs it may use (the cores of the node are not its own)
CPU_LIMIT_ENV_VARS = ('SLURM_CPUS_PER_TASK', 'SLURM_CPUS_ON_NODE')
PROCESSES_EXPECTED = 'None (all the CPUs), n, -n (all but n) or 0 (in the calling process)'
# pytest rewrites an assert to store each value it may show in a variable of this prefix, not a valid Python name
PYTEST_ASSERT_VARIABLE_PREFIX = '@py_assert'


class ExitCode(IntEnum):
    """The exit status of a command line program, which a shell or a job scheduler reads"""
    SUCCESS = 0
    FAILURE = 1
    USAGE_ERROR = 2  # What argparse exits with for a wrong command line

colors = {
    "WHITE": '\033[1;37m',
    "GREEN": '\033[0;32m',
    "YELLOW": '\033[1;33;48m',
    "RED": '\033[1;31;48m',
    "BLINK": '\33[5m',
    "BLINK2": '\33[6m',
    "RESET": '\033[1;37;0m'
}


def colorize(msg, color):
    color = color.upper()
    color = colors[color]
    return "{color}{msg}{reset_color}".format(color=color, msg=msg, reset_color=colors["RESET"])


def runs_on_spyder():
    return any('SPYDER' in name for name in os.environ)


def runs_on_pycharm():
    return "PYCHARM_HOSTED" in os.environ


def runs_on_ui():
    return 'CLEARMAP_GUI_HOSTED' in os.environ


def is_headless() -> bool:
    # Best-effort heuristics for “don’t prompt”
    return os.environ.get('CLEARMAP_HEADLESS') == '1' or (
            platform.system().lower() == 'linux'
            and not os.environ.get('DISPLAY')
            and os.environ.get('QT_QPA_PLATFORM', '').lower() not in ('wayland', 'xcb')
    )


def worker_pool_context():
    """
    The multiprocessing context in which every ClearMap pool of worker processes is created.

    The workers of ClearMap inherit the state of their parent (module globals, open memory maps, the status of the
    assets, local classes), which only a forked process does. Linux used to fork by default, but Python 3.14 makes
    ``forkserver`` the default there: a pool created without a context would then start workers that miss that state.
    The start method is therefore named here, once, for all the pools. The other platforms keep their own default
    (``spawn`` on macOS and Windows, where ``fork`` is unsafe or missing).

    Returns
    -------
    multiprocessing.context.BaseContext
        ``fork`` on Linux, the default context of the platform otherwise.
    """
    if sys.platform.startswith('linux'):
        return multiprocessing.get_context('fork')
    return multiprocessing.get_context()


def handle_deprecated_args(deprecated_args_map, *, since, hard=False):
    """
    Decorator to handle deprecated keyword arguments.

    By default, an old argument is renamed to its new one, with a DeprecationWarning. With ``hard=True``, it is refused:
    the function is not called and ClearMapDeprecationError names the replacement. Use ``hard`` when only ClearMap
    itself passed the old argument, or when its value has no equivalent under the new name; the old argument is then
    removed from the signature of the decorated function.

    Parameters
    ----------
    deprecated_args_map : dict
        Dictionary mapping old argument names to new ones.
    since : str
        The ClearMap version which deprecated (or, with ``hard``, removed) the old arguments, named in the message.
    hard : bool
        Refuse the old arguments instead of renaming them.

    Raises
    ------
    ClearMapDeprecationError
        With ``hard=True``, if an old argument is passed.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for old_arg, new_arg in deprecated_args_map.items():
                if old_arg in kwargs:
                    if hard:
                        raise ClearMapDeprecationError(f"{func.__qualname__}: the '{old_arg}' argument was removed in "
                                                       f"ClearMap {since}, use '{new_arg}' instead.")
                    else:
                        warnings.warn(f"The '{old_arg}' argument is deprecated since ClearMap {since}, use '{new_arg}' "
                                      f"instead.", DeprecationWarning)
                        kwargs[new_arg] = kwargs.pop(old_arg)
            return func(*args, **kwargs)
        return wrapper
    return decorator


def property_turned_method(*, since, category=DeprecationWarning, hard=False):
    """
    Decorator of a method which was a property of the same name before ClearMap ``since``: ``obj.name()`` is the API,
    and the old reads of ``obj.name`` keep their meaning until they are refused.

    A read of ``obj.name`` followed by its call (``obj.name()``) gives the method. Any other read (``if obj.name:``,
    ``obj.name == True``, ``obj.name is True``) gives the value, as the property did, with a warning of ``category``
    naming the call to write. With ``hard``, such a read raises instead: as a plain method, it would be the bound
    method, always true, and the mistake silent.

    WARNING: CPython only. A call is recognised by the instruction which reads the attribute (see
    :func:`_attribute_read`). A read not directly followed by its call (``getattr(obj, 'name')()``,
    ``method = obj.name``) is a read without the call. In an assert rewritten by pytest, which stores the attribute
    before it calls it or not, the read gives a value which answers both, without a warning, ``hard`` or not
    (``assert obj.name()`` and ``assert obj.name`` pass or fail as they should, ``assert obj.name is True`` fails).

    Parameters
    ----------
    since : str
        The ClearMap version which made the property a method, named in the message.
    category : type[Warning]
        The warning of a read without the call: DeprecationWarning, shown for the code of scripts and tests, then
        FutureWarning, shown to everyone, in the last release before ``hard``.
    hard : bool
        Refuse the reads without the call.

    Raises
    ------
    ClearMapDeprecationError
        With ``hard``, on a read without the call.
    """
    def decorator(func):
        return _PropertyTurnedMethod(func, since=since, category=category, hard=hard)
    return decorator


class _PropertyTurnedMethod:
    """The descriptor of :func:`property_turned_method`"""

    def __init__(self, func, *, since, category, hard):
        functools.update_wrapper(self, func)
        self._func = func
        self._since = since
        self._category = category
        self._hard = hard

    def __get__(self, instance, owner=None):
        if instance is None:
            return self._func
        bound_method = self._func.__get__(instance, owner)
        caller = sys._getframe(1)
        read = _attribute_read(caller.f_code, caller.f_lasti)
        if read is _AttributeRead.TO_CALL:
            return bound_method
        elif read is _AttributeRead.IN_A_PYTEST_ASSERT:
            return _ValueOrCall(bound_method)
        else:
            name = f'{type(instance).__name__}.{self._func.__name__}'
            message = f'{name} is a method since ClearMap {self._since}: call it ({name}())'
            if self._hard:
                raise ClearMapDeprecationError(message)
            warnings.warn(message, self._category, stacklevel=2)
            return bound_method()


class _AttributeRead(Enum):
    TO_CALL = 'to call'  # obj.name()
    IN_A_PYTEST_ASSERT = 'in a pytest assert'  # Stored by the assert, which calls it or not after
    WITHOUT_CALL = 'without call'  # if obj.name:, obj.name == True, ...


@functools.cache  # An instruction reads the same way each time it runs
def _attribute_read(code, offset):
    """
    How the instruction at ``offset`` in ``code`` reads an attribute. The compiler marks the reads to call: LOAD_METHOD
    up to Python 3.11; from 3.12, the lowest bit of the argument of LOAD_ATTR (LOAD_SUPER_ATTR for
    ``super().name()``). pytest's rewritten asserts store the attribute at once in one of their variables.
    """
    instructions = list(dis.get_instructions(code))
    index = next((index for index, instruction in enumerate(instructions) if instruction.offset == offset), None)
    if index is None:
        return _AttributeRead.WITHOUT_CALL
    instruction = instructions[index]
    if sys.version_info < (3, 12):
        is_a_read_to_call = instruction.opname == 'LOAD_METHOD'
    else:
        is_a_read_to_call = instruction.opname in ('LOAD_ATTR', 'LOAD_SUPER_ATTR') and bool(instruction.arg & 1)
    if is_a_read_to_call:
        return _AttributeRead.TO_CALL
    following = instructions[index + 1] if index + 1 < len(instructions) else None
    if following is not None and following.opname.startswith('STORE_FAST'):
        # From Python 3.13, STORE_FAST_LOAD_FAST and STORE_FAST_STORE_FAST name two variables, the stored one first
        stored = following.argval[0] if isinstance(following.argval, tuple) else following.argval
        if stored.startswith(PYTEST_ASSERT_VARIABLE_PREFIX):
            return _AttributeRead.IN_A_PYTEST_ASSERT
    return _AttributeRead.WITHOUT_CALL


class _ValueOrCall(int):
    """
    The value of a property turned method, read by an assert rewritten by pytest: True or False as 1 or 0 (a bool
    cannot be subclassed), and the method when called
    """
    def __new__(cls, bound_method):
        value_or_call = super().__new__(cls, bool(bound_method()))
        value_or_call._bound_method = bound_method
        return value_or_call

    def __call__(self):
        return self._bound_method()

    def __repr__(self):  # As pytest shows it in the message of a failed assert
        return repr(bool(self))


class CancelableProcessPoolExecutor(ProcessPoolExecutor):
    """
    A :class:`~concurrent.futures.ProcessPoolExecutor` that can be shut down by another thread than the one using it.

    The GUI cancels a step from its own thread (``stop_process`` calls :meth:`cancel`, which shuts it down), while the
    thread running the step leaves its ``with`` block, which calls ``shutdown`` again. The standard
    ``shutdown`` is not safe against that: both threads close the reader of the result queue and the second one closes
    a file descriptor that is already closed (``OSError: [Errno 9] Bad file descriptor``) or, worse, already reused.
    The shutdowns are therefore serialized: the later ones wait for the first and find nothing left to do.
    """
    def __init__(self, max_workers=None, mp_context=None, *args, **kwargs):
        super().__init__(max_workers, mp_context or worker_pool_context(), *args, **kwargs)
        self._shutdown_serializer = threading.Lock()
        self._canceled = False

    def shutdown(self, wait=True, *, cancel_futures=False):
        with self._shutdown_serializer:
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    def stop_now(self):
        """
        Stop without waiting for the running tasks: kill the workers and cancel the tasks not started. The futures of
        the killed tasks raise :class:`BrokenProcessPool`, the others :class:`~concurrent.futures.CancelledError`.
        """
        workers = list((self._processes or {}).values())  # WARNING: private, the pool has no public way to its workers
        for worker in workers:  # Before the shutdown: a shutdown waiting in another thread then has nothing to wait for
            worker.terminate()
        self.shutdown(wait=False, cancel_futures=True)

    def cancel(self):
        """Stop now, as the user asked (the Abort button): :func:`run_in_processes` raises CanceledProcessing"""
        self._canceled = True
        self.stop_now()

    @property
    def canceled(self) -> bool:
        """Whether :meth:`cancel` was called"""
        return self._canceled


class CancelToken:
    """
    Lets the Abort button stop the pools and programs that a processor runs.

    The Abort button calls :meth:`cancel` (through ``stop_process``). Code that runs a pool of processes or an external
    program registers how to stop it with :meth:`stop_with`, for as long as it runs. A cancel calls the registered
    stops; a stop registered after a cancel is called immediately. The processor passes its token to the functions it
    calls, instead of storing the running executor or process on the workspace for the GUI to find.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._canceled = False
        self._stops = []

    @property
    def canceled(self) -> bool:
        """Whether :meth:`cancel` was called since the last :meth:`reset`"""
        return self._canceled

    def cancel(self):
        """Mark the token canceled and call the registered stops, in the calling thread (the GUI thread for Abort)"""
        with self._lock:
            self._canceled = True
            stops = list(self._stops)
        for stop in stops:
            stop()

    def reset(self):
        """Clear the cancel, when a new run starts"""
        with self._lock:
            self._canceled = False

    @contextlib.contextmanager
    def stop_with(self, stop):
        """
        Call stop on a cancel while the block runs, or at once if the token is already canceled.

        Parameters
        ----------
        stop : callable
            Called without argument, from the thread which cancels: e.g. the ``cancel`` of a pool, the ``terminate``
            of a process.
        """
        with self._lock:
            self._stops.append(stop)
            already_canceled = self._canceled
        try:
            if already_canceled:
                stop()
            yield
        finally:
            with self._lock:
                self._stops.remove(stop)


def stop_on_cancel(cancel_token, stop):
    """
    Return ``cancel_token.stop_with(stop)``, or a context that does nothing when there is no token (a call from
    outside a processor).

    Parameters
    ----------
    cancel_token : CancelToken or None
    stop : callable
    """
    if cancel_token is None:
        return contextlib.nullcontext()
    return cancel_token.stop_with(stop)


@handle_deprecated_args({'workspace': 'cancel_token'}, since='3.1.5', hard=True)
def run_in_processes(function, *iterables, processes, cancel_token=None) -> list:
    """
    Call function on the items of iterables, as :meth:`~concurrent.futures.Executor.map`, in worker processes, and
    return the results in the order of the items.

    The first task which fails stops all the others at once, and its error is raised with a note naming the task.
    ``executor.map`` in a ``with`` block instead waits for every other task before raising (hours for a stitching),
    and the Abort button cannot stop it meanwhile: the ``with`` block holds the shutdown of the pool.

    Parameters
    ----------
    function : callable
        Picklable, called once per item of iterables.
    *iterables
        The arguments of the calls, one iterable per argument, as for ``map``.
    processes : int
        The number of worker processes, at least 1 (see :func:`sanitize_n_processes`).
    cancel_token : CancelToken or None
        The cancel token of the processor: a cancel (the Abort button) stops the tasks.

    Raises
    ------
    CanceledProcessing
        If cancel_token was canceled (the Abort button), while the tasks ran or before.
    BrokenProcessPool
        If a worker process died, e.g. killed for lack of memory.
    Exception
        The error of the first task which failed.
    """
    with CancelableProcessPoolExecutor(processes) as executor:
        try:
            with stop_on_cancel(cancel_token, executor.cancel):
                futures = [executor.submit(function, *arguments) for arguments in zip(*iterables)]
                _raise_the_first_error(futures)
        except BaseException as error:
            if executor.canceled:  # The CancelledError, BrokenProcessPool or refused submit of a cancel
                raise CanceledProcessing('The tasks were canceled') from error
            executor.stop_now()
            raise
    return [future.result() for future in futures]


def _raise_the_first_error(futures):
    """Wait for futures, and raise the error of the first one which fails"""
    for future in as_completed(futures):
        error = future.exception()  # Raises CancelledError if the task was canceled
        if error is None:
            continue
        if not isinstance(error, BrokenProcessPool):  # A dead worker fails all the pending tasks, not only this one
            error.add_note(f'Task {futures.index(future) + 1} of {len(futures)} failed: the other tasks were stopped.')
        raise error


def title_to_snake(string):
    """
        Convert a human/TitleCase/mixed string into canonical snake_case.

        Rules:
        - Inserts underscores at CamelCase boundaries (e.g., "TubeMap" -> "tube_map").
        - Keeps acronyms together (e.g., "HTTPServer" -> "http_server", "ROI3D" -> "roi3d").
        - Normalizes spaces, hyphens, slashes, and other punctuation to single underscores.
        - Collapses multiple underscores and trims leading/trailing underscores.
        - Lowercases the final result.

        Parameters
        ----------
        s : str
            Input string (e.g., tab title, pipeline name, or file-ish label).

        Returns
        -------
        str
            Snake_case version of the input. Empty string if input is None/empty.

        Examples
        --------
        >>> title_to_snake("TubeMap")
        'tube_map'
        >>> title_to_snake("Sample Info")
        'sample_info'
        >>> title_to_snake("Tract-Map")
        'tract_map'
        >>> title_to_snake("ROI3D")
        'roi3_d'  # FIXME: ideally 'roi3d' but hard to do robustly
        >>> title_to_snake("HTTPServerError")
        'http_server_error'
        """
    if not string:
        return ''

    string = string.strip()

    # Insert underscore between:
    # 1) a lowercase/digit and an uppercase letter: "version2File" -> "version2_File"
    string = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', string)

    # 2) acronym and the next CamelCase word: "HTTPServer" -> "HTTP_Server"
    #    (one or more capitals) followed by (Capital + lowercase)
    string = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', string)

    # Normalize any non-alphanumeric runs to underscores (keeps underscores too)
    string = re.sub(r'[^0-9A-Za-z]+', '_', string)

    # Collapse repeated underscores and trim
    string = re.sub(r'_+', '_', string).strip('_')

    return string.lower()
    # out = re.sub('(?!^)([A-Z]+)', r'_\1', string).lower()
    # out = out.replace(' ', '_')
    # return out

def snake_to_title(string):
    return string.replace('_', ' ').title()


def bytes_to_human(num):
    """
    Convert bytes to human-readable format.

    Parameters
    ----------
    num : int
        Number of bytes

    Returns
    -------
    str
        Human-readable format of the number of bytes
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB', 'PB']:
        if num < 1024:
            return f"{num:.2f} {unit}"
        num /= 1024
    else:
        warnings.warn(f'Unable to convert {num} bytes to human-readable format. ')
        return f"{num:.2f} bytes"


def substitute_deprecated_arg(old_arg, new_arg, old_arg_name, new_arg_name):
    if new_arg is not None:
        raise ValueError(f'Cannot use both {old_arg_name} and {new_arg_name} arguments.')
    else:
        warnings.warn(f'The {old_arg_name} argument is deprecated. Use {new_arg_name} instead.',
                      DeprecationWarning, stacklevel=2)
        return old_arg


def validate_arg(arg_name, value, valid_values):
    """
    Check if the value is in the list of valid values and raise a ValueError if not.

    Parameters
    ----------
    arg_name
    value
    valid_values

    Returns
    -------
    value if it is in the list of valid values,
    otherwise raises a ValueError
    """
    if value not in valid_values:
        raise ValueError(f'Unknown {arg_name} "{value}". '
                         f'Supported values are "{valid_values}".')
    return value


def check_stopped(func):
    """
    Decorator to check if the object is stopped (self.stopped) before running the function.
    If the object is stopped, the function returns immediately.
    The force argument can be used to force the function to run even if the object is stopped
    and reset the stopped flag.
    """
    def wrapper(self, *args, _force=False, **kwargs):
        if _force:
            self.stopped = False
        if self.stopped:
            return
        return func(self, *args, **kwargs)
    return wrapper


def available_cpu_count():
    """
    The number of CPUs this process may use, which is not the number of CPUs of the machine on a cluster (or in
    a container): ``multiprocessing.cpu_count()`` gives the cores of the node, and a job that starts that many
    processes on the few cores Slurm gave it fights with itself (and with the jobs of the others).

    This is the smallest of what each source says:

    * the CPUs the process is allowed to run on (``taskset``, the cpuset of a Slurm job with the cgroup plugin),
      or the CPUs of the machine where the system does not say (macOS, Windows)
    * the ``SLURM_CPUS_PER_TASK`` and ``SLURM_CPUS_ON_NODE`` of the job, which are all there is where Slurm
      does not restrict the CPUs the process can run on. A value that is not a positive integer is ignored.

    Returns
    -------
    int
        At least 1: every limit is, by construction.
    """
    return min([cpus_the_process_may_run_on(), *slurm_cpu_limits()])


def cpus_the_process_may_run_on():
    """The CPUs taskset, or Slurm with its affinity or cgroup plugin, lets this process run on"""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # No such function on macOS and Windows: the CPUs of the machine
        return os.cpu_count() or 1


def slurm_cpu_limits():
    """What SLURM_CPUS_PER_TASK and SLURM_CPUS_ON_NODE say, where they are positive integers"""
    values = (os.environ.get(name, '').strip() for name in CPU_LIMIT_ENV_VARS)
    return [int(value) for value in values if value.isdecimal() and int(value) > 0]


def sanitize_n_processes(processes, can_run_in_calling_process=False):
    """
    The number of processes to use: None for all the CPUs of the job (:func:`available_cpu_count`), -n for all
    but n (at least 1) and n for n, but never more than the CPUs of the job: the number of a configuration written
    for a larger machine does not make a small job fight with itself.

    0 is no subprocess: the calling process does the work, one item after the other (to debug). It stays 0 for
    the code that can run that way (``can_run_in_calling_process``) and is 1 for the code that only needs a count
    (the threads of compiled code...). The former 'serial' is 0 and '!serial' -1, but they are deprecated.

    Raises
    ------
    ClearMapValueError
        If processes is a string other than the former ones.
    ClearMapTypeError
        If processes is neither None, an integer nor a string.
    """
    if isinstance(processes, str):
        warnings.warn('Using a string to specify the number of processes is deprecated. Please use an integer '
                      '(positive, negative, or 0 for the calling process) or None.', DeprecationWarning, stacklevel=2)
        if processes.lower() == 'serial':
            processes = 0
        elif processes.lower() == '!serial':
            processes = -1
        else:
            raise ClearMapValueError(f'Unknown string value for processes: {processes!r}', value=processes,
                                     expected=PROCESSES_EXPECTED)
    if processes is None:
        return available_cpu_count()
    if not isinstance(processes, int):
        raise ClearMapTypeError(f'processes must be None or an integer ({PROCESSES_EXPECTED}), got {processes!r} '
                                f'of type {type(processes).__name__}')
    if processes == 0:
        return 0 if can_run_in_calling_process else 1
    available = available_cpu_count()
    requested = available + processes if processes < 0 else processes
    return min(max(1, requested), available)  # A number relative to the CPUs never means the calling process


def get_ok_n_ok_symbols():
    """
    1) Detect whether we can print✓/✗ in this terminal
    2) otherwise, use [OK]/[FAIL] instead

    Returns
    -------
    tuple
        ok_symbol, fail_symbol
    """
    enc = sys.stdout.encoding or ''
    try:
        '✓'.encode(enc)
        return '✓', '✗'
    except (UnicodeEncodeError, TypeError):
        return '[OK]', '[FAIL]'


def infer_origin_from_caller() -> str:
    """
    Infer an **origin** string from the caller's module, class and function name.
    This is typically the method that is mutating the config.

    Returns
    -------
    str
        The inferred origin string in the format "module.class.function" or "module.function" if
    """
    frame = inspect.stack()[1]
    mod = frame.frame.f_globals.get('__name__', '')
    func = frame.function
    cls = type(frame.frame.f_locals['self']).__name__ if 'self' in frame.frame.f_locals else ''
    origin = f"{mod}.{cls + '.' if cls else ''}{func}"
    return origin


def trim_or_pad(lst: List, target_len: int, pad_value=0):
    """
    Strip or pad a list to a target length.

    Parameters
    ----------
    lst: list
        The list to strip or pad
    target_len: int
        The target length
    pad_value: any
        The value to use for padding

    Returns
    -------
    list
        The stripped or padded list
    """
    if len(lst) > target_len:
        return lst[:target_len]
    elif len(lst) < target_len:
        return lst + [pad_value] * (target_len - len(lst))
    else:
        return lst
