"""
The functions that run a pool or a program took the workspace only to store the executor or process on it, for the
Abort button. The processor's cancel token replaces it: passing workspace raises at once (handle_deprecated_args with
hard=True), naming the replacement, instead of being ignored.
"""
import re

import pytest

from ClearMap.Utils.exceptions import ClearMapDeprecationError

FUNCTIONS = [  # module, function, its required arguments
    ('ClearMap.Alignment.Stitching.stitching_wobbly', 'align_layout', 1),
    ('ClearMap.Alignment.Stitching.stitching_wobbly', 'place_layout', 1),
    ('ClearMap.Alignment.Stitching.stitching_wobbly', 'stitch_layout', 2),
    ('ClearMap.Alignment.Stitching.stitching_rigid', 'align_layout_rigid_mip', 1),
    ('ClearMap.IO.conversion', 'convert_files', 1),
    ('ClearMap.ParallelProcessing.BlockProcessing', 'process', 2),
    ('ClearMap.ImageProcessing.Experts.Cells', 'detect_cells', 1),
    ('ClearMap.Alignment.Resampling', 'resample', 1),
    ('ClearMap.Alignment.Resampling', 'resample_inverse', 1),
    ('ClearMap.Alignment.Elastix', 'align', 2),
    ('ClearMap.Utils.utilities', 'run_in_processes', 1),
]


@pytest.mark.parametrize('module_name, function_name, n_required', FUNCTIONS,
                         ids=[function_name for _, function_name, _ in FUNCTIONS])
def test_the_workspace_argument_is_refused_naming_the_cancel_token(module_name, function_name, n_required):
    function = getattr(pytest.importorskip(module_name), function_name)
    kwargs = {'processes': 1} if function_name == 'run_in_processes' else {}

    expected = f"{function_name}: the 'workspace' argument was removed in ClearMap 3.1.5, use 'cancel_token' instead."
    with pytest.raises(ClearMapDeprecationError, match=re.escape(expected)):
        function(*[None] * n_required, workspace=object(), **kwargs)
