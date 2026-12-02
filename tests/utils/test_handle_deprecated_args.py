"""
handle_deprecated_args renames an old keyword argument with a DeprecationWarning; with hard=True it refuses it,
naming the replacement, for an argument only ClearMap passed or whose value means something else under the new name.
"""
import pytest

from ClearMap.Utils.exceptions import ClearMapDeprecationError
from ClearMap.Utils.utilities import handle_deprecated_args


@handle_deprecated_args({'postfix': 'asset_sub_type'})
def _renamed(*, asset_sub_type=None):
    return asset_sub_type


@handle_deprecated_args({'workspace': 'cancel_token'}, hard=True)
def _removed(source, *, cancel_token=None):
    return source


def test_an_old_argument_is_renamed_with_a_warning():
    with pytest.warns(DeprecationWarning, match="'postfix' argument is deprecated, use 'asset_sub_type'"):
        assert _renamed(postfix='final') == 'final'


def test_a_hard_deprecated_argument_is_refused_naming_its_replacement():
    expected = "_removed: the 'workspace' argument was removed, use 'cancel_token'"
    with pytest.raises(ClearMapDeprecationError, match=expected):
        _removed('source', workspace=object())


def test_a_call_without_the_old_argument_is_unchanged():
    assert _removed('source', cancel_token=None) == 'source'
    assert _renamed(asset_sub_type='final') == 'final'
