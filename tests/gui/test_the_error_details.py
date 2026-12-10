"""
The technical details of the error dialog are what users copy into a bug report: the error and its traceback.
"""
import pytest

from ClearMap.gui.exception_handler import technical_details
from ClearMap.Utils.exceptions import ClearMapException

ERROR_MESSAGE = 'the stitched image has no tiles'


@pytest.fixture
def raised_error():
    try:
        raise ClearMapException(ERROR_MESSAGE)
    except ClearMapException as error:
        return error


def test_the_details_give_the_error_then_its_traceback(raised_error):
    details = technical_details(raised_error)

    assert details.startswith(f'ClearMapException: {ERROR_MESSAGE}\n\nTraceback')
    assert 'raised_error' in details  # The function which raised


def test_an_error_which_was_never_raised_has_no_traceback():
    assert technical_details(ClearMapException(ERROR_MESSAGE)) == f'ClearMapException: {ERROR_MESSAGE}\n\n'
