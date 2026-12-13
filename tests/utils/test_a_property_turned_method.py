"""
A property turned method of the same name (property_turned_method): ``obj.name()`` gives the method, and
the old reads of ``obj.name``, without the call, keep their value with a warning, until they are refused (``hard``).

The call is recognised from the bytecode of the caller, which changes with the Python version: this test must pass on
each Python ClearMap supports (3.11 for ClearMap 3.1, 3.14 for 3.2).
"""
import json
import warnings

import pytest

from ClearMap.Utils.exceptions import ClearMapDeprecationError
from ClearMap.Utils.utilities import property_turned_method

SINCE_VERSION = '9.9'
MESSAGE = r'File.exists is a method since ClearMap 9\.9: call it \(File.exists\(\)\)'
REFUSAL_MESSAGE = r'RefusingFile.exists is a method since ClearMap 9\.9: call it \(RefusingFile.exists\(\)\)'
SPECIALISATION_RUNS = 2000  # CPython specialises an instruction after it ran a few dozen times


class File:
    def __init__(self, present):
        self.present = present

    @property_turned_method(since=SINCE_VERSION)
    def exists(self):
        return self.present


class FileInAFolder(File):
    @property_turned_method(since=SINCE_VERSION)
    def exists(self):
        return super().exists()


class RefusingFile(File):
    @property_turned_method(since=SINCE_VERSION, hard=True)
    def exists(self):
        return self.present


class AnnouncingFile(File):
    @property_turned_method(since=SINCE_VERSION, category=FutureWarning)
    def exists(self):
        return self.present


PRESENT = File(True)
ABSENT = File(False)
NAMES = {'present': PRESENT, 'absent': ABSENT, 'File': File, 'FileInAFolder': FileInAFolder, 'json': json}


@pytest.mark.parametrize('expression', ['present.exists()', '(present.exists)()', 'File.exists(present)',
                                        'FileInAFolder(True).exists()'])
def test_a_call_gives_the_method_without_a_warning(expression):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert eval(expression, NAMES) is True


@pytest.mark.parametrize('expression, value', [
    ('bool(present.exists)', True),
    ('not absent.exists', True),
    ('present.exists == True', True),
    ('absent.exists == False', True),
    ('present.exists is True', True),
    ('absent.exists is False', True),
    ('isinstance(present.exists, bool)', True),
    ('sum([present.exists, absent.exists, present.exists])', 2),
    ('json.dumps(present.exists)', 'true'),
    ("f'{absent.exists}'", 'False'),
])
def test_a_read_without_the_call_gives_the_value_as_the_property_did(expression, value):
    with pytest.warns(DeprecationWarning, match=MESSAGE):
        assert eval(expression, NAMES) == value


def test_in_a_function_the_call_gives_the_method_and_the_read_without_it_the_value_with_a_warning_at_the_read():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        answer = PRESENT.exists()
    with pytest.warns(DeprecationWarning, match=MESSAGE) as record:
        value = PRESENT.exists

    assert answer is True
    assert value is True
    assert record[0].filename == __file__


def test_a_line_run_many_times_keeps_its_meaning():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        answers = [PRESENT.exists() for _ in range(SPECIALISATION_RUNS)]
        values = [ABSENT.exists for _ in range(SPECIALISATION_RUNS)]

    assert all(answer is True for answer in answers)
    assert all(value is False for value in values)


def test_an_assert_rewritten_by_pytest_reads_the_attribute_called_or_not():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert PRESENT.exists()
        assert PRESENT.exists() is True
        assert PRESENT.exists
        assert not ABSENT.exists()
        assert not ABSENT.exists
        assert ABSENT.exists == False  # noqa: E712 (the old read of the property)

    with pytest.raises(AssertionError, match=r'where False = '):  # The message shows the value
        assert ABSENT.exists


def test_a_read_not_directly_followed_by_its_call_is_a_read_without_the_call():
    with pytest.warns(DeprecationWarning, match=MESSAGE):
        method = PRESENT.exists

    assert method is True


def test_a_hard_method_refuses_the_read_without_the_call_and_answers_the_call():
    refusing_file = RefusingFile(True)
    with pytest.raises(ClearMapDeprecationError, match=REFUSAL_MESSAGE):
        bool(refusing_file.exists)

    assert refusing_file.exists() is True


def test_the_read_without_the_call_warns_with_the_category_given():
    with pytest.warns(FutureWarning, match=r'AnnouncingFile.exists is a method'):
        value = AnnouncingFile(False).exists

    assert value is False
