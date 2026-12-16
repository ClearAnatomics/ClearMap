"""
A value typed in a spin box, not confirmed with Return or Tab, is committed before a button handles its click, on every
platform. On macOS a button does not take the focus when it is clicked (its style gives buttons Qt::TabFocus), so the
spin box keeps it and does not commit (editingFinished) unless the application makes it lose the focus first.
The button here gets the focus policy of macOS, so that the tests show the behaviour of macOS on any platform.
"""
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QPushButton, QSpinBox, QVBoxLayout, QWidget

from ClearMap.gui.gui_utils_base import EditCommittedBeforeButtonPress
from tests.gui.test_line_edits_are_read_as_text import qt_application  # noqa: F401 (fixture)

TYPED_VALUE = 42


class Form:
    """A spin box with a value typed in it, and a button which does not take the focus when clicked (as on macOS)"""
    def __init__(self):
        self.events = []
        self.window = QWidget()
        self.spin_box = QSpinBox()
        self.spin_box.setKeyboardTracking(False)  # As the spin boxes of ClearMap
        self.button = QPushButton('Run')
        self.button.setFocusPolicy(Qt.TabFocus)
        layout = QVBoxLayout(self.window)
        layout.addWidget(self.spin_box)
        layout.addWidget(self.button)
        self.spin_box.editingFinished.connect(self.record_the_commit)
        self.button.clicked.connect(self.record_the_click)

        self.window.show()
        self.window.activateWindow()
        assert QTest.qWaitForWindowActive(self.window)
        self.spin_box.setFocus()
        self.spin_box.selectAll()
        QTest.keyClicks(self.spin_box, str(TYPED_VALUE))

    def record_the_commit(self):
        self.events.append(('committed', self.spin_box.value()))

    def record_the_click(self):
        self.events.append(('clicked', self.spin_box.value()))

    def close(self):
        self.window.close()


@pytest.fixture()
def form(qt_application):
    form = Form()
    yield form
    form.close()


@pytest.fixture()
def edit_committed_before_button_press(qt_application):
    event_filter = EditCommittedBeforeButtonPress()
    qt_application.installEventFilter(event_filter)
    yield event_filter
    qt_application.removeEventFilter(event_filter)


def test_without_the_filter_a_button_which_does_not_take_the_focus_ignores_the_edit(form):
    QTest.mouseClick(form.button, Qt.LeftButton)

    assert form.events == [('clicked', 0)]  # What a run would read: the value before the edit
    assert form.spin_box.hasFocus()


def test_the_edit_is_committed_before_the_button_handles_its_click(edit_committed_before_button_press, form):
    QTest.mouseClick(form.button, Qt.LeftButton)

    assert form.events == [('committed', TYPED_VALUE), ('clicked', TYPED_VALUE)]


def test_a_click_with_no_edit_in_progress_only_clicks(edit_committed_before_button_press, form):
    form.spin_box.clearFocus()  # The edit is committed: nothing has the focus
    form.events.clear()

    QTest.mouseClick(form.button, Qt.LeftButton)

    assert form.events == [('clicked', TYPED_VALUE)]
    assert QApplication.focusWidget() is None
