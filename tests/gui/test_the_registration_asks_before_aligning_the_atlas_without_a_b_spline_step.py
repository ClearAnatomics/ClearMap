"""
A channel aligned with the atlas without a B-spline step is registered by an affine transform only, too coarse to
annotate the brain regions. Before it starts, the registration tab asks what to do with such channels: add the
B-spline step to their files, proceed anyway, or cancel.
"""
import pytest

from ClearMap.gui import tabs
from ClearMap.gui.tabs import RegistrationTab, _BSplineStepAnswer

FILES_WITH_THE_B_SPLINE_STEP = {'params_files': ['align_affine.txt', 'align_bspline.txt'], 'landmarks_weights': [0, 0]}


class FakeRegistrationWorker:
    def __init__(self, channels_without_b_spline_step):
        self._channels_without_b_spline_step = channels_without_b_spline_step
        self.n_resets = 0

    def channels_aligned_with_the_atlas_without_a_b_spline_step(self):
        return self._channels_without_b_spline_step

    def alignment_files_extended_with_the_b_spline_step(self, channel):
        return FILES_WITH_THE_B_SPLINE_STEP

    def reset_stopped(self):
        self.n_resets += 1

    def stop_process(self):  # The Abort button of the progress dialog
        pass


class FakeExperimentController:
    def __init__(self):
        self.patches = []

    def apply_ui_patch(self, patch):
        self.patches.append(patch)


class FakeMainWindow:
    def __init__(self):
        self.experiment_controller = FakeExperimentController()
        self.n_progress_dialogs = 0

    def make_progress_dialog(self, *args, **kwargs):
        self.n_progress_dialogs += 1
        raise StopRegistration  # Past the question: the rest of the registration is not under test


class StopRegistration(Exception):
    pass


class FakeRegistrationTab:
    run_registration = RegistrationTab.run_registration
    _b_spline_step_settled = RegistrationTab._b_spline_step_settled

    def __init__(self, channels_without_b_spline_step):
        self.worker = FakeRegistrationWorker(channels_without_b_spline_step)
        self.main_window = FakeMainWindow()


@pytest.fixture
def questions(monkeypatch):
    """The questions asked; the answer is set by the test (an answer or None: the dialog closed)"""
    asked = {'answer': None, 'questions': []}

    def answer(base_msg, msg, options, parent=None):
        asked['questions'].append((msg, options))
        return None if asked['answer'] is None else options.index(asked['answer'].value)

    monkeypatch.setattr(tabs, 'option_dialog', answer)
    return asked


def test_without_such_a_channel_nothing_is_asked_and_the_registration_starts(questions):
    tab = FakeRegistrationTab([])

    with pytest.raises(StopRegistration):
        tab.run_registration()

    assert questions['questions'] == []
    assert tab.main_window.n_progress_dialogs == 1


def test_the_question_names_the_channels_and_offers_the_three_answers(questions):
    questions['answer'] = _BSplineStepAnswer.CANCEL
    tab = FakeRegistrationTab(['auto'])

    tab.run_registration()

    (message, answers), = questions['questions']
    assert message.startswith('auto: aligned with the atlas by an affine transform only')
    assert answers == ['Add the B-spline step', 'Proceed anyway', 'Cancel']


@pytest.mark.parametrize('answer', [_BSplineStepAnswer.CANCEL, None])
def test_cancel_or_closing_the_question_starts_nothing_and_changes_nothing(questions, answer):
    questions['answer'] = answer
    tab = FakeRegistrationTab(['auto'])

    tab.run_registration()

    assert tab.main_window.n_progress_dialogs == 0
    assert tab.worker.n_resets == 0
    assert tab.main_window.experiment_controller.patches == []


def test_proceed_anyway_registers_with_the_files_as_they_are(questions):
    questions['answer'] = _BSplineStepAnswer.PROCEED_ANYWAY
    tab = FakeRegistrationTab(['auto'])

    with pytest.raises(StopRegistration):
        tab.run_registration()

    assert tab.main_window.experiment_controller.patches == []


def test_add_the_b_spline_step_writes_the_files_with_it_then_registers(questions):
    questions['answer'] = _BSplineStepAnswer.ADD_THE_STEP
    tab = FakeRegistrationTab(['auto', 'dapi'])

    with pytest.raises(StopRegistration):
        tab.run_registration()

    assert tab.main_window.experiment_controller.patches == [
        {'registration': {'channels': {'auto': FILES_WITH_THE_B_SPLINE_STEP, 'dapi': FILES_WITH_THE_B_SPLINE_STEP}}}]
