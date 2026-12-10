"""
The registration of a channel is created when the channel is, before the user told its data type and long before the
other channels exist: it follows the defaults (what the channels are aligned with) as the user completes the sample.
"""
import pytest

from ClearMap.Utils.exceptions import MissingRequirementException
from ClearMap.config.registration_channels import ALIGN_WITH_UNDECIDED


def registration(experiment) -> dict:
    """(align_with, moving_channel) of each channel"""
    channels = experiment.get_config_view()['registration']['channels']
    return {channel: (config['align_with'], config['moving_channel']) for channel, config in channels.items()}


def test_a_channel_which_becomes_the_reference_is_aligned_with_the_atlas(experiment, channel_editor):
    channel_editor.add('auto')  # The channel exists before the user tells what it is
    channel_editor.set_data_type('auto', 'autofluorescence')

    assert registration(experiment) == {'auto': ('atlas', 'other')}


def test_the_channels_follow_the_reference_when_it_appears(experiment, channel_editor):
    channel_editor.add('fos', 'nuclei')
    assert registration(experiment) == {'fos': (ALIGN_WITH_UNDECIDED, 'other')}  # To choose, never itself

    channel_editor.add('auto', 'autofluorescence')

    assert registration(experiment) == {'fos': ('auto', 'other'), 'auto': ('atlas', 'other')}


def test_the_arteries_follow_the_vessels_when_they_appear(experiment, channel_editor):
    channel_editor.add('auto', 'autofluorescence')
    channel_editor.add('arteries', 'arteries')
    assert registration(experiment)['arteries'] == ('auto', 'other')

    channel_editor.add('vessels', 'vessels')

    assert registration(experiment) == {'auto': ('atlas', 'other'), 'arteries': ('vessels', 'intrinsically_aligned'),
                                        'vessels': ('auto', 'other')}


def test_a_channel_set_by_hand_keeps_its_registration(experiment, channel_editor):
    channel_editor.add('fos', 'nuclei')
    experiment.apply_ui_patch({'registration': {'channels': {'fos': {'align_with': 'atlas'}}}})

    channel_editor.add('auto', 'autofluorescence')

    assert registration(experiment)['fos'] == ('atlas', 'other')


def test_a_channel_which_changes_its_data_type_follows_the_defaults_of_the_new_one(experiment, channel_editor):
    channel_editor.add('auto', 'autofluorescence')
    channel_editor.add('vessels', 'vessels')
    channel_editor.add('fos', 'nuclei')

    channel_editor.set_data_type('fos', 'arteries')

    assert registration(experiment)['fos'] == ('vessels', 'intrinsically_aligned')


def test_a_renamed_channel_keeps_following(experiment, channel_editor):
    channel_editor.add('fos', 'nuclei')
    experiment.apply_ui_patch({'sample': {'$rename': {'channels': {'fos': 'cfos'}}}})

    channel_editor.add('auto', 'autofluorescence')

    assert registration(experiment)['cfos'] == ('auto', 'other')


def test_the_registration_sequence_of_a_lone_channel_ends(experiment, channel_editor):
    channel_editor.add('fos', 'nuclei')

    config = experiment.get_config_view()['registration']
    from ClearMap.config.registration_channels import registration_sequence
    assert registration_sequence(config, 'fos') == ['fos']


def test_the_alignment_refuses_to_start_while_a_partner_is_not_chosen(experiment, channel_editor, monkeypatch):
    channel_editor.add('auto', 'autofluorescence', with_path=True)
    channel_editor.add('fos', 'nuclei', with_path=True)
    experiment.apply_ui_patch({'registration': {'channels': {'fos': {'align_with': ALIGN_WITH_UNDECIDED}}}})
    registration = experiment.get_worker('registration', None)
    aligned = []
    monkeypatch.setattr(registration, 'align_channel', aligned.append)

    with pytest.raises(MissingRequirementException, match="'fos' is not chosen"):
        registration.align()
    assert aligned == []  # Refused before the first channel, not halfway


def test_the_points_of_a_channel_whose_partner_is_not_chosen_cannot_reach_the_atlas(experiment, channel_editor):
    channel_editor.add('fos', 'nuclei', with_path=True)
    registration = experiment.get_worker('registration', None)

    with pytest.raises(MissingRequirementException, match="'fos' is not chosen"):
        registration.get_transform_directories('fos')


def test_a_channel_whose_partner_is_not_chosen_is_listed_as_not_registered(experiment, channel_editor):
    channel_editor.add('fos', 'nuclei', with_path=True)  # Undecided: the GUI lists the registered channels on setup
    registration = experiment.get_worker('registration', None)
    registration.setup_if_needed()

    assert registration.channel_was_registered('fos') is False
    registration.get('aligned', channel='fos')  # Nothing to parametrize: no registration is planned yet


# ----------------------------------------------------------------------------------- the alignment files (#P0027)

ATLAS_ALIGNMENT_FILES = (['align_affine.txt', 'align_bspline.txt'], [0, 0])
REGULAR_ALIGNMENT_FILES = (['align_affine.txt'], [0])


def alignment_files(experiment) -> dict:
    """(params_files, landmarks_weights) of each channel"""
    channels = experiment.get_config_view()['registration']['channels']
    return {channel: (config['params_files'], config['landmarks_weights']) for channel, config in channels.items()}


def add_the_reference_after_its_data_type(channel_editor):
    channel_editor.add('auto')
    channel_editor.set_data_type('auto', 'autofluorescence')
    channel_editor.add('fos', 'nuclei')


def add_the_reference_with_its_data_type(channel_editor):
    channel_editor.add('auto', 'autofluorescence')
    channel_editor.add('fos', 'nuclei')


def add_the_reference_last(channel_editor):
    channel_editor.add('fos', 'nuclei')
    channel_editor.add('auto', 'autofluorescence')


@pytest.mark.parametrize('add_channels', [add_the_reference_after_its_data_type, add_the_reference_with_its_data_type,
                                          add_the_reference_last])
def test_the_atlas_is_aligned_with_the_affine_and_b_spline_steps_and_the_other_channels_with_the_affine_one(
        experiment, channel_editor, add_channels):
    add_channels(channel_editor)

    assert alignment_files(experiment) == {'auto': ATLAS_ALIGNMENT_FILES, 'fos': REGULAR_ALIGNMENT_FILES}


def test_channels_created_with_their_data_types_in_one_patch_follow_the_reference(experiment, channel_editor):
    """The pattern wizard of the sample tab creates every channel with its data type in one patch"""
    channel_editor.add_all_at_once({'auto': 'autofluorescence', 'fos': 'nuclei'})

    assert registration(experiment) == {'auto': ('atlas', 'other'), 'fos': ('auto', 'other')}
    assert alignment_files(experiment) == {'auto': ATLAS_ALIGNMENT_FILES, 'fos': REGULAR_ALIGNMENT_FILES}


def test_a_channel_created_without_a_data_type_in_the_same_patch_follows_the_reference_too(experiment, channel_editor):
    channel_editor.add_all_at_once({'auto': 'autofluorescence', 'raw': None})

    assert registration(experiment) == {'auto': ('atlas', 'other'), 'raw': ('auto', 'other')}


def test_a_reference_created_with_its_data_type_follows_even_alone(experiment, channel_editor):
    channel_editor.add_all_at_once({'auto': 'autofluorescence'})
    channel_editor.add_all_at_once({'fos': 'nuclei'})

    assert registration(experiment) == {'auto': ('atlas', 'other'), 'fos': ('auto', 'other')}
    assert alignment_files(experiment) == {'auto': ATLAS_ALIGNMENT_FILES, 'fos': REGULAR_ALIGNMENT_FILES}


def test_a_channel_which_stops_being_the_reference_takes_the_affine_step_only(experiment, channel_editor):
    channel_editor.add('auto', 'autofluorescence')
    channel_editor.add('dapi', 'nuclei')

    experiment.apply_ui_patch({'registration': {'reference_channel': 'dapi'}})

    assert alignment_files(experiment) == {'auto': REGULAR_ALIGNMENT_FILES, 'dapi': ATLAS_ALIGNMENT_FILES}


def test_alignment_files_set_by_hand_stay_when_the_channel_becomes_the_reference(experiment, channel_editor):
    channel_editor.add('auto')
    hand_set_files = {'params_files': ['my_affine.txt'], 'landmarks_weights': [50]}
    experiment.apply_ui_patch({'registration': {'channels': {'auto': hand_set_files}}})

    channel_editor.set_data_type('auto', 'autofluorescence')

    assert alignment_files(experiment)['auto'] == (['my_affine.txt'], [50])


def set_the_partner_by_hand(experiment, channel: str, align_with: str):
    experiment.apply_ui_patch({'registration': {'channels': {channel: {'align_with': align_with}}}})


def test_a_channel_whose_partner_is_set_to_the_atlas_by_hand_takes_the_b_spline_step(experiment, channel_editor):
    """The partner of a channel without data type is not chosen by default: the user picks the atlas"""
    channel_editor.add_all_at_once({'ch488': None, 'ch561': None})

    set_the_partner_by_hand(experiment, 'ch488', 'atlas')

    assert alignment_files(experiment)['ch488'] == ATLAS_ALIGNMENT_FILES


def test_a_channel_set_to_the_atlas_and_back_by_hand_takes_the_files_of_each_partner(experiment, channel_editor):
    channel_editor.add_all_at_once({'auto': 'autofluorescence', 'fos': 'nuclei'})

    set_the_partner_by_hand(experiment, 'fos', 'atlas')
    assert alignment_files(experiment)['fos'] == ATLAS_ALIGNMENT_FILES

    set_the_partner_by_hand(experiment, 'fos', 'auto')
    assert alignment_files(experiment)['fos'] == REGULAR_ALIGNMENT_FILES


def test_alignment_files_set_by_hand_stay_when_the_partner_is_set_by_hand(experiment, channel_editor):
    channel_editor.add_all_at_once({'auto': 'autofluorescence', 'fos': 'nuclei'})
    experiment.apply_ui_patch({'registration': {'channels': {'fos': {'params_files': ['my_affine.txt'],
                                                                     'landmarks_weights': [50]}}}})

    set_the_partner_by_hand(experiment, 'fos', 'atlas')

    assert alignment_files(experiment)['fos'] == (['my_affine.txt'], [50])
