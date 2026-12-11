"""
Checking or unchecking a channel in the list of the channels to stitch writes its run to the config (#P0019). The
setter of run was marked as painting widgets (param_setter), which flags the parameter as painting while it runs,
and it returned at once when painting: every edit was dropped, so stitching.yml kept run as it was.
"""
import pytest

from tests.gui.test_use_existing_layout_is_saved import CHANNEL, _stitching_page_params, patches  # noqa: F401 (fixture)


@pytest.mark.parametrize('run', [False, True])
def test_checking_or_unchecking_a_channel_to_stitch_writes_its_run(patches, run):  # noqa: F811 (fixture)
    page_params = _stitching_page_params(layout_channel=CHANNEL, patches=patches)

    page_params.run = run

    assert patches == [{'stitching': {'channels': {CHANNEL: {'run': run}}}}]


def test_painting_the_page_writes_no_run(patches):  # noqa: F811 (fixture)
    page_params = _stitching_page_params(layout_channel=CHANNEL, patches=patches)
    page_params._painting = True

    page_params.run = False

    assert patches == []
