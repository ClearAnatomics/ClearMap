"""
The metadata of the microscope give the overlap of the tiles in fractions of a pixel. The rigid alignment slices the
tiles with the overlaps and with the projection thickness made from them ('auto', the default): a fraction of a pixel
failed there ("slice indices must be integers"). The 'auto' overlaps are whole pixels, rounded as 2.1 did.
"""
import ClearMap.Alignment.Stitching.stitching_rigid as stitching_rigid
from tests.alignment.test_stitching_recovers_known_offsets import graph_library_in_python  # noqa: F401 (fixture)
from tests.pipeline_orchestrators.test_overlay_preview_auto_overlaps import (OME_OVERLAPS,
                                                                             tiled_channel)  # noqa: F401 (fixture)


def test_the_rigid_alignment_runs_with_the_auto_overlaps_of_the_metadata(experiment, tiled_channel, monkeypatch):
    depths_of_the_alignment = []
    align_layout_rigid_mip = stitching_rigid.align_layout_rigid_mip

    def align_recording_the_depth(layout, *, depth, **kwargs):
        depths_of_the_alignment.append(depth)
        return align_layout_rigid_mip(layout, depth=depth, **kwargs)
    monkeypatch.setattr(stitching_rigid, 'align_layout_rigid_mip', align_recording_the_depth)

    stitching = experiment.get_worker('stitching')

    stitching.align_channel_rigid(tiled_channel)

    assert depths_of_the_alignment == [[round(OME_OVERLAPS['X']), round(OME_OVERLAPS['Y']), None]]
    assert stitching.get_path('layout', channel=tiled_channel, asset_sub_type='aligned_axis').exists()
