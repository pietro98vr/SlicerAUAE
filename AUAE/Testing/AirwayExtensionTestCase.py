"""Headless tests for the AirwayExtension array logic.

These exercise the interface-free NumPy geometry (head-envelope decomposition, sinus recovery,
cephalostat-bubble removal, inferior extension and its padded merge, and the separable RAS
field). They need neither the nnU-Net model nor a GPU. Run them from the module self test
(SlicerPythonTestRunner) or directly in Slicer's Python console.
"""

import os
import sys

import numpy as np
import pytest

pytest.importorskip("scipy")  # the air envelope needs scipy.ndimage

# Make AUAELib importable when pytest collects this file on its own.
_AUAE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AUAE_DIR not in sys.path:
    sys.path.insert(0, _AUAE_DIR)

from AUAELib import AirwayExtension as AE  # noqa: E402

SPACING = 0.5
VOXEL_MM3 = SPACING ** 3
# A -> +J affine (anterior grows with the J axis), spacing 0.5 mm, identity axes.
IJK_TO_RAS = np.diag([SPACING, SPACING, SPACING, 1.0])


def _phantom():
    """A solid head with an enclosed airway tube, a large sinus, and a small bubble."""
    shape = (50, 70, 70)
    vol = np.full(shape, -1000.0, np.float32)
    vol[8:44, 12:60, 12:60] = 50.0                      # head (tissue)
    airway = np.zeros(shape, np.uint8)
    vol[10:42, 33:39, 33:39] = -1000.0                  # airway tube (enclosed)
    airway[10:42, 33:39, 33:39] = 1
    sinus = np.zeros(shape, bool)
    vol[12:22, 46:58, 28:50] = -1000.0                  # 10*12*22 = 2640 vox -> 330 mm^3 (> 250)
    sinus[12:22, 46:58, 28:50] = True
    bubble = np.zeros(shape, bool)
    vol[14:20, 46:52, 52:58] = -1000.0                  # 6*6*6 = 216 vox -> 27 mm^3 (< 250)
    bubble[14:20, 46:52, 52:58] = True
    return vol, airway, sinus, bubble


def test_ras_ramps_match_affine():
    rng = np.random.default_rng(0)
    aff = np.eye(4)
    aff[:3, :3] = rng.normal(size=(3, 3))
    aff[:3, 3] = rng.normal(size=3)
    shape = (7, 9, 11)
    offset, kRamp, jRamp, iRamp = AE._rasRamps(shape, aff, 1)
    worst = 0.0
    for _ in range(200):
        k, j, i = (int(rng.integers(n)) for n in shape)
        ras = aff @ np.array([i, j, k, 1.0])
        worst = max(worst, abs(ras[1] - (offset + kRamp[k] + jRamp[j] + iRamp[i])))
    assert worst < 1e-9


def test_extension_fills_inside_the_field_of_view_first():
    volumeNode = _makeVolumeNode((40, 40, 40), SPACING)
    try:
        airway = np.zeros((40, 40, 40), np.uint8)
        airway[10:35, 18:22, 18:22] = 1          # 10 empty slices below the inferior end
        extended, _ijk, (side, nout) = AE.extendBinaryArray(airway, volumeNode, 3.0)  # 6 slices
        assert (side, nout) == ("min", 0)        # the request fits inside the scan
        assert extended.shape == airway.shape
        assert extended[4:10, 18:22, 18:22].all()    # the gap is filled with the edge slice
        assert not extended[:4].any()                # and nothing beyond the requested length
        assert np.array_equal(extended[10:], airway[10:])
    finally:
        import slicer
        slicer.mrmlScene.RemoveNode(volumeNode)


def test_sinus_recovered_and_bubble_removed():
    vol, airway, sinus, bubble = _phantom()
    thr = AE._airThresholdFromAirway(vol, airway)
    sealed = AE._sealedHeadMask(vol, thr, (SPACING, SPACING, SPACING))
    air = vol <= thr
    internal = AE.computeInternalAirCavities(air, sealed, airway, VOXEL_MM3,
                                             minRegionMm3=AE.DEFAULT_MIN_INTERNAL_AIR_MM3).astype(bool)
    assert internal[sinus].all()                 # the sinus is fully recovered
    assert not internal[bubble].any()            # the cephalostat bubble is dropped
    assert not internal[airway > 0].any()        # the airway is not double-counted


def test_external_air_excludes_internal_and_airway():
    vol, airway, sinus, bubble = _phantom()
    thr = AE._airThresholdFromAirway(vol, airway)
    sealed = AE._sealedHeadMask(vol, thr, (SPACING, SPACING, SPACING))
    air = vol <= thr
    external = AE.computeExternalAirMask(air, airway, sealed, IJK_TO_RAS, VOXEL_MM3).astype(bool)
    assert external.sum() > 0
    assert not external[sinus].any()             # frontal sinus never leaks outside
    assert not external[bubble].any()
    assert not external[airway > 0].any()
    assert not external[sealed].any()            # everything kept is outside the head envelope


def test_extension_returns_pad_info_and_merges_airway_only():
    volumeNode = _makeVolumeNode((40, 40, 40), SPACING)
    try:
        airway = np.zeros((40, 40, 40), np.uint8)
        airway[5:35, 18:22, 18:22] = 1           # inferior end at K = 5 (min side)
        companion = np.zeros((40, 40, 40), np.uint8)
        companion[10:20, 5:9, 5:9] = 1           # a lower blob to stand in for external air
        extended, ijk, pad = AE.extendBinaryArray(airway, volumeNode, 10.0)
        padded = AE._padCompanionToExtendedGrid(companion, pad)
        side, nout = pad
        assert side == "min" and nout > 0
        assert extended.shape == padded.shape
        newSlices = slice(0, nout)
        assert extended[newSlices].sum() > 0     # the airway edge is replicated into the new slices
        assert padded[newSlices].sum() == 0      # the companion is only padded, never replicated
    finally:
        import slicer
        slicer.mrmlScene.RemoveNode(volumeNode)


def _airwayAndLowerExternalAir():
    """Airway ending at K = 15 and an 'external air' block reaching further down, to K = 3."""
    shape = (40, 40, 40)
    airway = np.zeros(shape, bool)
    airway[15:35, 18:22, 18:22] = True
    external = np.zeros(shape, bool)
    external[3:30, 30:38, 10:30] = True          # anterior, lower than the airway
    return airway, external


def _extendedMask(node, volumeNode):
    """Export every segment of node as one mask on its own (extended) grid; also the segment names."""
    import slicer
    segmentation = node.GetSegmentation()
    names = [segmentation.GetNthSegment(i).GetName() for i in range(segmentation.GetNumberOfSegments())]
    labelmap = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", "auae_test_out")
    try:
        slicer.modules.segmentations.logic().ExportAllSegmentsToLabelmapNode(
            node, labelmap, slicer.vtkSegmentation.EXTENT_UNION_OF_SEGMENTS
        )
        return slicer.util.arrayFromVolume(labelmap) > 0, AE.volumeIJKToRASArray(labelmap), names
    finally:
        slicer.mrmlScene.RemoveNode(labelmap)


def _rasS(ijkToRAS, k):
    return float((ijkToRAS @ np.array([0.0, 0.0, float(k), 1.0]))[2])


def test_extension_of_merged_segment_extends_the_airway_only():
    import slicer
    volumeNode = _makeVolumeNode((40, 40, 40), SPACING)
    nodes = [volumeNode]
    try:
        airway, external = _airwayAndLowerExternalAir()
        ijk = AE.volumeIJKToRASArray(volumeNode)
        merged = AE._buildAirwaySegmentation(airway | external, ijk, "auae_test_merged")
        nodes.append(merged)
        AE._recordMergedExternalAir(merged, external, ijk)
        nodes.append(slicer.mrmlScene.GetNodeByID(merged.GetAttribute(AE.MERGED_EXTERNAL_AIR_ATTRIBUTE)))

        extended = AE.extendSegmentation(merged, volumeNode, {"lengthMm": 10.0})  # 20 slices
        nodes.append(extended)
        mask, outIJK, names = _extendedMask(extended, volumeNode)
        assert names == [AE.AIRWAY_SEGMENT_NAME]
        assert extended.GetAttribute(AE.MERGED_EXTERNAL_AIR_ATTRIBUTE)  # a later re-run still knows

        # Below the external air (S < its bottom), only the airway cross-section may appear.
        externalBottomS = _rasS(ijk, 3)
        below = [k for k in range(mask.shape[0]) if _rasS(outIJK, k) < externalBottomS - 1e-6]
        assert below, "the extension should reach below the external air"
        for k in below:
            # The 4x4 airway section; replicating the merged edge slice would give the 8x20 air block.
            # (The export is cropped to the segments' extent, so only counts are compared here.)
            assert mask[k].sum() == 16
    finally:
        for node in nodes:
            if node is not None:
                slicer.mrmlScene.RemoveNode(node)


def test_extension_keeps_a_separate_external_air_segment_unchanged():
    import slicer
    volumeNode = _makeVolumeNode((40, 40, 40), SPACING)
    nodes = [volumeNode]
    try:
        airway, external = _airwayAndLowerExternalAir()
        ijk = AE.volumeIJKToRASArray(volumeNode)
        node = AE._buildAirwaySegmentation(airway, ijk, "auae_test_separate")
        nodes.append(node)
        AE._addExternalAirSegment(node, external, ijk)

        extended = AE.extendSegmentation(node, volumeNode, {"lengthMm": 10.0})
        nodes.append(extended)
        _mask, _ijk, names = _extendedMask(extended, volumeNode)
        assert names == [AE.AIRWAY_SEGMENT_NAME, AE.EXTERNAL_AIR_SEGMENT_NAME]
        segmentation = extended.GetSegmentation()
        externalId = segmentation.GetSegmentIdBySegmentName(AE.EXTERNAL_AIR_SEGMENT_NAME)
        airwayId = segmentation.GetSegmentIdBySegmentName(AE.AIRWAY_SEGMENT_NAME)
        externalOut = slicer.util.arrayFromSegmentBinaryLabelmap(extended, externalId, volumeNode) > 0
        airwayOut = slicer.util.arrayFromSegmentBinaryLabelmap(extended, airwayId, volumeNode) > 0
        assert np.array_equal(externalOut, external)  # the external air is carried over as is
        assert airwayOut[5:15, 18:22, 18:22].all()    # the airway filled the in-FOV gap below K = 15
        assert not airwayOut[:, 30:38].any()          # and never took in the external air
    finally:
        for node in nodes:
            slicer.mrmlScene.RemoveNode(node)


def test_immediate_extension_with_merged_external_air_extends_the_airway_only():
    """'Apply airway extension immediately': extend first, then merge the external air."""
    import slicer
    vol, airway, _sinus, _bubble = _phantom()
    volumeNode = _makeVolumeNode(vol.shape, SPACING)
    slicer.util.updateVolumeFromArray(volumeNode, vol)
    nodes = [volumeNode]
    try:
        ijk = AE.volumeIJKToRASArray(volumeNode)
        raw = AE._buildAirwaySegmentation(airway, ijk, "auae_test_raw")
        nodes.append(raw)
        options = {"segmentExternalAir": True, "mergeExternalAir": True, "extend": True, "lengthMm": 10.0}
        result = AE.postprocessSegmentation(raw, volumeNode, options)
        nodes.append(result)
        mask, outIJK, names = _extendedMask(result, volumeNode)
        assert names == [AE.AIRWAY_SEGMENT_NAME]
        assert mask.sum() > airway.sum() + 20 * 36    # the external air really was merged in
        # The external air reaches the bottom of the scan (K = 0) in this phantom: in the slices
        # added beyond it, only the 6x6 airway section may appear.
        beyond = [k for k in range(mask.shape[0]) if _rasS(outIJK, k) < _rasS(ijk, 0) - 1e-6]
        assert beyond, "the extension should go past the scanned volume"
        for k in beyond:
            assert mask[k].sum() == 36
    finally:
        for node in nodes:
            slicer.mrmlScene.RemoveNode(node)


def test_remove_small_islands_and_keep_largest():
    a = np.zeros((20, 20, 20), np.uint8)
    a[2:10, 2:10, 2:10] = 1                       # big component
    a[15, 15, 15] = 1                             # single-voxel speck
    largest = AE.keepLargestConnectedComponent(a)
    assert largest[15, 15, 15] == 0 and largest[2:10, 2:10, 2:10].all()
    cleaned = AE.removeSmallIslands(a, minSizeMm3=10.0, voxelVolumeMm3=1.0)
    assert cleaned[15, 15, 15] == 0 and cleaned[2:10, 2:10, 2:10].all()


def _makeVolumeNode(shape, spacing):
    import slicer
    node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "auae_test_ref")
    slicer.util.updateVolumeFromArray(node, np.zeros(shape, np.int16))
    node.SetSpacing(spacing, spacing, spacing)
    return node
