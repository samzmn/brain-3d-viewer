from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import label


def large_connected_component(mask: np.ndarray, min_size: int = 10000) -> np.ndarray:
    labeled, ncomp = label(mask)

    final_mask = np.zeros_like(
        mask,
        dtype=np.uint8
    )

    for i in range(1, ncomp + 1):
        component = labeled == i

        if component.sum() >= min_size:
            final_mask[component] = 1

    return final_mask

def edema_percentile_mask(
    flair: np.ndarray,
    brain_mask: np.ndarray,
    percentile: float = 97.0,
    keep_largest_components: bool = True,
    component_min_size: int = 10_000,
) -> np.ndarray:
    """
    Generate edema candidate mask using a percentile threshold.

    Parameters
    ----------
    percentile : float
        Usually between 95 and 99.
    """
    brain_voxels = flair[brain_mask == 1]

    threshold = np.percentile(
        brain_voxels,
        percentile
    )

    edema_mask = (
        (flair >= threshold) &
        (brain_mask == 1)
    )

    edema_mask = edema_mask.astype(np.uint8)

    # print(f"Voxels before largest components: {edema_mask.sum()}")
    if keep_largest_components:
        edema_mask = large_connected_component(edema_mask, min_size=component_min_size)
    # print(f"Percentile: {percentile}")
    # print(f"Threshold : {threshold:.3f}")
    # print(f"Voxels    : {edema_mask.sum()}")

    return edema_mask

def lesion_percentile_mask(
    adc: np.ndarray,
    brain_mask: np.ndarray,
    percentile: int = 5,
    keep_largest_components: bool = True,
    component_min_size: int = 10_000,
) -> np.ndarray:
    brain_voxels = adc[brain_mask == 1]

    threshold = np.percentile(
        brain_voxels,
        percentile
    )

    lesion_mask = (
        (adc <= threshold)
        & (brain_mask == 1)
    )

    lesion_mask = lesion_mask.astype(np.uint8)

    # print(f"Voxels before largest components: {lesion_mask.sum()}")
    if keep_largest_components:
        lesion_mask = large_connected_component(lesion_mask, min_size=component_min_size)
    
    # print(f"Percentile: {percentile}")
    # print(f"Threshold : {threshold:.3f}")
    # print(f"Voxels    : {lesion_mask.sum()}")

    return lesion_mask

def shift_prob_map(prob, dx, dy, dz):
    out = np.zeros_like(prob)

    src_x = slice(max(0, -dx), prob.shape[0] - max(0, dx))
    src_y = slice(max(0, -dy), prob.shape[1] - max(0, dy))
    src_z = slice(max(0, -dz), prob.shape[2] - max(0, dz))

    dst_x = slice(max(0, dx), prob.shape[0] - max(0, -dx))
    dst_y = slice(max(0, dy), prob.shape[1] - max(0, -dy))
    dst_z = slice(max(0, dz), prob.shape[2] - max(0, -dz))

    out[dst_x, dst_y, dst_z] = prob[src_x, src_y, src_z]
    return out
