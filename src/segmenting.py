from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import label, affine_transform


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

def rotate_3d_volume(volume: np.typing.NDArray, angle_deg: int, axis: int, order: int, dtype: np.dtype) -> np.typing.NDArray:
    """
        rotate a 3d volume according to axis and degree of rotation angle

        parameters
        -----------
        volume: ndarray
            with shape of (X, Y, Z)

        angle_deg: int
            rotation angle in degrees

        axis: int
            axis of rotation

        order: int
            1 for probability map with type float
            0 for segmentation label with type of int or bool
    """
    if volume.ndim != 3:
        raise ValueError(
            f"Expected a 3D volume, got shape {volume.shape}"
        )

    theta = np.deg2rad(angle_deg)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    # Forward rotation matrix
    if axis == 0:  # X axis
        rotation = np.array([
            [1,     0,      0],
            [0, cos_t, -sin_t],
            [0, sin_t,  cos_t]
        ], dtype=np.float64)

    elif axis == 1:  # Y axis
        rotation = np.array([
            [ cos_t, 0, sin_t],
            [     0, 1,     0],
            [-sin_t, 0, cos_t]
        ], dtype=np.float64)

    elif axis == 2:  # Z axis
        rotation = np.array([
            [cos_t, -sin_t, 0],
            [sin_t,  cos_t, 0],
            [    0,      0, 1]
        ], dtype=np.float64)
    else:
        raise ValueError(f"axis is either 0, 1, 2 . got axis={axis}")

    # Rotation center in voxel coordinates
    center = (np.array(volume.shape, dtype=np.float64) - 1) / 2

    # scipy.ndimage.affine_transform uses output-to-input mapping.
    # Therefore, use the inverse rotation.
    inverse_rotation = rotation.T

    offset = center - inverse_rotation @ center

    # Homogeneous affine transformation matrix
    transform_matrix = np.eye(4, dtype=np.float64)
    transform_matrix[:3, :3] = inverse_rotation
    transform_matrix[:3, 3] = offset

    # Rotate probability map
    rotated_prob = affine_transform(
        volume.astype(dtype),
        matrix=transform_matrix[:3, :3],
        offset=transform_matrix[:3, 3],
        output_shape=volume.shape,
        order=order,
        mode="constant",
        cval=0.0,
        prefilter=False
    )

    return rotated_prob
