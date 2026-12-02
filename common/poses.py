"""Pose conventions (docs/DATA_CONTRACT.md §2).

The contract stores every pose as a 4x4 camera-to-world matrix in the
Blender/NeRF convention, exactly like MAD's transforms.json:
x right, y up, the camera looks along -z.

The renderer works in the OpenCV/COLMAP convention (y down, camera looks
along +z); pose_estimation.py converts with ``c2w[:3, 1:3] *= -1``.

SplatPose does not refine the camera: the camera stays at the coarse pose and
the Gaussian cloud is moved by (R_obj, T_obj) from ``camera_transf()``, applied
as ``xyz @ R_obj + T_obj``. Use ``splatpose_to_c2w`` to turn that into the
equivalent camera pose before saving it.
"""
import numpy as np

_FLIP_YZ = np.diag([1.0, -1.0, -1.0, 1.0])


def blender_to_opencv(c2w: np.ndarray) -> np.ndarray:
    """Camera-to-world, Blender/NeRF -> OpenCV/COLMAP (flips the camera's y and z axes)."""
    return np.asarray(c2w, dtype=np.float64) @ _FLIP_YZ


def opencv_to_blender(c2w: np.ndarray) -> np.ndarray:
    """Camera-to-world, OpenCV/COLMAP -> Blender/NeRF (the same flip, it is an involution)."""
    return np.asarray(c2w, dtype=np.float64) @ _FLIP_YZ


def splatpose_to_c2w(c2w_coarse: np.ndarray, R_obj: np.ndarray, T_obj: np.ndarray) -> np.ndarray:
    """Equivalent camera pose of a SplatPose refinement.

    c2w_coarse: coarse pose (Blender c2w) the camera was fixed to.
    R_obj, T_obj: output of camera_transf(), applied to the cloud as xyz @ R_obj + T_obj.
    Returns the Blender c2w that renders the untransformed cloud identically.
    """
    w2c = np.linalg.inv(blender_to_opencv(c2w_coarse))
    move = np.eye(4)
    move[:3, :3] = np.asarray(R_obj, dtype=np.float64).T   # row-vector xyz @ R == column R.T @ xyz
    move[:3, 3] = np.asarray(T_obj, dtype=np.float64).reshape(3)
    return opencv_to_blender(np.linalg.inv(w2c @ move))


def rotation_error(c2w_a: np.ndarray, c2w_b: np.ndarray) -> float:
    """Geodesic angle in radians between two camera rotations (Eq. 8 of the paper)."""
    r = np.asarray(c2w_a)[:3, :3].T @ np.asarray(c2w_b)[:3, :3]
    cos = np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.arccos(cos))


def translation_error(c2w_a: np.ndarray, c2w_b: np.ndarray) -> float:
    """Euclidean distance between the two camera centers."""
    return float(np.linalg.norm(np.asarray(c2w_a)[:3, 3] - np.asarray(c2w_b)[:3, 3]))


def axis_angle_to_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues' formula (Eq. 4 of the paper)."""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def perturb_c2w(c2w: np.ndarray, max_rot_deg: float, max_trans: float, rng: np.random.Generator):
    """Small random pose error, used for the jittered reference (ref_jitter.png).

    Rotates the camera around its own center by up to max_rot_deg and moves the
    center by up to max_trans (scene units). Returns (new_c2w, rot_deg, trans).
    """
    rot_deg = float(rng.uniform(0.0, max_rot_deg))
    trans = float(rng.uniform(0.0, max_trans))
    axis = rng.normal(size=3)
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    out = np.array(c2w, dtype=np.float64)
    out[:3, :3] = axis_angle_to_matrix(axis, np.deg2rad(rot_deg)) @ out[:3, :3]
    out[:3, 3] = out[:3, 3] + trans * direction
    return out, rot_deg, trans
