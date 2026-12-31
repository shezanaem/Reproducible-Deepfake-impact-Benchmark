"""
Face blend utilities for FaceXray BI (Blended Images) pipeline.
Creates convex hull masks and blending boundary maps from 81-point landmarks.
"""

import numpy as np
import cv2
from .warp import warp_mask


def get_5_keypoint(shape):
    """Extract 5 key facial points from 81-point landmarks."""
    def get_point(idx):
        return shape[idx]

    def center(pt1, pt2):
        return [(pt1[0] + pt2[0]) // 2, (pt1[1] + pt2[1]) // 2]

    leye = np.array(center(get_point(36), get_point(39)), dtype=int).reshape(-1, 2)
    reye = np.array(center(get_point(45), get_point(42)), dtype=int).reshape(-1, 2)
    nose = np.array(get_point(30), dtype=int).reshape(-1, 2)
    lmouth = np.array(get_point(48), dtype=int).reshape(-1, 2)
    rmouth = np.array(get_point(54), dtype=int).reshape(-1, 2)

    return np.concatenate([leye, reye, nose, lmouth, rmouth], axis=0)


def get_boundary(mask):
    """Compute blending boundary from mask using 4*x*(1-x) formula."""
    if len(mask.shape) == 3:
        mask = mask[:, :, 0]
    mask = cv2.GaussianBlur(mask, (3, 3), 0)
    boundary = mask / 255.0
    boundary = 4 * boundary * (1.0 - boundary)
    return boundary


def blur_mask(mask):
    """Apply random Gaussian blur to mask."""
    blur_k = 2 * np.random.randint(1, 10) - 1
    mask = cv2.GaussianBlur(mask, (blur_k, blur_k), 0)
    return mask


def get_hull_mask(img, shape, mtype='hull'):
    """Generate convex hull mask from landmarks with various region types."""
    if mtype == 'normal-hull':
        landmarks = np.array(shape)
        hull = cv2.convexHull(landmarks)
        hull = hull.astype(int)
        hull_mask = np.zeros_like(img)
        cv2.fillPoly(hull_mask, [hull], (255, 255, 255))
        return hull_mask

    elif mtype == 'inner-hull':
        landmarks = np.array(shape[17:])
        hull = cv2.convexHull(landmarks)
        hull = hull.astype(int)
        hull_mask = np.zeros_like(img)
        cv2.fillPoly(hull_mask, [hull], (255, 255, 255))
        return hull_mask

    elif mtype == 'inner-hull-no-eyebrow':
        landmarks = np.array(shape[27:])
        hull = cv2.convexHull(landmarks)
        hull = hull.astype(int)
        hull_mask = np.zeros_like(img)
        cv2.fillPoly(hull_mask, [hull], (255, 255, 255))
        return hull_mask

    elif mtype == 'mouth-hull':
        landmarks = shape[2:15]
        landmarks = np.concatenate([landmarks, shape[29].reshape(1, -1)], axis=0)
        hull = cv2.convexHull(landmarks)
        hull = hull.astype(int)
        hull_mask = np.zeros_like(img)
        cv2.fillPoly(hull_mask, [hull], (255, 255, 255))
        return hull_mask

    elif mtype == 'whole-hull':
        face_height = shape[9][1] - shape[22][1]
        landmarks = []
        for i in range(27):
            lmk = shape[i].copy()
            if 5 <= i <= 11:
                lmk[1] = max(0, lmk[1] + 15)
            if 18 <= i <= 26:
                lmk[1] = max(0, lmk[1] - face_height // 4)
            landmarks.append(lmk)

        landmarks = np.array(landmarks, dtype=np.int32)
        hull = cv2.convexHull(landmarks)
        hull = np.reshape(hull, (1, -1, 2))
        hull_mask = np.zeros_like(img)
        cv2.fillPoly(hull_mask, [hull], (255, 255, 255))
        return hull_mask

    return np.zeros_like(img)


def get_mask(shape, img, std=20, deform=True):
    """
    Generate a face mask from landmarks with random type selection and optional deformation.
    
    Args:
        shape: (81, 2) landmarks array
        img: face image (H, W, C)
        std: standard deviation for warp deformation
        deform: whether to apply random deformation
    
    Returns:
        mask: (H, W) single-channel mask, values 0 or 255
    """
    mask_type = [
        'normal-hull',
        'inner-hull',
        'inner-hull-no-eyebrow',
        'mouth-hull',
        'whole-hull'
    ]
    max_mask = get_hull_mask(img, shape, 'whole-hull')[:, :, 0]  # single-channel

    if deform:
        mtype = mask_type[np.random.randint(len(mask_type))]
        mask = get_hull_mask(img, shape, mtype)[:, :, 0]  # single-channel

        # Random deform (piecewise affine on single-channel for speed)
        if np.random.rand() < 0.9:
            mask = warp_mask(mask, std=std)
    else:
        mask = max_mask.copy()

    # Restrict mask range
    mask = mask * (max_mask // 255)

    # Random blur
    if deform and np.random.rand() < 0.9:
        mask = blur_mask(mask)

    return mask
