"""
Face alignment using 5-keypoint Umeyama transform.
"""

import numpy as np
from .umeyama import umeyama
from .face_blend import get_5_keypoint


def get_align_mat_new(src_lmk, tgt_lmk, size=256, should_align_eyes=False):
    """
    Compute 2x3 affine alignment matrix from source to target landmarks
    using 5 key facial points and Umeyama similarity transform.
    """
    mat = umeyama(get_5_keypoint(src_lmk), get_5_keypoint(tgt_lmk), True)[0:2]
    return mat
