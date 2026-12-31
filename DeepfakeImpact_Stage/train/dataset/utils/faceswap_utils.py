"""
Face swap utility functions: alpha blending and color transfer.
"""

import numpy as np
import cv2


def AlphaBlend(foreground, background, alpha):
    """Alpha blend foreground onto background using alpha mask."""
    foreground = foreground.astype(float)
    background = background.astype(float)
    alpha = alpha.astype(float) / 255.0
    if len(alpha.shape) < 3:
        alpha = np.expand_dims(alpha, 2)
    out = alpha * foreground + (1.0 - alpha) * background
    return np.clip(out, 0, 255).astype(np.uint8)


def colorTransfer(src_, dst_, mask):
    """Transfer color statistics from src to dst within mask region."""
    src = dst_
    dst = src_
    transferredDst = np.copy(dst)
    maskIndices = np.where(mask != 0)

    if len(maskIndices[0]) == 0:
        return transferredDst

    maskedSrc = src[maskIndices[0], maskIndices[1]].astype(np.int32)
    maskedDst = dst[maskIndices[0], maskIndices[1]].astype(np.int32)
    meanSrc = np.mean(maskedSrc, axis=0)
    meanDst = np.mean(maskedDst, axis=0)
    maskedDst = maskedDst - meanDst + meanSrc
    maskedDst = np.clip(maskedDst, 0, 255)
    transferredDst[maskIndices[0], maskIndices[1]] = maskedDst

    return transferredDst
