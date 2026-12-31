"""
Face swap using 3D Delaunay triangulation warp.
Adapted from https://github.com/wuhuikai/FaceSwap
"""

import cv2
import numpy as np
import scipy.spatial as spatial


def bilinear_interpolate(img, coords):
    """Bilinear interpolation over image channels."""
    int_coords = np.int32(coords)
    x0, y0 = int_coords
    h, w = img.shape[:2]
    x0 = np.clip(x0, 0, w - 2)
    y0 = np.clip(y0, 0, h - 2)
    dx, dy = coords - np.array([x0, y0])

    q11 = img[y0, x0]
    q21 = img[y0, x0 + 1]
    q12 = img[y0 + 1, x0]
    q22 = img[y0 + 1, x0 + 1]

    btm = q21.T * dx + q11.T * (1 - dx)
    top = q22.T * dx + q12.T * (1 - dx)
    inter_pixel = top * dy + btm * (1 - dy)

    return inter_pixel.T


def grid_coordinates(points):
    """Generate (x, y) grid coordinates within the ROI of supplied points."""
    xmin = np.min(points[:, 0])
    xmax = np.max(points[:, 0]) + 1
    ymin = np.min(points[:, 1])
    ymax = np.max(points[:, 1]) + 1

    return np.asarray([(x, y) for y in range(ymin, ymax)
                       for x in range(xmin, xmax)], np.uint32)


def process_warp(src_img, result_img, tri_affines, dst_points, delaunay):
    """Warp each triangle from src_image within the ROI of the destination image."""
    roi_coords = grid_coordinates(dst_points)
    roi_tri_indices = delaunay.find_simplex(roi_coords)
    h, w = result_img.shape[:2]

    for simplex_index in range(len(delaunay.simplices)):
        coords = roi_coords[roi_tri_indices == simplex_index]
        num_coords = len(coords)
        if num_coords == 0:
            continue
        out_coords = np.dot(tri_affines[simplex_index],
                            np.vstack((coords.T, np.ones(num_coords))))
        x, y = coords.T
        x = np.clip(x, 0, w - 1)
        y = np.clip(y, 0, h - 1)
        result_img[y, x] = bilinear_interpolate(src_img, out_coords)


def triangular_affine_matrices(vertices, src_points, dst_points):
    """Calculate affine transformation matrix for each triangle."""
    ones = [1, 1, 1]
    for tri_indices in vertices:
        src_tri = np.vstack((src_points[tri_indices, :].T, ones))
        dst_tri = np.vstack((dst_points[tri_indices, :].T, ones))
        mat = np.dot(src_tri, np.linalg.inv(dst_tri))[:2, :]
        yield mat


def warp_image_3d(src_img, src_points, dst_points, dst_shape, dtype=np.uint8):
    """Warp source image onto destination shape using Delaunay triangulation."""
    rows, cols = dst_shape[:2]
    result_img = np.zeros((rows, cols, 3), dtype=dtype)

    # Clip points to image bounds
    src_points = np.clip(src_points.astype(np.int32), 0, [cols - 1, rows - 1])
    dst_points = np.clip(dst_points.astype(np.int32), 0, [cols - 1, rows - 1])

    delaunay = spatial.Delaunay(dst_points)
    tri_affines = np.asarray(list(triangular_affine_matrices(
        delaunay.simplices, src_points, dst_points)))

    process_warp(src_img, result_img, tri_affines, dst_points, delaunay)

    return result_img
