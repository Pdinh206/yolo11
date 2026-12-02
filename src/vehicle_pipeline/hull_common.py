# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
"""Identical normalization and geometry features for all hull algorithms."""
import math
import sys
import numpy as np
from .quickhull import findOrthogonalConvexHull
from .OGraham import o_graham
from .obeta_graham import graham_hull

# Góc thường dùng -> vector hướng nguyên (v1, v2), cot(beta) = v1/v2, để tính chính xác bằng số nguyên.
EXACT_DIRECTIONS = {90.0: (0, 1), 45.0: (1, 1), 135.0: (-1, 1)}

# The recursive QuickHull goes one level deeper per staircase vertex; large
# masks with many hull vertices would exceed Python's default limit of 1000.
sys.setrecursionlimit(max(sys.getrecursionlimit(), 100000))


def normalize_hull(points):
    p = np.asarray(points, dtype=np.int32).reshape(-1, 2)
    if not len(p):
        return p
    p = p[np.r_[True, np.any(p[1:] != p[:-1], axis=1)]]
    if len(p) > 1 and not np.array_equal(p[0], p[-1]):
        p = np.vstack([p, p[0]])
    return p


def obeta_polygon(points, beta_deg=45.0):
    """Connected O_beta-hull of image points as one closed polygon, plus the algorithm's result.

    beta_deg is the angle seen on screen, counterclockwise from the x-axis (image y points down, so
    the points are flipped to y-up first). The ring follows the four staircases:
    reversed F_++ (right -> top), F_-+ (top -> left), reversed F_-- (left -> bottom),
    F_+- (bottom -> right). When res['unique'] is False the connected hull is not unique and
    the staircases cross, so the ring may self-intersect.
    """
    p = np.unique(np.asarray(points, dtype=np.int64).reshape(-1, 2), axis=0)
    if not len(p):
        return np.empty((0, 2)), None
    if not 0 < beta_deg < 180:
        raise ValueError('beta must lie in (0, 180) degrees')
    beta = EXACT_DIRECTIONS.get(float(beta_deg), math.radians(beta_deg))
    up = p * np.array([1, -1])
    res = graham_hull(up, beta)
    st = {k: np.asarray(v, dtype=float) for k, v in res['staircases'].items()}
    ring = np.vstack([st['++'][::-1], st['-+'], st['--'][::-1], st['+-']]) * [1, -1]
    return ring, res


def compute_hull(points, algorithm, beta=45.0):
    p = np.unique(np.asarray(points, dtype=np.int32).reshape(-1, 2), axis=0)
    if algorithm == 'obeta':
        ring, _ = obeta_polygon(p, beta)
        return normalize_hull(np.rint(ring))
    if len(p) < 2:
        return normalize_hull(p)
    if len(p) < 4 and algorithm in ('quickhull', 'ograham'):
        # Too few points for the recursive variant's guard; both methods share
        # this branch so that every returned edge stays axis-parallel.
        return normalize_hull(o_graham(p))
    if algorithm == 'quickhull':
        return normalize_hull(findOrthogonalConvexHull(list(map(tuple, p.tolist()))))
    if algorithm == 'ograham':
        return normalize_hull(o_graham(p))
    raise ValueError(f'Unknown algorithm: {algorithm}')


def extract_vector_features(hull, bbox):
    p = np.asarray(hull, dtype=np.float64).reshape(-1, 2)
    if len(p) < 3:
        return 0.0, 0.0, 0.0, len(p)
    if np.array_equal(p[0], p[-1]):
        p = p[:-1]
    x, y = p.T
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    perimeter = np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1).sum()
    bbox_area = max(1.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
    return float(area), float(perimeter), float(area / bbox_area), len(p)
