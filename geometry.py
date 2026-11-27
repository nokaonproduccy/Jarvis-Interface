import math

import numpy as np

VERTICES = np.array([
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
], dtype=float)
FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
         (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5))


def rotation_matrix(pitch, yaw):
    a, b = math.cos(pitch), math.sin(pitch)
    c, d = math.cos(yaw), math.sin(yaw)
    return np.array([[c, d*b, d*a], [0, a, -b], [-d, c*b, c*a]])


def project(points, center, radius):
    points = np.asarray(points)
    factor = 5 / (5 - points[:, 2])
    return np.column_stack((center[0] + points[:, 0] * radius * factor,
                            center[1] - points[:, 1] * radius * factor))
