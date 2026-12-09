from dataclasses import dataclass
import numpy as np


@dataclass
class Mesh:
    points: np.ndarray
    triangles: np.ndarray
    areas: np.ndarray
    gradients: np.ndarray
    edges: dict


def generate(model):
    r, z = np.meshgrid(np.linspace(0, model.radius, model.nr+1),
                       np.linspace(0, model.height, model.nz+1))
    points = np.column_stack((r.ravel(), z.ravel()))
    triangles = []
    for k in range(model.nz):
        for j in range(model.nr):
            a = k*(model.nr+1)+j
            b, c, d = a+1, a+model.nr+1, a+model.nr+2

            triangles.extend(((a, b, d), (a, d, c)) if (j+k)%2 == 0 else ((a, b, c), (b, d, c)))
    triangles = np.asarray(triangles, dtype=int)
    xyz = points[triangles]
    twice = ((xyz[:, 1, 0]-xyz[:, 0, 0])*(xyz[:, 2, 1]-xyz[:, 0, 1])
             -(xyz[:, 2, 0]-xyz[:, 0, 0])*(xyz[:, 1, 1]-xyz[:, 0, 1]))
    gradients = np.empty((len(triangles), 3, 2))
    gradients[:, :, 0] = (xyz[:, [1, 2, 0], 1]-xyz[:, [2, 0, 1], 1])/twice[:, None]
    gradients[:, :, 1] = (xyz[:, [2, 0, 1], 0]-xyz[:, [1, 2, 0], 0])/twice[:, None]
    bottom = np.column_stack((np.arange(model.nr), np.arange(1, model.nr+1)))
    top = bottom + model.nz*(model.nr+1)
    wall_nodes = np.arange(model.nz+1)*(model.nr+1)+model.nr
    wall = np.column_stack((wall_nodes[:-1], wall_nodes[1:]))
    return Mesh(points, triangles, twice/2, gradients, dict(bottom=bottom, top=top, wall=wall))
