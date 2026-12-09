from dataclasses import dataclass


@dataclass
class HeatExchange:
    enabled: bool = True
    ambient: float = 20.
    wall_coefficient: float = 6.
    top_coefficient: float = 12.

    def coefficient(self, side):
        if not self.enabled:
            return 0.
        return self.wall_coefficient if side == "wall" else self.top_coefficient


def boundary_weights(mesh, side):
    import numpy as np
    weights = np.zeros(len(mesh.points))
    for edge in mesh.edges[side]:
        points = mesh.points[edge]
        length = np.linalg.norm(points[1]-points[0])
        for q in (.5-.5/np.sqrt(3), .5+.5/np.sqrt(3)):
            shape = np.array([1-q, q])
            weights[edge] += np.pi*length*(shape@points[:, 0])*shape
    return weights
