from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix, diags
from physics.boundaries import boundary_weights


BARY = np.array([[1/3, 1/3, 1/3],
    [.05971587178977, .470142064105115, .470142064105115],
    [.470142064105115, .05971587178977, .470142064105115],
    [.470142064105115, .470142064105115, .05971587178977],
    [.797426985353087, .101286507323456, .101286507323456],
    [.101286507323456, .797426985353087, .101286507323456],
    [.101286507323456, .101286507323456, .797426985353087]])
QUAD = np.array([.225, .132394152788506, .132394152788506, .132394152788506,
                 .125939180544827, .125939180544827, .125939180544827])
QUAD /= QUAD.sum()


@dataclass
class Assembly:
    mass: object
    mass_consistent: object
    capacity_weights: np.ndarray
    conductivity: object
    operator: object
    robin: object
    robin_rhs: np.ndarray
    rhs: np.ndarray
    diagnostics: dict
    boundary_weights: dict
    flux_rhs: np.ndarray


def assemble(model, mesh):
    n = len(mesh.points)
    tri, grad = mesh.triangles, mesh.gradients
    xyz = np.einsum("qi,eid->eqd", BARY, mesh.points[tri])
    r = xyz[:, :, 0]
    weight = 2*np.pi*mesh.areas[:, None]*QUAD[None, :]*r
    cp = model.water.volumetric_capacity
    k = model.water.conductivity
    row = np.broadcast_to(tri[:, :, None], (len(tri), 3, 3)).ravel()
    col = np.broadcast_to(tri[:, None, :], (len(tri), 3, 3)).ravel()
    def sparse(local):
        return coo_matrix((local.ravel(), (row, col)), shape=(n, n)).tocsr()
    mass = sparse(cp*np.einsum("eq,qi,qj->eij", weight, BARY, BARY))
    weights = np.asarray(mass.sum(axis=1)).ravel()
    conductivity = sparse(k*np.einsum("eq,eid,ejd->eij", weight, grad, grad))
    effective_mass = diags(weights).tocsr()

    br, bc, bv = [], [], []
    robin_rhs = np.zeros(n)
    for side in ("wall", "top"):
        coefficient = model.exchange.coefficient(side)
        if coefficient == 0: continue
        for edge in mesh.edges[side]:
            endpoints = mesh.points[edge]
            length = np.linalg.norm(endpoints[1]-endpoints[0])
            local = np.zeros((2, 2))
            for q in (.5-.5/np.sqrt(3), .5+.5/np.sqrt(3)):
                shape = np.array([1-q, q])
                radius = shape@endpoints[:, 0]
                local += coefficient*2*np.pi*radius*length/2*np.outer(shape, shape)
            local = np.diag(local.sum(axis=1))
            for i in range(2):
                robin_rhs[edge[i]] += local[i].sum()*model.exchange.ambient
                for j in range(2):
                    br.append(edge[i]); bc.append(edge[j]); bv.append(local[i, j])
    robin = coo_matrix((bv, (br, bc)), shape=(n, n)).tocsr()
    boundary = {side: boundary_weights(mesh, side) for side in ("bottom", "wall", "top")}
    flux_rhs = boundary["bottom"]*model.heat_flux if model.bottom_mode == "power" else np.zeros(n)
    rhs = model.source*weights/cp+robin_rhs+flux_rhs
    diagnostics = dict(nodes=n, triangles=len(tri))
    return Assembly(effective_mass, mass, weights, conductivity,
                    (conductivity+robin).tocsr(),
                    robin, robin_rhs, rhs, diagnostics, boundary, flux_rhs)
