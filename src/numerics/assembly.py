from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from physics.flow import Circulation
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
    convection: object
    stabilization: object
    operator: object
    robin: object
    robin_rhs: np.ndarray
    rhs: np.ndarray
    flow: Circulation
    diagnostics: dict
    boundary_weights: dict
    flux_rhs: np.ndarray


def _conservative_convection(raw, triangles):
    c = .5*(raw-raw.T)
    pairs = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    a, b = pairs.T
    n = c.shape[0]
    lap = coo_matrix((np.r_[np.ones(len(a)), np.ones(len(a)), -np.ones(len(a)), -np.ones(len(a))],
                     (np.r_[a, b, a, b], np.r_[a, b, b, a])), shape=(n, n)).tocsc()
    imbalance = np.asarray(c.sum(axis=1)).ravel()
    potential = np.zeros(n)
    potential[1:] = spsolve(lap[1:, 1:], imbalance[1:])
    correction = potential[b]-potential[a]
    edge = coo_matrix((np.r_[correction, -correction], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    return (c+edge).tocsr(), float(np.linalg.norm(correction))


def monotone_diffusion(matrix):
    positive = matrix.maximum(matrix.T).tocsr()
    positive.setdiag(0)
    positive.data = np.maximum(positive.data, 0)
    positive.eliminate_zeros()
    return diags(np.asarray(positive.sum(axis=1)).ravel())-positive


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
    flow = Circulation(model)
    velocity = flow.velocity(xyz[:, :, 0], xyz[:, :, 1])
    adv = np.einsum("eqd,ejd->eqj", velocity, grad)
    raw_c = sparse(cp*np.einsum("eq,qi,eqj->eij", weight, BARY, adv))
    convection, correction_norm = _conservative_convection(raw_c, tri)
    speed = np.linalg.norm(velocity, axis=2)
    h = np.sqrt(2*mesh.areas)[:, None]
    effective_mass = diags(weights).tocsr()
    internal = conductivity+convection
    stabilization = monotone_diffusion(internal)
    internal = internal+stabilization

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
    pe = speed*h/(2*model.water.diffusivity)
    diagnostics = dict(nodes=n, triangles=len(tri), max_peclet=float(pe.max()),
                       flow_balance=float(np.max(np.abs(np.asarray(convection.sum(axis=1))))),
                       convection_projection_norm=correction_norm,
                       stabilization="monotone",
                       artificial_diffusion_norm=float(np.linalg.norm(stabilization.data)))
    return Assembly(effective_mass.tocsr(), mass, weights, conductivity, convection,
                    stabilization, (internal+robin).tocsr(),
                    robin, robin_rhs, rhs, flow, diagnostics, boundary, flux_rhs)
