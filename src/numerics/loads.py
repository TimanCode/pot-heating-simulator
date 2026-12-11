import numpy as np
from numerics.assembly import BARY, QUAD


def volume_load(mesh, function):
    points = np.einsum('qi,eid->eqd', BARY, mesh.points[mesh.triangles])
    weights = 2*np.pi*mesh.areas[:, None]*QUAD*points[:, :, 0]
    values = function(points[:, :, 0], points[:, :, 1])
    local = np.einsum('eq,eq,qi->ei', weights, np.broadcast_to(values, weights.shape), BARY)
    result = np.zeros(len(mesh.points))
    np.add.at(result, mesh.triangles.ravel(), local.ravel())
    return result


def boundary_load(mesh, side, function):
    result = np.zeros(len(mesh.points))
    edges = mesh.edges[side]
    endpoints = mesh.points[edges]
    length = np.linalg.norm(endpoints[:, 1]-endpoints[:, 0], axis=1)
    for q in (.5-.5/np.sqrt(3), .5+.5/np.sqrt(3)):
        shape = np.array([1-q, q])
        point = np.einsum('i,eid->ed', shape, endpoints)
        value = function(point[:, 0], point[:, 1])
        local = (2*np.pi*point[:, 0]*length*.5*value)[:, None]*shape
        np.add.at(result, edges.ravel(), local.ravel())
    return result
