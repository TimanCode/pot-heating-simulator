def mirror(points):
    reflected = points.copy()
    reflected[:, 0] *= -1
    return reflected
