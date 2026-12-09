import numpy as np


def heated_fraction(mesh, temperature, threshold):
    nodal = temperature[mesh.triangles]
    coordinates = mesh.points[mesh.triangles]
    element_volume = 2*np.pi*mesh.areas*coordinates[:, :, 0].mean(axis=1)
    full = np.all(nodal >= threshold, axis=1)
    partial = np.flatnonzero((nodal.max(axis=1) >= threshold) & ~full)
    volume = element_volume[full].sum()
    for e in partial:
        vertices = [np.r_[point, value] for point, value in zip(coordinates[e], nodal[e])]
        polygon = []
        for a, b in zip(vertices, vertices[1:]+vertices[:1]):
            ina, inb = a[2] >= threshold, b[2] >= threshold
            if ina: polygon.append(a[:2])
            if ina != inb:
                fraction = (threshold-a[2])/(b[2]-a[2])
                polygon.append(a[:2]+fraction*(b[:2]-a[:2]))
        for i in range(1, len(polygon)-1):
            a, b, c = polygon[0], polygon[i], polygon[i+1]
            area = abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))/2
            volume += 2*np.pi*area*(a[0]+b[0]+c[0])/3
    return float(np.clip(volume/element_volume.sum(), 0, 1))


def statistics(mesh, matrices, temperature, model, time, energy, source_energy, boundary_energy):
    weights = matrices.capacity_weights
    thermal_energy = float(weights@temperature-energy)
    return dict(time=float(time), minimum=float(temperature.min()), maximum=float(temperature.max()),
                mean=float(weights@temperature/weights.sum()),
                max_speed=float(matrices.flow.maximum),
                fraction=heated_fraction(mesh, temperature, model.threshold),
                energy=thermal_energy, source_energy=float(source_energy), boundary_energy=float(boundary_energy),
                energy_error=float(thermal_energy-source_energy-boundary_energy))
