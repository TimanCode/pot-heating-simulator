from dataclasses import dataclass


@dataclass
class Water:
    conductivity: float = .6
    density: float = 998.
    capacity: float = 4180.

    @property
    def volumetric_capacity(self):
        return self.density * self.capacity

    @property
    def diffusivity(self):
        return self.conductivity / self.volumetric_capacity
