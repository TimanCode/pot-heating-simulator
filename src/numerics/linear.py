import numpy as np
from scipy.sparse.linalg import splu


class LinearStep:
    def __init__(self, mass, operator, fixed=()):
        self.mass = mass
        self.operator = operator
        self.fixed = np.asarray(fixed, dtype=int)
        self.free = np.setdiff1d(np.arange(mass.shape[0]), self.fixed)
        self._dt = None

    def solve(self, old, dt, load, values=0.):
        if dt != self._dt:
            self.system = (self.mass/dt+self.operator).tocsc()
            self.factor = splu(self.system[self.free][:, self.free])
            self._dt = dt
        temperature = np.empty_like(old, dtype=float)
        temperature[self.fixed] = values
        rhs = self.mass@old/dt+load
        rhs = rhs[self.free]-self.system[self.free][:, self.fixed]@temperature[self.fixed]
        temperature[self.free] = self.factor.solve(rhs)
        return temperature
