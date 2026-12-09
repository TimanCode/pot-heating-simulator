import numpy as np
from scipy.sparse.linalg import splu


class Evaporation:
    def __init__(self, model, capacity_weights):
        self.model = model
        self.initial_mass = float(capacity_weights.sum()/model.water.capacity)
        self.latent_energy = 0.
        self.power = 0.
        self.nodal_energy = np.zeros(len(capacity_weights))
        self.active = np.zeros(len(capacity_weights), dtype=bool)
        self.iterations = 0
        self._cache = {}
        self.capacity_weights = capacity_weights.copy()
        self.redistribution_power = 0.
        self.redistribution_energy = 0.
        self._last_vapor = np.zeros(len(capacity_weights))

    @property
    def vapor_mass(self):
        return self.latent_energy/self.model.latent_heat

    def solve(self, system, rhs, fixed, bottom, dt):
        n = len(rhs)
        prescribed = np.zeros(n, dtype=bool)
        prescribed[fixed] = True
        active = self.active.copy()
        active[prescribed] = False
        limit = self.model.boiling_temperature
        temperature = np.empty(n)
        weight = self.capacity_weights*np.maximum(limit-self.old_temperature, 0.)
        weight[prescribed] = 0.
        if weight.sum() < 1e-20:
            weight = self.capacity_weights.copy()
            weight[prescribed] = 0.
        if weight.sum(): weight /= weight.sum()
        if not len(fixed):
            saturated = np.full(n, limit)
            balance = rhs-system@saturated
            if float(balance.sum()) >= 0:


                positive = np.maximum(balance, 0.)
                self._last_vapor = positive*(float(balance.sum())/positive.sum()) if positive.sum() else positive
                self.redistribution_power = float(-np.minimum(balance, 0.).sum())
                self.active[:] = True
                self.iterations = 1
                return saturated, balance


        for iteration in range(200):
            free = np.flatnonzero(~(active | prescribed))
            hot = np.flatnonzero(active)
            constrained = np.flatnonzero(active | prescribed)
            temperature[active] = limit
            temperature[fixed] = bottom
            source = np.zeros(n)
            power = 0.
            if len(free):
                key = (float(dt), active.tobytes())
                factor = self._cache.get(key)
                if factor is None:
                    factor = splu(system[free][:, free].tocsc())
                    if len(self._cache) >= 8: self._cache.clear()
                    self._cache[key] = factor
                u = factor.solve(rhs[free]-system[free][:, constrained]@temperature[constrained])
                if len(hot):


                    v = factor.solve(weight[free])
                    hot_free = np.asarray(system[hot][:, free].sum(axis=0)).ravel()
                    required = float((rhs[hot]-system[hot][:, constrained]@temperature[constrained]).sum())
                    denominator = 1-float(weight[hot].sum())+float(hot_free@v)
                    if denominator <= 1e-14:
                        raise RuntimeError("сбой перераспределения тепла")
                    power = max(0., (required-float(hot_free@u))/denominator)
                    source = weight*power
                    u += v*power
                temperature[free] = u
            reaction = rhs+source-system@temperature
            updated = active.copy()
            updated[(~prescribed) & (~active) & (temperature > limit+1e-9)] = True
            updated[active & (reaction < -1e-8)] = False
            if np.array_equal(updated, active):
                self.active = active
                self.iterations = iteration+1
                sink = np.where(active, np.maximum(reaction, 0.), 0.)
                self.redistribution_power = power
                self._last_vapor = sink if not len(free) else np.zeros(n)
                net = sink-source
                residual = system@temperature+net-rhs
                if np.max(abs(residual[~prescribed]), initial=0.) > 1e-5:
                    raise RuntimeError("невязка нелокального теплопереноса")
                if len(free) and abs(net.sum()) > 1e-5:
                    raise RuntimeError("нарушен баланс энергии перемешивания")
                return temperature, net
            active = updated
        raise RuntimeError("не сошлось перемешивание при кипении")

    def accept(self, dt):
        self.power = float(self._last_vapor.sum())
        self.nodal_energy += dt*self._last_vapor
        self.latent_energy += dt*self.power
        self.redistribution_energy += dt*self.redistribution_power
