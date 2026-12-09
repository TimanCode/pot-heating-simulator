import numpy as np
from collections import deque
from scipy.sparse.linalg import spsolve
from numerics.mesh import generate
from numerics.assembly import assemble
from numerics.analysis import statistics
from physics.model import Experiment
from numerics.phase_change import Evaporation


class HeatSolver:
    def __init__(self, model):
        self.model = Experiment.from_dict(model.to_dict())
        self.mesh = generate(self.model)
        self.matrices = assemble(self.model, self.mesh)
        self.evaporation = Evaporation(self.model, self.matrices.capacity_weights)
        self.matrices.diagnostics["phase_change"] = True
        self.temperature = np.full(len(self.mesh.points), self.model.initial, dtype=float)
        self.fixed = np.arange(self.model.nr+1) if self.model.bottom_mode == "temperature" else np.array([], dtype=int)
        self.free = np.setdiff1d(np.arange(len(self.temperature)), self.fixed)
        self.time, self.steps, self.last_step = 0., 0, 0.
        self.boundary_energy, self.source_energy = 0., 0.
        self.input_energy = self.loss_energy = 0.
        self.bottom_power = self.wall_loss = self.surface_loss = self.net_power = 0.
        self.boiling_time = None
        self._steady_history = deque()
        self._steady_history.append((0., self.temperature.copy()))
        self.initial_energy = float(self.matrices.capacity_weights@self.temperature)
        self.reason = "running"
        self.message = ""
        self.dt = self.choose_step()
        m = self.model
        mat = self.matrices
        self.bottom_power = m.input_power if m.bottom_mode == "power" else 0.
        self.wall_loss = m.exchange.coefficient("wall")*float(mat.boundary_weights["wall"]@(self.temperature-m.exchange.ambient))
        self.surface_loss = m.exchange.coefficient("top")*float(mat.boundary_weights["top"]@(self.temperature-m.exchange.ambient))
        self.net_power = self.bottom_power-self.wall_loss-self.surface_loss+m.source*mat.capacity_weights.sum()/m.water.volumetric_capacity
        a, free = self.matrices.operator, self.free


        rhs = self.matrices.rhs[free]-np.asarray(a[free][:, self.fixed].sum(axis=1)).ravel()*model.bottom
        anchored = len(self.fixed) > 0 or (model.exchange.enabled and
                    max(model.exchange.wall_coefficient, model.exchange.top_coefficient) > 0)
        self.steady_minimum = None
        if anchored:
            steady = np.full(len(self.temperature), model.bottom, dtype=float)
            steady[free] = spsolve(a[free][:, free].tocsc(), rhs)
            self.steady_minimum = float(steady.min())
        if self.temperature.min() >= model.threshold:
            self.reason, self.message = "target", "Порог достигнут в начальном состоянии"
        elif model.threshold > model.boiling_temperature:
            self.reason, self.message = "unreachable", "Порог выше температуры кипения воды при заданном давлении"
        elif (model.bottom_mode == "temperature" and model.source <= 0
              and max(model.initial, model.bottom,
                      model.exchange.ambient if model.exchange.enabled else model.initial) < model.threshold):
            self.reason, self.message = "unreachable", "Граничные и начальные температуры ниже порога (принцип максимума)"
        elif (model.bottom_mode == "temperature" and not model.exchange.enabled
              and model.source == 0 and model.initial < model.bottom and abs(model.threshold-model.bottom) < 1e-12):
            self.reason, self.message = "unreachable", "Температура дна достигается только асимптотически; задайте положительный допуск"


    def check_steady(self):
        m = self.model
        if self.evaporation.power > 1e-6:
            self._steady_history.clear()
            self._steady_history.append((self.time, self.temperature.copy()))
            return False
        if self.time-self._steady_history[-1][0] < min(10., m.steady_window/20): return False
        self._steady_history.append((self.time, self.temperature.copy()))
        while len(self._steady_history) > 2 and self._steady_history[1][0] <= self.time-m.steady_window:
            self._steady_history.popleft()
        if self.time-self._steady_history[0][0] < m.steady_window: return False


        entries = list(self._steady_history)
        drift = max(float(np.max(abs(self.temperature-t))) for _, t in entries)
        rate = max(float(np.max(abs(b-a)))/(tb-ta) for (ta,a),(tb,b) in zip(entries, entries[1:]))
        power_scale = max(1., abs(self.bottom_power), abs(self.wall_loss+self.surface_loss),
                          abs(m.source)*self.matrices.capacity_weights.sum()/m.water.volumetric_capacity)
        balanced = abs(self.net_power) <= m.steady_power_tolerance*power_scale
        return (drift <= m.steady_rate*m.steady_window and rate <= m.steady_rate
                and balanced and abs(self.snapshot()["stats"]["energy_error"]) <= 1e-6*max(1., abs(self.input_energy), abs(self.loss_energy)))

    def choose_step(self):
        m = self.model
        if not m.automatic_step: return m.step


        transit = min(m.radius/m.nr, m.height/m.nz)/max(self.matrices.flow.maximum, 1e-30)
        return float(np.clip(.5*transit, .02, 2.))

    def advance(self, ceiling=None):
        if self.reason != "running": return
        dt = min(self.dt, self.model.time_limit-self.time)
        if ceiling is not None: dt = min(dt, ceiling)
        if dt <= 1e-10:
            self.reason = "time_limit"
            return
        mat = self.matrices
        old = self.temperature.copy()
        rhs = mat.mass@old/dt+mat.rhs
        system = mat.mass/dt+mat.operator
        self.evaporation.old_temperature = old
        self.temperature, evaporation_power = self.evaporation.solve(system, rhs, self.fixed, self.model.bottom, dt)
        if not np.all(np.isfinite(self.temperature)):
            raise RuntimeError("получено неконечное решение")
        residual = mat.mass@(self.temperature-old)/dt+mat.operator@self.temperature+evaporation_power-mat.rhs
        self.evaporation.accept(dt)
        m = self.model
        self.bottom_power = float(residual[self.fixed].sum()) if len(self.fixed) else m.input_power
        self.wall_loss = m.exchange.coefficient("wall")*float(mat.boundary_weights["wall"]@(self.temperature-m.exchange.ambient))
        self.surface_loss = m.exchange.coefficient("top")*float(mat.boundary_weights["top"]@(self.temperature-m.exchange.ambient))
        source_power = m.source*mat.capacity_weights.sum()/m.water.volumetric_capacity
        self.net_power = self.bottom_power-self.wall_loss-self.surface_loss+source_power
        self.input_energy += dt*self.bottom_power
        self.loss_energy += dt*(self.wall_loss+self.surface_loss)
        self.boundary_energy = self.input_energy-self.loss_energy
        self.source_energy += dt*source_power
        self.time += dt
        self.steps += 1
        self.last_step = dt
        if self.temperature.max() >= self.model.boiling_temperature-1e-9:
            if self.boiling_time is None: self.boiling_time = self.time
        if self.temperature.min() >= self.model.threshold:
            self.reason = "target"
            self.message = f"Вся вода прогрета до {self.model.threshold:g} °C"
        elif self.check_steady():
            self.reason = "steady"
            self.message = "Подтверждено установившееся состояние ниже порога: изменение поля и результирующая мощность малы на полном контрольном интервале"
        elif self.time >= self.model.time_limit-1e-8:
            self.reason = "time_limit"
            self.message = "Предел физического времени исчерпан; порог не достигнут"

    def snapshot(self):
        stats = statistics(self.mesh, self.matrices, self.temperature, self.model, self.time,
                           self.initial_energy, self.source_energy, self.boundary_energy)
        e = self.evaporation
        stats.update(dt=float(self.last_step), steps=self.steps,
                     bottom_power=self.bottom_power, wall_loss=self.wall_loss, surface_loss=self.surface_loss,
                     net_power=self.net_power, input_energy=self.input_energy, loss_energy=self.loss_energy,
                     formal_experiment=0., latent_energy=e.latent_energy, evaporation_power=e.power,
                     vapor_mass=e.vapor_mass, vapor_fraction=e.vapor_mass/e.initial_mass,
                     remaining_mass=e.initial_mass-e.vapor_mass, total_energy=stats["energy"]+e.latent_energy,
                     mixing_power=e.redistribution_power, mixing_energy=e.redistribution_energy,
                     energy_error=stats["energy_error"]+e.latent_energy, nonlinear_iterations=e.iterations)
        return dict(temperature=self.temperature.copy(), stats=stats, reason=self.reason, message=self.message, warning="",
                    latent_energy_field=self.evaporation.nodal_energy.copy())
