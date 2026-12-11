from dataclasses import dataclass, field, asdict
import math
from physics.materials import Water
from physics.boundaries import HeatExchange


@dataclass
class Experiment:
    radius: float = .1
    height: float = .08
    initial: float = 20.
    bottom: float = 100.
    bottom_mode: str = "power"
    power: float = 2000.
    efficiency: float = .8
    steady_window: float = 600.
    steady_rate: float = 1e-6
    steady_power_tolerance: float = 1e-4
    target: float = 100.
    tolerance: float = 0.
    nr: int = 20
    nz: int = 24
    max_speed: float = .01
    convection: bool = True
    step: float = 1.
    automatic_step: bool = True
    time_limit: float = 30000.
    sample_interval: float = 10.
    source: float = 0.
    water: Water = field(default_factory=Water)
    exchange: HeatExchange = field(default_factory=HeatExchange)

    @property
    def threshold(self):
        return self.target - self.tolerance

    @property
    def input_power(self):
        return self.efficiency*self.power

    @property
    def heat_flux(self):
        return self.input_power/(math.pi*self.radius**2)

    def validate(self):
        names = {'power': 'мощность', 'efficiency': 'эффективность', 'steady_window': 'интервал установления', 'steady_rate': 'скорость установления', 'steady_power_tolerance': 'допуск мощности', 'radius': 'радиус', 'height': 'высота', 'step': 'шаг времени', 'time_limit': 'предел времени', 'sample_interval': 'интервал записи', 'initial': 'начальная температура', 'bottom': 'температура дна', 'target': 'целевая температура', 'tolerance': 'допуск', 'max_speed': 'максимальная скорость', 'source': 'источник тепла', 'conductivity': 'теплопроводность', 'density': 'плотность', 'capacity': 'теплоёмкость'}
        if self.bottom_mode not in ("temperature", "power"):
            raise ValueError("неизвестный режим нагрева дна")
        for key in ("power", "efficiency", "steady_window", "steady_rate", "steady_power_tolerance"):
            if not math.isfinite(getattr(self, key)):
                raise ValueError(f"{names[key]}: требуется конечное число")
        if self.power < 0 or not 0 <= self.efficiency <= 1:
            raise ValueError("мощность должна быть ≥ 0, эффективность от 0 до 1")
        if min(self.steady_window, self.steady_rate, self.steady_power_tolerance) <= 0:
            raise ValueError("параметры установившегося состояния должны быть больше нуля")
        for key in ("radius", "height", "step", "time_limit", "sample_interval"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{names[key]}: требуется число больше нуля")
        for key in ("initial", "bottom", "target", "tolerance", "max_speed", "source"):
            if not math.isfinite(getattr(self, key)):
                raise ValueError(f"{names[key]}: требуется конечное число")
        if self.tolerance < 0 or self.max_speed < 0:
            raise ValueError("допуск и скорость должны быть ≥ 0")
        if not (isinstance(self.nr, int) and isinstance(self.nz, int)
                and 4 <= self.nr <= 160 and 4 <= self.nz <= 192):
            raise ValueError("сетка: 4…160 по R и 4…192 по Z")
        for key, value in asdict(self.water).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{names[key]}: требуется число больше нуля")
        for value in asdict(self.exchange).values():
            if not math.isfinite(value):
                raise ValueError("некорректные параметры теплоотдачи")
        if min(self.exchange.wall_coefficient, self.exchange.top_coefficient) < 0:
            raise ValueError("коэффициенты теплоотдачи должны быть ≥ 0")
        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        data = {key: value for key, value in data.items() if key in cls.__dataclass_fields__}
        if "water" in data: data["water"] = Water(**data["water"])
        if "exchange" in data: data["exchange"] = HeatExchange(**data["exchange"])
        return cls(**data).validate()
