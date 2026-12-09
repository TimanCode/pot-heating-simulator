import threading
import time
import traceback
from PySide6.QtCore import QThread, Signal
from numerics.solver import HeatSolver


def run_experiment(model, update=None, stop=None, pause=None):
    solver = HeatSolver(model)
    first = solver.snapshot()
    frames, history = [first], [first["stats"]]
    interval = model.sample_interval
    next_sample = interval
    last_ui = time.monotonic()
    diagnostics = dict(solver.matrices.diagnostics, step_seconds=solver.dt)
    if update: update(dict(frame=first, diagnostics=diagnostics))
    while solver.reason == "running":
        if stop and stop.is_set():
            solver.reason, solver.message = "stopped", "Расчёт остановлен пользователем"
            break
        if pause and pause.is_set():
            time.sleep(.025)
            continue
        solver.advance(ceiling=next_sample-solver.time)
        diagnostics.update(solver.matrices.diagnostics)
        if solver.time >= next_sample-1e-8 or solver.reason != "running":
            frame = solver.snapshot()
            frames.append(frame); history.append(frame["stats"])
            next_sample += interval
            if len(frames) > 1200:
                frames = frames[::2]; interval *= 2
                next_sample = solver.time+interval
        if update and time.monotonic()-last_ui > .35:
            update(dict(frame=solver.snapshot(), diagnostics=diagnostics))
            last_ui = time.monotonic()
    final = solver.snapshot()
    if frames[-1]["stats"]["time"] != solver.time: frames.append(final)
    else: frames[-1] = final
    if history[-1]["time"] != solver.time: history.append(final["stats"])
    else: history[-1] = final["stats"]
    return dict(frames=frames, history=history, reason=solver.reason, message=solver.message,
                first_boiling_time=solver.boiling_time,
                diagnostics=diagnostics, steady_minimum=solver.steady_minimum, warning="")


class CalculationThread(QThread):
    updated = Signal(object)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.stop_event, self.pause_event = threading.Event(), threading.Event()

    def run(self):
        try:
            self.completed.emit(run_experiment(self.model, self.updated.emit, self.stop_event, self.pause_event))
        except Exception:
            self.failed.emit(traceback.format_exc())
