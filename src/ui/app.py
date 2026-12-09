import os
from pathlib import Path
import sys
import time
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from physics.model import Experiment
from numerics.mesh import generate
from ui.settings import AdvancedSettings
from simulation.worker import CalculationThread
from storage.results import save_project, load_project, save_results, load_results
from ui.ui_layout import build_workspace


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        if not QtGui.QFontDatabase.families():
            for name in ("segoeui.ttf", "segoeuib.ttf"):
                QtGui.QFontDatabase.addApplicationFont(str(Path(os.environ.get("WINDIR", "C:/Windows"))/"Fonts"/name))
        self.setWindowTitle("История и методология математики и программирования")
        self.resize(1380, 900)
        self.setMinimumSize(1040, 720)
        self.model = Experiment()
        self.run_model = Experiment()
        self.data = None
        self.frame = None
        self.thread = None
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(50); self.timer.timeout.connect(self.animate)
        build_workspace(self)
        self.write_conditions()
        self.preview()

    @staticmethod
    def label(text, role=None):
        widget = QtWidgets.QLabel(text)
        if role: widget.setObjectName(role)
        return widget



    def write_conditions(self):
        self._writing = True
        for key in ("radius", "height", "initial", "bottom", "target", "power"):
            self.inputs[key].setValue(getattr(self.model, key)*(100 if key in ("radius", "height") else 1))
        self.inputs["ambient"].setValue(self.model.exchange.ambient)
        self.losses.setChecked(self.model.exchange.enabled)
        self.bottom_mode.setCurrentIndex(0 if self.model.bottom_mode == "temperature" else 1)
        self._writing = False
        self.conditions_changed()

    def conditions_changed(self, *_):
        if getattr(self, "_writing", False): return
        self.ambient_box.setVisible(True)
        power_mode = self.bottom_mode.currentIndex() == 1
        self.model.bottom_mode = "power" if power_mode else "temperature"
        self.inputs["bottom"].setVisible(not power_mode)
        self.input_captions["bottom"].setVisible(not power_mode)
        self.inputs["bottom"].setEnabled(not power_mode)
        self.inputs["power"].setVisible(power_mode)
        self.power_caption.setVisible(power_mode)
        for key in ("radius", "height", "initial", "bottom", "target", "power"):
            setattr(self.model, key, self.inputs[key].value()/(100 if key in ("radius", "height") else 1))
        self.model.exchange.ambient = self.inputs["ambient"].value()
        self.model.exchange.enabled = self.losses.isChecked()


        if hasattr(self, "field_view") and not self.running(): self.preview()

    def running(self):
        return self.thread is not None and self.thread.isRunning()

    def busy(self, active):
        self.conditions.setEnabled(not active)
        self.settings_action.setEnabled(not active)
        self.start_button.setEnabled(not active)
        self.pause_button.setEnabled(active); self.stop_button.setEnabled(active)
        self.reset_button.setEnabled(not active)
        self.save_button.setEnabled(not active and bool(self.data))
        self.export_action.setEnabled(not active and bool(self.data))
        self.slider.setEnabled(not active and bool(self.data))
        self.play_button.setEnabled(not active and bool(self.data))

    def preview(self):
        self.timer.stop()
        self.play_button.setText("Воспроизвести")
        self.data = None
        self.run_model = Experiment.from_dict(self.model.to_dict())
        self.mesh = generate(self.run_model)
        t = np.full(len(self.mesh.points), self.run_model.initial, dtype=float)
        self.frame = dict(temperature=t, stats=dict(time=0, minimum=float(t.min()), mean=float(t.mean()), maximum=float(t.max()),
                          max_speed=self.run_model.max_speed if self.run_model.convection else 0,
                          fraction=float(self.run_model.initial >= self.run_model.threshold), energy_error=0, dt=0, steps=0))
        self.field_view.setup(self.run_model, self.mesh)
        self.status_label.clear()
        self.status_label.hide()
        self.slider.setRange(0, 0)
        self.details.setText(f"Сетка: {self.model.nr} × {self.model.nz}\n{len(self.mesh.points)} узлов, {len(self.mesh.triangles)} элементов")
        self.busy(False); self.draw()

    def settings(self):
        dialog = AdvancedSettings(self.model, self)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            self.model = dialog.model; self.write_conditions()

    def start(self):
        if self.running(): return
        try: self.run_model = Experiment.from_dict(self.model.to_dict())
        except Exception as error: self.error(str(error)); return
        self.timer.stop(); self.data = None
        self.mesh = generate(self.run_model)
        self.field_view.setup(self.run_model, self.mesh)
        self.busy(True); self.status_label.show(); self.status_label.setText("Выполняется расчёт")
        self.pause_button.setText("Пауза")
        self.thread = CalculationThread(self.run_model)
        self.thread.updated.connect(self.receive)
        self.thread.completed.connect(self.complete)
        self.thread.failed.connect(self.failed)
        self.thread.finished.connect(lambda: self.busy(False))
        self.thread.start()

    def receive(self, data):
        self.frame = data["frame"]
        d = data["diagnostics"]
        self.details.setText(f"{d['nodes']} узлов, {d['triangles']} элементов\nШаг: {d['step_seconds']:.4g} с\nPe ≤ {d['max_peclet']:.1f}".replace(".", ","))
        self.draw()

    def complete(self, data):
        self.status_label.show()
        self.data = data
        self.frame = data["frames"][-1]
        self.slider.blockSignals(True)
        self.slider.setRange(0, len(data["frames"])-1); self.slider.setValue(len(data["frames"])-1)
        self.slider.blockSignals(False)
        if data["reason"] == "target":
            elapsed = f"{self.frame['stats']['time']:.2f}".replace(".", ",")
            self.status_label.setText(f"Расчёт завершён. Цель достигнута на {elapsed} с")
        elif data["reason"] == "unreachable":
            self.status_label.setText("Порог недостижим\n" + data.get("message", ""))
        elif data["reason"] == "evaporation_limit":
            self.status_label.setText("Предел испарения\nПрогрев всего объёма не подтверждён")
        elif data["reason"] == "time_limit": self.status_label.setText("Предел времени\nПорог не достигнут")
        elif data["reason"] == "steady": self.status_label.setText("Установившееся состояние\nПорог не достигнут")
        else: self.status_label.setText("Остановлено\nПорог не достигнут")
        self.draw()

    def failed(self, text):
        self.status_label.show()
        self.status_label.setText("Ошибка расчёта")
        self.error(text)

    def error(self, text):
        QtWidgets.QMessageBox.critical(self, "Ошибка", str(text))

    def pause(self):
        if not self.running(): return
        paused = self.thread.pause_event.is_set()
        if paused: self.thread.pause_event.clear()
        else: self.thread.pause_event.set()
        self.pause_button.setText("Пауза" if paused else "Продолжить")
        self.status_label.setText("Выполняется расчёт" if paused else "Пауза расчёта")

    def stop(self):
        if self.running(): self.thread.stop_event.set()

    def reset(self):
        if not self.running(): self.preview()

    def draw(self, *_):
        if self.frame is None: return
        self.field_view.render(self.frame, full=self.full.isChecked(),
                               boundaries=self.boundary_overlay.isChecked(),
                               **{key: c.isChecked() for key, c in self.overlays.items()})
        s = self.frame["stats"]
        def fmt(value, decimals=2):
            return f"{float(value):,.{decimals}f}".replace(",", " ").replace(".", ",")
        self.time_label.setText(fmt(s["time"], 1)+" с")
        for key, widget in self.stat_labels.items(): widget.setText(fmt(s[key])+" °C")
        self.fraction_label.setText(fmt(100*s["fraction"], 1)+" %")
        temperature_span = self.run_model.threshold-self.run_model.initial
        progress = ((s["mean"]-self.run_model.initial)/temperature_span
                    if temperature_span > 0 else 1.0)
        progress = min(1.0, max(0.0, progress))
        if s["minimum"] < self.run_model.threshold: progress = min(progress, .999)
        self.fraction.setValue(round(1000*progress))
        self.velocity_label.setText("Макс. скорость: "+fmt(s["max_speed"], 5)+" м/с")
        values = dict(s)
        values.update(sensible_power=s.get("net_power", 0)-s.get("evaporation_power", 0),
                      vapor_grams=1000*s.get("vapor_mass", 0), vapor_percent=100*s.get("vapor_fraction", 0),
                      remaining_mass=s.get("remaining_mass", self.run_model.water.density*np.pi*self.run_model.radius**2*self.run_model.height))
        for key, cell in self.balance_values.items():
            value = values.get(key, 0)
            decimals = {"remaining_mass": 4, "vapor_percent": 3, "vapor_grams": 2}.get(key, 1)
            cell.setText(f"{value:.2e}".replace(".", ",") if key == "energy_error" else fmt(value, decimals))
            cell.setToolTip(str(value))

    def select_frame(self, index):
        if self.data and index < len(self.data["frames"]):
            self.frame = self.data["frames"][index]; self.draw()

    def toggle_play(self):
        if self.timer.isActive(): self.timer.stop(); self.play_button.setText("Воспроизвести"); return
        if not self.data or len(self.data["frames"]) < 2: return
        if self.slider.value() == self.slider.maximum(): self.slider.setValue(0)
        self.play_time = self.frame["stats"]["time"]
        self.play_clock = time.monotonic(); self.timer.start(); self.play_button.setText("Пауза")

    def animate(self):
        now = time.monotonic()
        self.play_time += (now-self.play_clock)*self.speed.value(); self.play_clock = now
        times = [f["stats"]["time"] for f in self.data["frames"]]
        self.slider.setValue(min(len(times)-1, max(0, int(np.searchsorted(times, self.play_time, side="right")-1))))
        if self.play_time >= times[-1]: self.timer.stop(); self.play_button.setText("Воспроизвести")

    def open_project(self):
        if self.running(): return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Открыть условия", "", "Проект (*.json)")
        if path:
            try: self.model = load_project(path); self.write_conditions()
            except Exception as error: self.error(error)

    def save_project(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Сохранить условия", "experiment.json", "Проект (*.json)")
        if path:
            try: save_project(path, self.model)
            except Exception as error: self.error(error)

    def open_results(self):
        if self.running(): return
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Открыть папку результатов")
        if folder:
            try:
                model, data = load_results(folder)
                self.model = model; self.write_conditions()
                self.run_model = Experiment.from_dict(model.to_dict())
                self.mesh = generate(model); self.field_view.setup(model, self.mesh)
                self.complete(data); self.busy(False)
            except Exception as error: self.error(error)

    def export(self):
        if self.running() or not self.data: return
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Папка для результатов")
        if folder:
            try:
                save_results(folder, self.run_model, self.data)
                self.field_view.figure.savefig(Path(folder)/"temperature.png", dpi=180)
                self.statusBar().showMessage(f"Результаты сохранены: {folder}", 12000)
            except Exception as error: self.error(error)


    def closeEvent(self, event):
        self.timer.stop()
        if self.running(): self.thread.stop_event.set(); self.thread.wait()
        event.accept()


def main():
    application = QtWidgets.QApplication(sys.argv)
    window = MainWindow(); window.show()
    sys.exit(application.exec())


if __name__ == "__main__":
    main()
