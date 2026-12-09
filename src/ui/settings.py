from PySide6 import QtCore, QtWidgets
from physics.model import Experiment


def number(value, decimals=4, low=0., high=1e9):
    widget = QtWidgets.QDoubleSpinBox()
    widget.setDecimals(decimals)
    widget.setRange(low, high)
    widget.setValue(value)
    widget.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)


    widget.setMinimumWidth(115)
    return widget


class AdvancedSettings(QtWidgets.QDialog):
    def __init__(self, model, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Расширенные настройки")
        self.resize(590, 620)
        self.model = Experiment.from_dict(model.to_dict())
        layout = QtWidgets.QVBoxLayout(self)
        tabs = QtWidgets.QTabWidget(); layout.addWidget(tabs, 1)
        self.edits = {}
        def page(label, fields):
            widget = QtWidgets.QWidget(); form = QtWidgets.QFormLayout(widget)
            for key, caption, value, decimals, low in fields:
                edit = number(value, decimals, low)
                self.edits[key] = edit; form.addRow(caption, edit)
            tabs.addTab(widget, label)
            return form
        form = page("Расчёт", [
            ("nr", "Разбиений по R", model.nr, 0, 4),
            ("nz", "Разбиений по Z", model.nz, 0, 4),
            ("step", "Шаг вручную, с", model.step, 4, .001),
            ("time_limit", "Предел времени, с", model.time_limit, 1, .1),
            ("sample_interval", "Сохранение кадров каждые, с", model.sample_interval, 2, .01),
            ("tolerance", "Допуск к целевой температуре, °C", model.tolerance, 3, 0),
        ])
        self.auto = QtWidgets.QCheckBox("Выбирать шаг автоматически")
        self.auto.setChecked(model.automatic_step)
        self.auto.toggled.connect(lambda checked: self.edits["step"].setEnabled(not checked))
        self.edits["step"].setEnabled(not model.automatic_step)
        form.addRow(self.auto)
        page("Вода", [
            ("conductivity", "Теплопроводность, Вт/(м К)", model.water.conductivity, 4, .0001),
            ("density", "Плотность, кг/м³", model.water.density, 2, .01),
            ("capacity", "Теплоёмкость, Дж/(кг К)", model.water.capacity, 2, .01),
            ("source", "Внутренний источник, Вт/м³", model.source, 2, -1e9),
        ])
        page("Перемешивание", [
            ("boiling_temperature", "Температура кипения, °C", model.boiling_temperature, 2, 1),
            ("latent_heat", "Теплота парообразования, Дж/кг", model.latent_heat, 0, 1),
        ])
        self.edits["boiling_temperature"].setEnabled(False)
        form = page("Конвекция и потери", [
            ("efficiency", "Эффективность передачи тепла η (0…1)", model.efficiency, 3, 0),
            ("max_speed", "Максимальная скорость, м/с", model.max_speed, 5, 0),
            ("wall_coefficient", "Теплоотдача стенки, Вт/(м² К)", model.exchange.wall_coefficient, 2, 0),
            ("top_coefficient", "Теплоотдача поверхности, Вт/(м² К)", model.exchange.top_coefficient, 2, 0),
        ])
        self.edits["efficiency"].setMaximum(1)
        self.flow = QtWidgets.QCheckBox("Включить заданную циркуляцию")
        self.flow.setChecked(model.convection); form.addRow(self.flow)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setText("Применить")
        buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Cancel).setText("Отмена")
        buttons.accepted.connect(self.accept_settings); buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def accept_settings(self):
        m = self.model
        for key in ("nr", "nz", "step", "time_limit", "sample_interval", "tolerance", "source", "max_speed"):
            setattr(m, key, int(self.edits[key].value()) if key in ("nr", "nz") else self.edits[key].value())
        for key in ("conductivity", "density", "capacity"): setattr(m.water, key, self.edits[key].value())
        for key in ("wall_coefficient", "top_coefficient"): setattr(m.exchange, key, self.edits[key].value())
        m.automatic_step = self.auto.isChecked()
        m.latent_heat = self.edits["latent_heat"].value()
        m.efficiency = self.edits["efficiency"].value()
        m.convection = self.flow.isChecked()
        try: m.validate()
        except ValueError as error:
            QtWidgets.QMessageBox.warning(self, "Проверьте параметры", str(error)); return
        self.accept()
