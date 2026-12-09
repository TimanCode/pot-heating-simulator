from PySide6 import QtCore, QtWidgets as W
from ui.settings import number
from ui.visualization import TemperatureView


def build_workspace(window):
    w = window
    menu = w.menuBar().addMenu("Файл")
    for caption, callback, shortcut in (
        ("Открыть условия…", w.open_project, "Ctrl+O"),
        ("Сохранить условия…", w.save_project, "Ctrl+S"),
        ("Открыть результаты…", w.open_results, "Ctrl+Shift+O"),
        ("Экспорт результатов…", w.export, "Ctrl+Shift+S"),
    ):
        action = menu.addAction(caption, callback)
        action.setShortcut(shortcut)
        if shortcut == "Ctrl+Shift+S": w.export_action = action
    menu.addSeparator(); menu.addAction("Выход", w.close)
    model_menu = w.menuBar().addMenu("Модель")
    w.settings_action = model_menu.addAction("Параметры расчёта…", w.settings)

    root = W.QWidget(); w.setCentralWidget(root)
    outer = W.QVBoxLayout(root)
    outer.setContentsMargins(0, 0, 0, 0); outer.setSpacing(0)
    toolbar = W.QFrame(); toolbar.setObjectName("toolbar")
    tools = W.QHBoxLayout(toolbar)
    tools.setContentsMargins(6, 6, 6, 6); tools.setSpacing(6)
    def button(caption, callback, shortcut=None):
        control = W.QPushButton(caption); control.clicked.connect(callback)
        if shortcut:
            control.setShortcut(shortcut); control.setToolTip(f"{caption} ({shortcut})")
        return control
    w.start_button = button("Рассчитать", w.start, "F5")
    w.pause_button = button("Пауза", w.pause, "F6")
    w.stop_button = button("Остановить", w.stop, "Escape")
    w.reset_button = button("Сбросить", w.reset, "Ctrl+R")
    for control in (w.start_button, w.pause_button, w.stop_button, w.reset_button): tools.addWidget(control)
    tools.addStretch()
    w.save_button = button("Экспорт…", w.export)
    tools.addWidget(w.save_button); outer.addWidget(toolbar)

    splitter = W.QSplitter(QtCore.Qt.Orientation.Horizontal)
    splitter.setChildrenCollapsible(False); splitter.setHandleWidth(4)
    outer.addWidget(splitter, 1)
    sidebar = W.QFrame(); sidebar.setObjectName("sidebar")
    sidebar.setMinimumWidth(260); sidebar.setMaximumWidth(360)
    side = W.QVBoxLayout(sidebar); side.setContentsMargins(0, 8, 0, 12); side.setSpacing(12)
    w.sidebar_tabs = W.QTabWidget(); side.addWidget(w.sidebar_tabs, 1)
    conditions_page = W.QWidget()
    cp = W.QVBoxLayout(conditions_page); cp.setContentsMargins(0, 0, 0, 0)
    scroll = W.QScrollArea(); scroll.setWidgetResizable(True); scroll.setFrameShape(W.QFrame.Shape.NoFrame)
    w.conditions = W.QWidget(); cl = W.QVBoxLayout(w.conditions)
    cl.setContentsMargins(6, 6, 6, 6); cl.setSpacing(6)
    scroll.setWidget(w.conditions); cp.addWidget(scroll)
    w.sidebar_tabs.addTab(conditions_page, "Условия")
    w.inputs, w.input_captions = {}, {}
    def section(caption):
        group = W.QGroupBox(caption)
        cl.addWidget(group)
        form = W.QFormLayout(group)
        form.setFieldGrowthPolicy(W.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        return form
    def field(form, key, caption, value, low, high, decimals=2):
        label = w.label(caption)
        label.setFixedWidth(104)
        edit = number(value, decimals, low, high)
        edit.setMinimumWidth(88); edit.setMaximumWidth(136)
        edit.valueChanged.connect(w.conditions_changed)
        w.inputs[key] = edit; w.input_captions[key] = label
        form.addRow(label, edit)
        return label
    form = section("Геометрия")
    field(form, "radius", "Радиус, см", 10, .1, 200)
    field(form, "height", "Высота воды, см", 8, .1, 200)
    form = section("Температура")
    field(form, "initial", "Начальная, °C", 20, -50, 100)
    field(form, "target", "Целевая, °C", 100, -50, 400)
    form = section("Нагрев дна")
    w.bottom_mode = W.QComboBox()

    w.bottom_mode.addItems(["Температура", "Мощность"])
    w.bottom_mode.currentIndexChanged.connect(w.conditions_changed)
    form.addRow("Режим", w.bottom_mode)
    field(form, "bottom", "Температура, °C", 100, -50, 100)
    w.power_caption = field(form, "power", "Мощность, Вт", 2000, 0, 100000, 0)
    w.losses = W.QCheckBox("Теплообмен с воздухом")
    w.losses.toggled.connect(w.conditions_changed); cl.addWidget(w.losses)
    w.ambient_box = W.QWidget()
    air = W.QFormLayout(w.ambient_box); air.setContentsMargins(0, 0, 0, 0)
    air.setHorizontalSpacing(12)
    air.setFieldGrowthPolicy(W.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    field(air, "ambient", "Воздух, °C", 20, -50, 300)
    cl.addWidget(w.ambient_box)
    w.advanced = button("Параметры расчёта…", w.settings); cl.addWidget(w.advanced)
    cl.addStretch()

    diagnostics = W.QWidget(); dl = W.QVBoxLayout(diagnostics)
    dl.setContentsMargins(12, 16, 12, 12); dl.setSpacing(12)
    w.details = w.label("", "muted"); w.details.setWordWrap(True); dl.addWidget(w.details)
    w.velocity_label = w.label("", "muted"); dl.addWidget(w.velocity_label)
    rows = (
        ("bottom_power", "От дна", "Вт"), ("wall_loss", "Стенка", "Вт"),
        ("surface_loss", "Поверхность", "Вт"), ("net_power", "Баланс мощности", "Вт"),
        ("sensible_power", "Нагрев воды", "Вт"), ("mixing_power", "Перемешивание", "Вт"),
        ("input_energy", "Подведено", "Дж"), ("loss_energy", "В воздух", "Дж"),
        ("energy", "Энергия нагрева", "Дж"), ("latent_energy", "На пар", "Дж"),
        ("evaporation_power", "Испарение", "Вт"), ("vapor_grams", "Испарилось", "г"),
        ("vapor_percent", "Доля массы", "%"), ("remaining_mass", "Осталось воды", "кг"),
        ("energy_error", "Невязка энергии", "Дж"),
    )
    w.balance_table = W.QTableWidget(len(rows), 3)
    table = w.balance_table; table.setObjectName("balance")
    table.setHorizontalHeaderLabels(["Величина", "Значение", ""])
    table.verticalHeader().hide()
    table.setShowGrid(True)
    table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionMode(W.QAbstractItemView.SelectionMode.NoSelection)
    table.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
    table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    table.horizontalHeader().setSectionResizeMode(0, W.QHeaderView.ResizeMode.Stretch)
    table.horizontalHeader().setSectionResizeMode(1, W.QHeaderView.ResizeMode.Fixed)
    table.horizontalHeader().setSectionResizeMode(2, W.QHeaderView.ResizeMode.Fixed)
    table.setColumnWidth(1, 88); table.setColumnWidth(2, 36)
    w.balance_values = {}
    for i, (key, caption, unit) in enumerate(rows):
        caption_item = W.QTableWidgetItem(caption)
        caption_item.setToolTip(caption)
        table.setItem(i, 0, caption_item)
        value = W.QTableWidgetItem("0,0")
        value.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
        table.setItem(i, 1, value); table.setItem(i, 2, W.QTableWidgetItem(unit))
        w.balance_values[key] = value
    dl.addWidget(table, 1); w.sidebar_tabs.addTab(diagnostics, "Расчёт")
    splitter.addWidget(sidebar)

    workspace = W.QWidget(); main = W.QVBoxLayout(workspace)
    main.setContentsMargins(6, 6, 6, 6); main.setSpacing(6)
    metrics_box = W.QGroupBox("Текущие значения")
    metrics = W.QGridLayout(metrics_box)
    w.stat_labels = {}
    def metric(caption):
        column = metrics.count()//2
        value = w.label("")
        metrics.addWidget(w.label(caption), 0, column)
        metrics.addWidget(value, 1, column)
        return value
    w.time_label = metric("Время")
    for key, caption in (("minimum", "Минимум"), ("mean", "Средняя"), ("maximum", "Максимум")):
        w.stat_labels[key] = metric(caption)
    w.fraction_label = metric("Достигло цели")
    main.addWidget(metrics_box)
    w.fraction = W.QProgressBar(); w.fraction.setRange(0, 1000); w.fraction.setTextVisible(False)
    w.fraction.setToolTip("Прогресс нагрева по средней объёмной температуре. Полное заполнение — весь объём достиг цели.")
    main.addWidget(w.fraction)
    w.status_label = w.label("", "muted"); w.status_label.setWordWrap(True)
    w.status_label.hide(); main.addWidget(w.status_label)

    field = W.QGroupBox("Температура воды")
    fl = W.QVBoxLayout(field); fl.setContentsMargins(8, 8, 8, 4); fl.setSpacing(4)
    controls = W.QGridLayout()
    w.full = W.QCheckBox("Полное сечение"); w.full.setChecked(True)
    w.full.toggled.connect(w.draw); controls.addWidget(w.full, 0, 0)
    w.overlays = {}
    for index, (key, caption, checked) in enumerate((("temperature", "Температура", True), ("vectors", "Векторы скорости", True),
                                  ("streamlines", "Линии тока", False), ("grid", "Конечные элементы", False),
                                  ("boundaries", "Краевые условия", False))):
        check = W.QCheckBox(caption); check.setChecked(checked)
        check.toggled.connect(w.draw)
        controls.addWidget(check, (index+1)//4, (index+1)%4)
        if key == "boundaries": w.boundary_overlay = check
        else: w.overlays[key] = check
    fl.addLayout(controls)
    w.field_view = TemperatureView(); w.field_view.setMinimumHeight(260); fl.addWidget(w.field_view, 1)
    w.probe_label = w.label("Нажмите на поле для измерения температуры", "probe")
    w.probe_label.setToolTip("Левая кнопка — выбрать точку. Правая кнопка — убрать отметку. Температура интерполируется внутри конечного элемента.")
    w.probe_label.setWordWrap(True); w.probe_label.setContentsMargins(8, 4, 8, 4)
    w.field_view.probe_changed.connect(w.probe_label.setText); fl.addWidget(w.probe_label)
    main.addWidget(field, 1)

    playback = W.QHBoxLayout(); playback.setSpacing(8)
    w.play_button = button("Воспроизвести", w.toggle_play); playback.addWidget(w.play_button)
    w.slider = W.QSlider(QtCore.Qt.Orientation.Horizontal); w.slider.valueChanged.connect(w.select_frame)
    playback.addWidget(w.slider, 1)
    playback.addWidget(w.label("Скорость, с/с", "muted"))
    w.speed = number(100, 0, 1, 100000); w.speed.setMinimumWidth(72); w.speed.setFixedWidth(88)
    playback.addWidget(w.speed); main.addLayout(playback)
    splitter.addWidget(workspace); splitter.setStretchFactor(0, 0); splitter.setStretchFactor(1, 1)
    splitter.setSizes([280, 1080])
    w.statusBar().setSizeGripEnabled(True)
    w.statusBar().showMessage("RZ, треугольные элементы P1")
    w.busy(False)
