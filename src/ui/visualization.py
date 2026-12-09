import numpy as np
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import FuncFormatter
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PySide6.QtCore import Signal
from physics.geometry import mirror
from physics.flow import Circulation


class TemperatureView(FigureCanvasQTAgg):
    probe_changed = Signal(str)

    def __init__(self):
        self.figure = Figure(facecolor="white")
        super().__init__(self.figure)
        self.ax = self.figure.add_axes([.075, .15, .77, .76])
        self.cax = self.figure.add_axes([.9, .18, .018, .66])
        self.scalar = ScalarMappable(Normalize(20, 100), cmap="coolwarm")
        self.colorbar = self.figure.colorbar(self.scalar, cax=self.cax)
        self.colorbar.ax.set_title("°C", fontsize=10, pad=10)
        self.colorbar.outline.set_visible(False)
        self.colorbar.ax.tick_params(labelsize=9, length=0)
        self.selected_point = None
        self.current_frame = None
        self.full_section = True
        self._probe_artists = []
        self.mpl_connect("button_press_event", self.select_point)

    def setup(self, model, mesh):
        self.model, self.mesh = model, mesh
        self.flow = Circulation(model)
        self.find_triangle = Triangulation(mesh.points[:, 0], mesh.points[:, 1], mesh.triangles).get_trifinder()
        self.selected_point = None
        self.current_frame = None
        self.probe_changed.emit("Щёлкните поле для измерения температуры")
        limits = [model.initial, model.bottom if model.bottom_mode == "temperature" else max(model.target, model.boiling_temperature)]
        if model.exchange.enabled: limits.append(model.exchange.ambient)
        low, high = min(limits), max(limits)
        if high-low < 1: low -= .5; high += .5
        self.scalar.set_norm(Normalize(low, high))
        self.colorbar.update_normal(self.scalar)

    def temperature_at(self, x, z):
        if self.current_frame is None or not np.isfinite([x, z]).all(): return None
        r = abs(x) if self.full_section else x
        if not (0 <= r <= self.model.radius and 0 <= z <= self.model.height): return None
        element = int(self.find_triangle(r, z))
        if element < 0: return None
        nodes = self.mesh.triangles[element]
        vertices = self.mesh.points[nodes]
        local = np.linalg.solve((vertices[1:]-vertices[0]).T, np.array([r, z])-vertices[0])
        weights = np.array([1-local.sum(), *local])
        return float(weights@self.current_frame["temperature"][nodes])

    def select_point(self, event):
        if event.inaxes is not self.ax: return
        if event.button == 3:
            self.selected_point = None
        elif event.button == 1 and event.xdata is not None and event.ydata is not None:
            if self.temperature_at(event.xdata, event.ydata) is None: return
            self.selected_point = (float(event.xdata), float(event.ydata))
        else: return
        self.draw_probe()
        self.draw_idle()

    def draw_probe(self):
        for artist in self._probe_artists: artist.remove()
        self._probe_artists = []
        if self.selected_point is None:
            self.probe_changed.emit("Щёлкните поле для измерения температуры")
            return
        x, z = self.selected_point
        if not self.full_section: x = abs(x)
        value = self.temperature_at(x, z)
        if value is None: return
        self.probe_changed.emit(f"R = {x:.5f} м    Z = {z:.5f} м    T = {value:.2f} °C".replace(".", ","))
        marker, = self.ax.plot(x, z, "o", ms=6, mfc="white", mec="#233c4c", mew=1.5, zorder=20)
        right = x > self.model.radius*.5
        high = z > self.model.height*.65
        text = self.ax.annotate(f"{value:.2f} °C".replace(".", ","), (x, z),
            xytext=(-10 if right else 10, -12 if high else 12), textcoords="offset points",
            ha="right" if right else "left", va="top" if high else "bottom", fontsize=9,
            color="#28333b", bbox=dict(boxstyle="square,pad=.3", fc="white", ec="#b9c2c9", alpha=.95), zorder=21)
        self._probe_artists = [marker, text]

    def render(self, frame, temperature=True, vectors=True, streamlines=False,
               grid=False, full=True, boundaries=False):
        m, mesh, ax = self.model, self.mesh, self.ax
        ax.clear()
        self._probe_artists = []
        self.current_frame, self.full_section = frame, full
        points, tri, values = mesh.points, mesh.triangles, frame["temperature"]
        if full:
            reflected = mirror(points)
            points = np.vstack((points, reflected))
            tri = np.vstack((tri, mesh.triangles[:, ::-1]+len(mesh.points)))
            values = np.r_[values, values]
        triangulation = Triangulation(points[:, 0], points[:, 1], tri)
        if temperature:
            ax.tripcolor(triangulation, values, shading="gouraud", cmap=self.scalar.cmap,
                         norm=self.scalar.norm, rasterized=True)
        else:
            ax.set_facecolor("#f5f6f7")
        self.cax.set_visible(temperature)
        if grid: ax.triplot(triangulation, lw=.35, color="#263942", alpha=.35)
        if vectors and self.flow.maximum > 0:
            r = np.linspace(-m.radius if full else 0, m.radius, 23 if full else 13)
            z = np.linspace(0, m.height, 15)
            rr, zz = np.meshgrid(r, z)
            vel = self.flow.velocity(abs(rr), zz)
            if full: vel[..., 0] *= np.sign(rr)
            q = ax.quiver(rr, zz, vel[..., 0], vel[..., 1], angles="xy", scale_units="xy",
                          scale=.8, width=.0032, color="#283c49", alpha=.85,
                          minlength=0, minshaft=1)
            ax.quiverkey(q, .74, 1.05, .01, "0,01 м/с", labelpos="E", coordinates="axes", fontproperties={"size":9})
        if streamlines and self.flow.maximum > 0:
            r = np.linspace(-m.radius if full else 0, m.radius, 151)
            z = np.linspace(0, m.height, 91)
            rr, zz = np.meshgrid(r, z)
            v = self.flow.velocity(abs(rr), zz)
            if full: v[..., 0] *= np.sign(rr)
            ax.streamplot(r, z, v[..., 0], v[..., 1], density=.9, color="#284452", linewidth=.7, arrowsize=.8)
        left = -m.radius if full else 0
        ax.plot([left, left, m.radius, m.radius], [m.height, 0, 0, m.height], color="#58666f", lw=3, clip_on=False)
        bottom_temperature = m.bottom if m.bottom_mode == "temperature" else float(frame["temperature"][:m.nr+1].mean())
        ax.plot([left, m.radius], [0, 0], color=self.scalar.cmap(self.scalar.norm(bottom_temperature)), lw=4, clip_on=False)
        ax.axhline(m.height, color="#7da7b7", lw=1.6)
        ax.axvline(0, color="#60747d", ls=(0, (3, 4)), lw=.7, alpha=.7)
        if boundaries:
            bottom_text = (f"I: T = {m.bottom:g} °C" if m.bottom_mode == "temperature"
                           else f"II: q = ηP/S = {m.heat_flux:.0f} Вт/м²")
            wall = m.exchange.coefficient("wall"); top = m.exchange.coefficient("top")
            box = dict(facecolor="white", alpha=.9, edgecolor="#dce2e5", pad=3)
            ax.text(.5, .04, bottom_text, transform=ax.transAxes, ha="center", fontsize=8, bbox=box)
            ax.text(.5, .93, f"III: αпов = {top:g} Вт/(м² К), Tвозд = {m.exchange.ambient:g} °C",
                    transform=ax.transAxes, ha="center", fontsize=8, bbox=box)
            ax.text(.98, .5, f"III: αст = {wall:g} Вт/(м² К)", transform=ax.transAxes,
                    ha="right", rotation=90, fontsize=8, bbox=box)
            ax.text(.51 if full else .02, .5, "Ось: ∂T/∂r = 0", transform=ax.transAxes,
                    ha="left", rotation=90, fontsize=8, bbox=box)
        ax.set_xlim(left, m.radius); ax.set_ylim(0, m.height)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("R, м", fontsize=10, color="#525e65", labelpad=12)
        ax.set_ylabel("Z, м", fontsize=10, color="#525e65", labelpad=8)
        ax.tick_params(labelsize=9, colors="#667078", length=3)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3g}".replace(".", ",")))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3g}".replace(".", ",")))
        for spine in ax.spines.values(): spine.set_visible(False)
        self.draw_probe()
        self.draw_idle()
