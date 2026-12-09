import csv
import json
from pathlib import Path
import numpy as np
from scipy.sparse import save_npz
from physics.model import Experiment
from numerics.mesh import generate
from numerics.assembly import assemble


def save_project(path, model):
    Path(path).write_text(json.dumps(model.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def load_project(path):
    return Experiment.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def save_results(folder, model, data):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_project(folder/"project.json", model)
    frames, history = data["frames"], data["history"]
    mesh = generate(model)
    np.savez_compressed(folder/"solution.npz", points=mesh.points, triangles=mesh.triangles,
                        times=[f["stats"]["time"] for f in frames],
                        temperature=[f["temperature"] for f in frames])
    np.savez_compressed(folder/"phase_change.npz", times=[f["stats"]["time"] for f in frames],
                        latent_energy=[f["latent_energy_field"] for f in frames])
    with (folder/"history.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader(); writer.writerows(history)
    last = history[-1]
    report = dict(reason=data["reason"], message=data.get("message", ""),
                  heating_time_seconds=last["time"] if data["reason"] == "target" else None,
                  resolution_seconds=last["dt"], final=last,
                  diagnostics=data.get("diagnostics", {}), steady_minimum=data.get("steady_minimum"))
    report["warning"] = data.get("warning", "")
    report["first_boiling_time_seconds"] = data.get("first_boiling_time")
    (folder/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    actual = Experiment.from_dict(model.to_dict())
    matrices = assemble(actual, mesh)
    np.savez_compressed(folder/"boundary_vectors.npz", flux_rhs=matrices.flux_rhs,
                        robin_rhs=matrices.robin_rhs, **matrices.boundary_weights)
    for name in ("mass_consistent", "mass", "conductivity", "convection", "stabilization", "operator", "robin"):
        save_npz(folder/(name+".npz"), getattr(matrices, name).tocsr())
    velocity = matrices.flow.velocity(mesh.points[:, 0], mesh.points[:, 1])
    np.savez_compressed(folder/"velocity.npz", points=mesh.points, radial=velocity[:, 0], vertical=velocity[:, 1])


def load_results(folder):
    folder = Path(folder)
    model = load_project(folder/"project.json")
    report = json.loads((folder/"report.json").read_text(encoding="utf-8"))
    with (folder/"history.csv").open(encoding="utf-8-sig", newline="") as f:
        history = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    mesh = generate(model)
    with np.load(folder/"solution.npz", allow_pickle=False) as arrays:
        if arrays["temperature"].shape[1:] != (len(mesh.points),):
            raise ValueError("размер поля не соответствует проекту")
        frames = []
        times = np.array([h["time"] for h in history])
        for time, temperature in zip(arrays["times"], arrays["temperature"]):
            index = int(np.argmin(np.abs(times-time)))
            frames.append(dict(temperature=temperature.copy(), stats=history[index], reason=report["reason"], message=report["message"]))
    if (folder/"phase_change.npz").exists():
        with np.load(folder/"phase_change.npz", allow_pickle=False) as phase:
            expected = (len(frames), len(mesh.points))
            if phase["latent_energy"].shape != expected or not np.allclose(phase["times"], [f["stats"]["time"] for f in frames]):
                raise ValueError("неверная история энергии парообразования")
            for frame, energy in zip(frames, phase["latent_energy"]): frame["latent_energy_field"] = energy.copy()
    return model, dict(frames=frames, history=history, reason=report["reason"], message=report["message"],
                       first_boiling_time=report.get("first_boiling_time_seconds"),
                       diagnostics=report["diagnostics"], steady_minimum=report.get("steady_minimum"), warning=report.get("warning", ""))
