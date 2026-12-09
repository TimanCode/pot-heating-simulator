import argparse
from pathlib import Path
from physics.model import Experiment
from simulation.worker import run_experiment
from storage.results import load_project, save_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    model = load_project(args.project) if args.project else Experiment()
    def progress(data):
        s = data["frame"]["stats"]
        print(f"t={s['time']:.2f} s; Tmin={s['minimum']:.4f}; Tmean={s['mean']:.4f}", flush=True)
    result = run_experiment(model, progress)
    save_results(args.output, model, result)
    print(result["reason"], result["message"], result["history"][-1]["time"], "s")


if __name__ == "__main__": main()
