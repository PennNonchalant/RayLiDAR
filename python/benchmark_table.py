"""Summarize the raylidar_kitti_eval --compare logs written by scripts/benchmark.ps1 as Markdown tables.

    python python/benchmark_table.py build/benchmark

Accuracy comes from the GT camera rays and does not change between runs. Speed comes from the HDL-64E sweeps and is
reported as mean +- standard deviation over the runs.
"""

import argparse
import re
import statistics
from collections import defaultdict
from pathlib import Path

MODES = ("Mesh", "Gaussian", "Hybrid")
SWEEP_TITLES = {"Mesh only": "Mesh", "Gaussian only": "Gaussian", "Hybrid": "Hybrid"}
ACCURACY_COLUMNS = ("hit", "mean", "median", "rmse", "far_hit", "far_mean", "far_median", "far_rmse", "trace")
SWEEP_FIELDS = {
    "ray_gen": r"Ray generation \(GPU\):\s+([\d.]+)",
    "trace": r"Trace \(GPU\):\s+([\d.]+)",
    "readback": r"Readback \+ points \(CPU\):\s*([\d.]+)",
    "routing": r"Hybrid routing \(CPU\):\s+([\d.]+)",
    "end_to_end": r"End-to-end:\s+([\d.]+)",
}


def parse_log(text):
    """Returns ({mode: accuracy row}, {mode: sweep timings}) for one --compare run."""
    accuracy = {}
    for mode in MODES:
        values = re.search(rf"^{mode}\s+((?:[-\d.]+\s+){{8}}[\d.]+)\s*$", text, re.MULTILINE).group(1).split()
        accuracy[mode] = dict(zip(ACCURACY_COLUMNS, map(float, values)))

    sweeps = {}
    sections = re.split(r"^--- (.+) ---$", text, flags=re.MULTILINE)
    for title, body in zip(sections[1::2], sections[2::2]):
        sweeps[SWEEP_TITLES[title]] = {
            field: float(re.search(pattern, body).group(1)) for field, pattern in SWEEP_FIELDS.items()
        }
    return accuracy, sweeps


def load_runs(directory):
    """Groups the logs by street; files are named <street>_<run>.txt."""
    runs = defaultdict(list)
    for path in sorted(Path(directory).glob("*_*.txt")):
        street = path.stem.split("_")[0]
        runs[street].append(parse_log(path.read_text(encoding="utf-8-sig")))
    return runs


def mean_std(values):
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}"


def accuracy_table(runs):
    lines = [
        "| Street | Mode | Hit % | Median (m) | RMSE (m) | Far hit % | Far median (m) | Far RMSE (m) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for street, street_runs in runs.items():
        accuracy, _ = street_runs[0]
        for mode in MODES:
            row = accuracy[mode]
            lines.append(
                f"| {street} | {mode} | {row['hit']:.2f} | {row['median']:.3f} | {row['rmse']:.3f} "
                f"| {row['far_hit']:.2f} | {row['far_median']:.3f} | {row['far_rmse']:.3f} |"
            )
    return "\n".join(lines)


def speed_table(runs):
    lines = [
        "| Street | Mode | GPU ray gen + trace | Readback + points | Hybrid routing | End-to-end | Scans/s |",
        "|---|---|---|---|---|---|---|",
    ]
    for street, street_runs in runs.items():
        for mode in MODES:
            sweeps = [sweep[mode] for _, sweep in street_runs]
            gpu = [sweep["ray_gen"] + sweep["trace"] for sweep in sweeps]
            end_to_end = [sweep["end_to_end"] for sweep in sweeps]
            routing = mean_std([sweep["routing"] for sweep in sweeps]) if mode == "Hybrid" else "-"
            lines.append(
                f"| {street} | {mode} | {mean_std(gpu)} | {mean_std([sweep['readback'] for sweep in sweeps])} "
                f"| {routing} | {mean_std(end_to_end)} | {1000.0 / statistics.mean(end_to_end):.0f} |"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", help="folder with the <street>_<run>.txt logs")
    args = parser.parse_args()

    runs = load_runs(args.directory)
    run_count = len(next(iter(runs.values())))
    print("Accuracy, GT camera rays (far = GT range >= 30 m)\n")
    print(accuracy_table(runs))
    print(f"\nSpeed, HDL-64E sweep, ms per frame, mean ± std over {run_count} runs\n")
    print(speed_table(runs))


if __name__ == "__main__":
    main()
