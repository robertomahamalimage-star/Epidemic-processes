"""Reproduce the README illustration with python -m lab10.cascade."""

import csv
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from laboratorio10 import bootstrap, bootstrap_inputs

DIRECTORY = Path(__file__).parent


def median_trial():
    # The five initial densities share a graph and a threshold in each trial.
    with (DIRECTORY / "bootstrap.csv").open() as source:
        thresholds = {int(row["trial"]): float(row["threshold"]) for row in csv.DictReader(source)}
    trial = sorted(thresholds, key=thresholds.get)[len(thresholds) // 2]
    return trial, thresholds[trial]


def plot_cascade(points, history):
    # Project the original 3D coordinates into the same view at each time step.
    projection = np.array([[0.866, -0.38], [-0.866, -0.38], [0, 0.925]])
    xy = (points - 0.5) @ projection
    corners = np.array(list(product([0, 1], repeat=3)))
    vertices = (corners - 0.5) @ projection
    fig, panels = plt.subplots(1, 3, figsize=(12, 4.1), facecolor="#0b192c")
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0, top=1, wspace=0)
    last = len(history) - 1
    for ax, step in zip(panels, (0, last // 2, last)):
        ax.set(aspect="equal", xlim=(-1.24, 1.24), ylim=(-1.23, 1.4))
        ax.axis("off")
        for i, j in zip(*np.triu_indices(8, 1)):
            if np.count_nonzero(corners[i] != corners[j]) == 1:
                ax.plot(*vertices[[i, j]].T, color="#647f9a", lw=0.75, alpha=0.55)
        active = history[step]
        ax.scatter(*xy[~active].T, s=1.6, color="#7395bd", alpha=0.33, linewidths=0)
        ax.scatter(*xy[active].T, s=2.4, color="#40edce", alpha=0.62, linewidths=0)
        ax.scatter(*xy[history[0]].T, s=28, color="#ffca64", edgecolors="#142439",
                   linewidths=0.7, zorder=3)
        ax.text(0, 1.14, f"ROUND {step}", ha="center", color="#a6bfd8", weight="bold", size=11)
        ax.text(0, -1.05, f"{active.sum():,} active", ha="center", color="white",
                weight="bold", size=16)
    fig.savefig(DIRECTORY / "cascade.png", dpi=180)
    plt.close(fig)


def main():
    trial, threshold = median_trial()
    points, graph, uniforms = bootstrap_inputs(trial)
    print(f"Trial {trial}, threshold {threshold:.6%}")
    below = uniforms < threshold
    total, rounds = bootstrap(graph, below)
    print(f"{below.sum()} seeds reached {total:,} nodes in {rounds} rounds")

    history = []
    at_threshold = uniforms <= threshold
    total, rounds = bootstrap(graph, at_threshold, history=history)
    print(f"{at_threshold.sum()} seeds reached {total:,} nodes in {rounds} rounds")
    plot_cascade(points, history)


if __name__ == "__main__":
    main()
