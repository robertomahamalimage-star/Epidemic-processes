"""Summarize Lab 10 trial CSVs and regenerate both figures without resimulation."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from scipy.optimize import brentq
from scipy.stats import binom

COLORS = ("#086c70", "#bc4c21", "#4347a0")


def survival(a):
    """Positive Galton-Watson survival root above the critical point."""
    if a <= 1:
        return 0.0
    return brentq(lambda x: -np.expm1(-a * x) - x, 1e-12, 1)


def panels():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    return fig, axes


def bipartite_figure(data, path):
    fig, (giant, connectivity) = panels()
    a = np.linspace(0.9, 1.1, 201)
    giant.plot(a, [survival(x) for x in a], "--", color="#222832", label="GW limit")
    a = np.linspace(0.9, 1.2, 301)
    for (n, frame), color, marker in zip(data.groupby("n"), COLORS, ("o", "s", "^")):
        label = f"{n:,} nodes"
        size = frame[frame.regime == "A"].groupby("a").c1.mean() / n
        giant.plot(size.index, size, marker=marker, markersize=5, color=color, label=label)
        b = frame[frame.regime == "B"]
        connected = b.d90.notna().groupby(b.a).mean()
        connectivity.scatter(connected.index, connected, marker=marker, color=color,
                             s=34, label=label, zorder=3)
        connectivity.plot(a, np.exp(-2 * (n / 2) ** (1 - a)), "--", color=color, alpha=0.8)

    giant.set(title="A   Largest component", ylabel="Mean fraction of all nodes")
    giant.set_xticks([0.9, 0.95, 0.98, 1.0, 1.02, 1.05, 1.1])
    giant.set_yticks(np.arange(0, 0.19, 0.03))
    connectivity.set(title="B   Connected graphs", ylabel="Share of 20 trials", ylim=(-0.03, 1))
    for ax in (giant, connectivity):
        ax.axvline(1, color="#8997a2", lw=1, zorder=0)
        ax.set_xlabel("Parameter a")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def spatial_figure(cube, cascades, path):
    fig, (isolates, activation) = panels()
    for (n, frame), color in zip(cube.groupby("n"), COLORS):
        means = frame.groupby("a").isolated.mean()
        isolates.plot(means.index, means, "o-", color=color, label=f"{n:,} nodes")
    isolates.axvline(4 / 3, color="#505f70", ls="--", label="Cube threshold")
    isolates.set(title="Isolation in the unit cube", xlabel="Parameter a",
                 ylabel="Mean number of isolated nodes", ylim=(0, None))
    isolates.legend(frameon=False, fontsize=9)

    # Each graph uses one coupled set of uniforms across all seed densities.
    thresholds = np.sort(cascades.groupby("trial").threshold.first())
    n = len(thresholds)
    k = int(binom.ppf(0.025, n, 0.5))
    median = np.median(thresholds)
    lo, hi = thresholds[k - 1], thresholds[-k]
    print(f"Median threshold {median:.5%}, 95% interval [{lo:.5%}, {hi:.5%}]")
    activation.step(np.r_[0, thresholds], np.arange(n + 1) / n, where="post", color=COLORS[0])
    activation.axvspan(lo, hi, color=COLORS[1], alpha=0.15, label="95% median interval")
    activation.scatter(median, 0.5, color=COLORS[1], zorder=3, label=f"Median {median:.3%}")
    activation.set(title="Two-neighbor cascade", xlabel="Initial activation probability",
                   ylabel="Probability of over 95% activation", xlim=(0, None), ylim=(0, 1.03))
    activation.xaxis.set_major_formatter(PercentFormatter(1, decimals=2))
    activation.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    activation.legend(loc="lower right", frameon=False, fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path("lab10"))
    directory = parser.parse_args().directory
    bip = pd.read_csv(directory / "bipartite.csv")
    grid = pd.read_csv(directory / "grid.csv")
    cube = pd.read_csv(directory / "cube.csv")
    cascades = pd.read_csv(directory / "bootstrap.csv")

    for frame, keys, distance in [(bip, ["regime", "n", "a"], "d90"),
                                  (cube, ["n", "a"], "diameter")]:
        summary = frame.assign(connected=frame.c1 == frame.n).groupby(keys).agg(
            trials=("trial", "size"), c1=("c1", "mean"), c2=("c2", "mean"),
            isolated=("isolated", "mean"), connected=("connected", "sum"),
            mean_distance_metric=(distance, "mean"))
        print(summary.round(3).to_string())

    grid["checks_per_node"] = grid.checks / grid.n
    grid["mean_degree"] = 2 * grid.edges / grid.n
    print(grid.groupby(["regime", "n"])[["checks_per_node", "mean_degree"]].mean().round(3))
    cascades["success"] = cascades.final > 9_500
    cascades["full"] = cascades.final == 10_000
    print(cascades.groupby("p0").agg(success=("success", "sum"), full=("full", "sum"),
                                     mean_T=("rounds", "mean"), sd_T=("rounds", "std")))
    bipartite_figure(bip, directory / "bipartite.png")
    spatial_figure(cube, cascades, directory / "spatial.png")


if __name__ == "__main__":
    main()
