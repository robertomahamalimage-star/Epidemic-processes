# Epidemic processes on networks

How does a local change become a network-wide cascade? These three Python studies explore that question with branching processes, differential equations and random graphs of up to **one million nodes**.

## One extra seed changed the outcome

In this model, a node activates when at least two of its neighbors are active. On one 10,000-node network, 11 seeds triggered no further activity. Adding a twelfth activated **the entire network in 20 rounds**.

[![Three views of the same network. The number of active nodes grows from 12 to 4,426 to 10,000 over 20 rounds.](lab10/cascade.png)](laboratorio10.md#4-irreversible-two-neighbor-bootstrap-percolation)

Gold marks the initial seeds, teal marks nodes activated by their neighbors and blue marks inactive nodes. This trial had the median activation threshold across 201 networks. The tipping point varies with the graph and seed placement.

[Read the cascade analysis](laboratorio10.md#locating-the-transition-below-the-assigned-grid) · [Reproduce the figure](lab10/cascade.py) · [Explore the data](lab10/bootstrap.csv)

## Three studies

| Study | Approach | Finding |
|---|---|---|
| **[Branching and extinction](laboratorio8.md)** · [Code](laboratorio8.py) | Monte Carlo simulation and exact extinction probabilities | When offspring rates alternate between 1.5 and ⅔, extinction is certain even though the arithmetic mean exceeds one. |
| **[Misinformation spread](laboratorio9.md)** · [Code](laboratorio9.py) | 15 coupled differential equations and 23 scenarios | In the baseline network, prioritizing high-reach accounts and temporarily limiting sharing cut peak prevalence from **5.11% to 0.31%**. |
| **[Random graphs and cascades](laboratorio10.md)** · [Code](laboratorio10.py) | Sparse graph sampling, spatial hashing and breadth-first search | In million-node bipartite graphs with mean degree 1.1, the largest component averaged **17.69%** of nodes. Branching theory predicts **17.61%**. |

These studies grew out of coursework in computer-aided simulation. Each report documents the model assumptions, experiments and limitations.

## Run locally

The reports, figures and [trial data](lab10/) are available without installation. To run the code, use Python 3.12 and the pinned [dependencies](requirements.txt).

```bash
git clone https://github.com/robertomahamalimage-star/Epidemic-processes.git
cd Epidemic-processes
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m lab10.cascade
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

| Task | Command |
|---|---|
| Compare simulated and exact extinction probabilities | `python laboratorio8.py` |
| Run all misinformation scenarios | `python laboratorio9.py` |
| Summarize the saved graph trials and redraw the plots | `python plot_laboratorio10.py` |
| Run the test suite | `python -m unittest -v` |

The [full graph experiments](laboratorio10.md#reproduction) take longer. Use `python laboratorio10.py --part grid --output rerun` for a smaller experiment that leaves the published data intact.
