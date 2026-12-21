"""Lab 10. Phase transitions in bipartite and spatial random graphs."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, islice, product
from math import log, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

GIANT = (0.90, 0.95, 0.98, 1.00, 1.02, 1.05, 1.10)
CONNECTIVITY = (*GIANT, 1.20)
CUBE = (0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20, 1.60)  # 1.60 is a control
DENSITIES = (0.05, 0.10, 0.15, 0.20, 0.25)
SEED = 10
SOURCES = 16


def adjacency(n, u, v):
    """Undirected sparse graph from pairs listed once, including isolated nodes."""
    rows, cols = np.concatenate((u, v)), np.concatenate((v, u))
    return csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n))


def bipartite_graph(n, p, rng):
    """Skip failures in the flattened (n/2) by (n/2) Bernoulli matrix."""
    if n <= 0 or n % 2 or not 0 <= p <= 1:
        raise ValueError("Require positive even n and a probability in [0, 1]")
    if p == 0:
        return csr_matrix((n, n))
    m = n // 2
    # Draw more gaps if necessary. Only stop after passing the last possible edge.
    batches = []
    last = -1
    while last < m * m:
        remaining = m * m - last - 1
        size = min(1_000_000, int(remaining * p) + 32)
        indices = last + np.cumsum(rng.geometric(p, size=size))
        batches.append(indices[indices < m * m])
        last = int(indices[-1])
    u, v = np.divmod(np.concatenate(batches), m)
    return adjacency(n, u.astype(np.int32), (m + v).astype(np.int32))


def component_sizes(graph):
    """Sizes of the two largest components, with C2=0 for connected graphs."""
    number, labels = connected_components(graph, directed=False)
    if number == 1:
        return graph.shape[0], 0
    sizes = np.partition(np.bincount(labels), -2)
    return sizes[-1], sizes[-2]


def bfs_distances(graph, source):
    """Compute one distance vector from a BFS tree on a connected symmetric CSR."""
    order, parent = breadth_first_order(graph, source, directed=True)
    if order.size != graph.shape[0]:
        raise ValueError("Distances require a connected graph")
    # The children of a BFS layer form the next contiguous block in BFS order.
    children = np.bincount(parent[order[1:]], minlength=order.size)
    distance = np.empty(order.size, dtype=np.int32)
    left, right, depth = 0, 1, 0
    while left < right:
        layer = order[left:right]
        distance[layer] = depth
        left, right = right, right + children[layer].sum()
        depth += 1
    return distance


def effective_diameter(graph, rng, sources=SOURCES):
    """90th percentile of distances from uniform sources to all other vertices."""
    n = graph.shape[0]
    histogram = np.zeros(n, dtype=np.int64)
    for vertex in rng.choice(n, min(n, sources), replace=False):
        histogram += np.bincount(bfs_distances(graph, vertex), minlength=n)
    histogram[0] = 0
    return np.searchsorted(histogram.cumsum(), (9 * histogram.sum() + 9) // 10)


def exact_diameter(graph):
    """Certify the diameter by tightening eccentricity bounds with each BFS."""
    n = graph.shape[0]
    upper = np.full(n, n - 1, dtype=np.int32)
    lower = 0
    source = 0
    while upper[source] > lower:
        distances = bfs_distances(graph, source)
        eccentricity = distances.max()
        lower = max(lower, eccentricity)
        # Any path from v through source to w has length <= d(v, source) + ecc(source).
        np.minimum(upper, distances + eccentricity, out=upper)
        source = upper.argmax()
    return lower


def bipartite_trial(job):
    regime, n, a, trial = job
    rng = np.random.default_rng([SEED, ord(regime), n, round(a * 100), trial])
    m = n // 2
    p = a / m if regime == "A" else a * log(m) / m
    graph = bipartite_graph(n, p, rng)
    c1, c2 = component_sizes(graph)
    isolated = np.count_nonzero(np.diff(graph.indptr) == 0)
    d90 = effective_diameter(graph, rng) if regime == "B" and c1 == n else None
    return [(regime, n, a, trial, c1, c2, isolated, d90)]


class SpatialGrid:
    """Implicit geometric graph with linear storage for fixed dimension."""

    def __init__(self, points, radius):
        self.points = np.asarray(points, dtype=float)
        self.radius = radius
        n, dimension = self.points.shape
        if radius <= 0 or n == 0:
            raise ValueError("Require a positive radius and a nonempty point set")
        self.cells = {}
        for i, key in enumerate(np.floor(self.points / radius).astype(int).tolist()):
            self.cells.setdefault(tuple(key), []).append(i)
        # One orientation of each pair of distinct neighboring cells.
        self.offsets = [step for step in product((-1, 0, 1), repeat=dimension)
                        if step > (0,) * dimension]

    def neighbors(self, node):
        """Query a single vertex without materializing the adjacency matrix."""
        point = self.points[node]
        cell = np.floor(point / self.radius).astype(int)
        for key in product(*(range(x - 1, x + 2) for x in cell)):
            for other in self.cells.get(key, ()):
                delta = point - self.points[other]
                if other != node and delta @ delta < self.radius**2:
                    yield other

    def candidate_pairs(self):
        for cell, nodes in self.cells.items():
            yield from combinations(nodes, 2)
            for offset in self.offsets:
                key = tuple(x + dx for x, dx in zip(cell, offset))
                other = self.cells.get(key)
                if other:
                    yield from product(nodes, other)

    def edge_blocks(self):
        """Yield (distance checks, accepted pairs) in bounded-memory batches."""
        candidates = self.candidate_pairs()
        while True:
            pairs = np.fromiter(islice(candidates, 65_536), dtype=(np.int32, 2))
            if not len(pairs):
                break
            delta = self.points[pairs[:, 0]] - self.points[pairs[:, 1]]
            squared = np.einsum("ij,ij->i", delta, delta)
            yield len(pairs), pairs[squared < self.radius**2]

    def graph(self):
        """Materialize adjacency only when a downstream algorithm requires it."""
        blocks = [edges for _, edges in self.edge_blocks()]
        if not blocks:
            return csr_matrix((len(self.points), len(self.points)))
        u, v = np.concatenate(blocks).T
        return adjacency(len(self.points), u, v)


def grid_trial(job):
    n, mode, trial = job
    rng = np.random.default_rng([SEED, 2, n, trial])
    radius = sqrt((log(n) if mode == "log" else 1) / (pi * n))
    grid = SpatialGrid(rng.random((n, 2)), radius)
    checks = edges = 0
    for tested, accepted in grid.edge_blocks():
        checks += tested
        edges += len(accepted)
    return [(n, mode, trial, checks, edges)]


def cube_radius(n, a):
    return (3 * a * log(n) / (4 * pi * n)) ** (1 / 3)


def cube_trial(job):
    n, a, trial = job
    rng = np.random.default_rng([SEED, 3, n, round(a * 100), trial])
    points = rng.random((n, 3))
    radius = cube_radius(n, a)
    graph = SpatialGrid(points, radius).graph()
    c1, c2 = component_sizes(graph)
    isolated = np.diff(graph.indptr) == 0
    boundary = ((points < radius) | (points > 1 - radius)).any(axis=1)
    diameter = exact_diameter(graph) if c1 == n else None
    return [(n, a, trial, c1, c2, isolated.sum(), boundary.sum(),
             (isolated & boundary).sum(), diameter)]


def bootstrap(graph, initial, *, history=None):
    """Run synchronous two-neighbor activation, optionally saving states from round 0."""
    active = np.array(initial, dtype=bool, copy=True)
    rounds = 0
    while True:
        if history is not None:
            history.append(active.copy())
        new = (graph @ active >= 2) & ~active
        if not new.any():
            return np.count_nonzero(active), rounds
        active |= new
        rounds += 1


def cascade_threshold(graph, uniforms):
    """Smallest coupled seed probability producing strictly over 95% activation."""
    ordered = np.sort(uniforms)
    # Zero seeds fail and all seeds succeed. More seeds can only add activations.
    low, high = 0, len(ordered)
    while high - low > 1:
        mid = (low + high) // 2
        total, _ = bootstrap(graph, uniforms <= ordered[mid - 1])
        if 100 * total > 95 * len(ordered):
            high = mid
        else:
            low = mid
    return ordered[high - 1]


def bootstrap_inputs(trial):
    """Recreate the graph and coupled seed draws for one recorded trial."""
    n = 10_000
    rng = np.random.default_rng([SEED, 4, trial])
    points = rng.random((n, 3))
    graph = SpatialGrid(points, cube_radius(n, 3)).graph()
    return points, graph, rng.random(n)


def bootstrap_trial(trial):
    _, graph, uniforms = bootstrap_inputs(trial)
    threshold = cascade_threshold(graph, uniforms)
    rows = []
    for p0 in DENSITIES:
        initial = uniforms <= p0
        total, rounds = bootstrap(graph, initial)
        rows.append((trial, p0, initial.sum(), total, rounds, threshold))
    return rows


def write_trials(path, fields, jobs, worker, workers):
    """Preserve parameter order independently of how the work is distributed."""
    # Keep the previous results available until every trial has completed.
    pending = path.with_suffix(".csv.part")
    with pending.open("w", newline="") as output, ProcessPoolExecutor(workers) as pool:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(fields.split())
        for rows in pool.map(worker, jobs):
            writer.writerows(rows)
    pending.replace(path)
    print(f"Wrote {path}", flush=True)


def run_bipartite(directory, workers, trials=20):
    jobs = ((regime, n, a, trial)
            for regime, values in [("A", GIANT), ("B", CONNECTIVITY)]
            for n in (10_000, 100_000, 1_000_000)
            for a in values for trial in range(trials))
    write_trials(directory / "bipartite.csv", "regime n a trial c1 c2 isolated d90",
                 jobs, bipartite_trial, workers)


def run_grid(directory, workers, trials=10):
    jobs = product((1_000, 10_000, 100_000), ("sparse", "log"), range(trials))
    write_trials(directory / "grid.csv", "n regime trial checks edges", jobs, grid_trial, workers)


def run_cube(directory, workers, trials=20):
    # Connectivity is rare even at the largest assigned a. Increase precision there.
    jobs = ((n, a, trial)
            for n in (1_000, 10_000, 100_000) for a in CUBE
            for trial in range(5 * trials if a == 1.20 else trials))
    fields = "n a trial c1 c2 isolated boundary isolated_boundary diameter"
    write_trials(directory / "cube.csv", fields, jobs, cube_trial, workers)


def run_bootstrap(directory, workers, trials=201):
    fields = "trial p0 initial final rounds threshold"
    write_trials(directory / "bootstrap.csv", fields, range(trials), bootstrap_trial, workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("lab10"))
    parser.add_argument("--workers", type=int, default=1, help="parallel worker processes")
    experiments = {"bipartite": run_bipartite, "grid": run_grid,
                   "cube": run_cube, "bootstrap": run_bootstrap}
    parser.add_argument("--part", choices=experiments, help="default: run all experiments")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, run in experiments.items():
        if args.part is None or args.part == name:
            run(args.output, args.workers)


if __name__ == "__main__":
    main()
