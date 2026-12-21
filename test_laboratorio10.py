"""Small exact checks for the random graph experiments."""

import unittest
from math import log, pi

import numpy as np
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist

import laboratorio10 as lab


class GraphTests(unittest.TestCase):
    def test_bipartite_support_and_endpoints(self):
        rng = np.random.default_rng(42)
        for p in (0, 0.3, 1):
            graph = lab.bipartite_graph(100, p, rng)
            self.assertEqual(graph.shape, (100, 100))
            self.assertEqual(graph[:50, :50].nnz + graph[50:, 50:].nnz, 0)
            self.assertEqual((graph != graph.T).nnz, 0)
            np.testing.assert_array_equal(graph.data, 1)
            self.assertLessEqual(abs(graph.nnz / 2 - 2500 * p), 0 if p in (0, 1) else 125)
        with self.assertRaises(ValueError):
            lab.bipartite_graph(11, 0.5, rng)

    def test_component_ties_and_isolates(self):
        graph = lab.adjacency(7, [0, 1, 3, 4], [1, 2, 4, 5])
        self.assertEqual(lab.component_sizes(graph), (3, 3))
        with self.assertRaises(ValueError):
            lab.bfs_distances(graph, 0)
        empty = lab.bipartite_graph(20, 0, np.random.default_rng(10))
        self.assertEqual(lab.component_sizes(empty), (1, 1))

    def test_diameters_against_all_pairs(self):
        rng = np.random.default_rng(42)
        for n in (2, 7, 40):
            # A path guarantees connectivity. Add shortcuts for irregular layers.
            u, v = np.triu_indices(n, k=1)
            use = (v == u + 1) | (rng.random(len(u)) < 0.1)
            graph = lab.adjacency(n, u[use], v[use])
            self.assertEqual(lab.component_sizes(graph), (n, 0))
            expected = shortest_path(graph, method="FW", unweighted=True)
            for i in range(n):
                np.testing.assert_array_equal(lab.bfs_distances(graph, i), expected[i])
            self.assertEqual(lab.exact_diameter(graph), expected.max())
            d90 = np.quantile(expected[expected > 0], 0.9, method="inverted_cdf")
            self.assertEqual(lab.effective_diameter(graph, rng, sources=n), d90)


class SpatialTests(unittest.TestCase):
    def test_grid_matches_brute_force(self):
        rng = np.random.default_rng(15)
        for dim in (2, 3):
            points = rng.random((150, dim))
            for radius in (0.01, 0.2, 1.2):
                expected = cdist(points, points) < radius
                np.fill_diagonal(expected, False)
                grid = lab.SpatialGrid(points, radius)
                np.testing.assert_array_equal(grid.graph().toarray(), expected)
                for node in range(len(points)):
                    self.assertEqual(sorted(grid.neighbors(node)), list(np.flatnonzero(expected[node])))

    def test_strict_radius_and_duplicate_points(self):
        points = [[0, 0], [0.25, 0], [0.5, 0], [0.5, 0], [1, 1]]
        graph = lab.SpatialGrid(points, 0.25).graph()
        self.assertEqual(graph.nnz, 2)
        self.assertEqual(graph[2, 3], 1)
        self.assertEqual(lab.component_sizes(graph), (2, 1))

    def test_cube_volume(self):
        n = 10_000
        r = lab.cube_radius(n, 3)
        self.assertAlmostEqual(n * 4 * pi * r**3 / 3, 3 * log(n))


class BootstrapTests(unittest.TestCase):
    def test_synchronous_cascade_and_fixed_point(self):
        graph = lab.adjacency(6, [0, 1, 1, 2, 2, 3], [2, 2, 3, 3, 4, 4])
        self.assertEqual(lab.bootstrap(graph, [1, 1, 0, 0, 0, 0]), (5, 3))
        self.assertEqual(lab.bootstrap(graph, [1, 0, 0, 0, 0, 0]), (1, 0))
        self.assertEqual(lab.bootstrap(graph, np.ones(6)), (6, 0))

    def test_history_includes_initial_state_and_each_changing_round(self):
        graph = lab.adjacency(4, [0, 1, 1, 2], [2, 2, 3, 3])
        history = []
        self.assertEqual(lab.bootstrap(graph, [1, 1, 0, 0], history=history), (4, 2))
        np.testing.assert_array_equal(history, [[1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]])

    def test_threshold_strictly_over_95_percent(self):
        # A clique of 19 activates with two seeds. The isolated 20th must be seeded.
        graph = lab.adjacency(20, *np.triu_indices(19, k=1))
        uniforms = np.arange(20) / 20
        self.assertEqual(lab.cascade_threshold(graph, uniforms), 0.95)
        uniforms[[0, -1]] = uniforms[[-1, 0]]
        self.assertEqual(lab.cascade_threshold(graph, uniforms), 0.10)


if __name__ == "__main__":
    unittest.main()
