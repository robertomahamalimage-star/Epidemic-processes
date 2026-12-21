# Lab 10 · Random graphs and activation cascades

How much connectivity does a network need to form a giant component, connect every vertex or sustain an activation cascade? These experiments distinguish the three events. All logarithms are natural. Graphs are simple and undirected. $C_1$ and $C_2$ denote **component sizes** in decreasing order, including ties. A connected graph has $C_2=0$. Diameter entries are conditional on connectivity. A dash means no connected graph was observed.

[Simulation](laboratorio10.py) · [Analysis and plots](plot_laboratorio10.py) · [Tests](test_laboratorio10.py) · [Trial data](lab10/) · [Project overview](README.md)

## 1. Random bipartite graphs

Each side has $m=n/2$ vertices. Flatten the $m\times m$ array of possible cross-part edges in row order. In a sequence of independent Bernoulli trials, the distances between consecutive successes are independent geometric random variables with parameter $p$. Starting at index $-1$, add one such gap at a time and convert each in-range index $k$ to the edge $(\lfloor k/m\rfloor,m+(k\bmod m))$. This samples the exact graph law with expected work proportional to the number of successes plus one, apart from batching. No dense matrix is allocated. At $n=10^6$ this avoids scanning 250 billion pairs per graph.

We generated **20 independent graphs for each of 45 configurations**, including the optional million-vertex size. [All 900 observations](lab10/bipartite.csv) include both component sizes and the number of isolated vertices.

![Giant fraction against branching-process survival and connectivity against the isolation approximation](lab10/bipartite.png)

In panel A the dashed curve is the branching-process limit. In panel B the dashed curves use the Poisson approximation $\exp(-2m^{1-a})$ for the probability of no isolated vertices. Independent samples can produce nonmonotone observed proportions. With 20 trials the binomial standard error can be as large as 0.112.

### A. Emergence of the giant component

For $p=2a/n=a/m$, a newly explored vertex has approximately $\mathrm{Binomial}(m,p)$ unseen neighbors in the opposite part. Early in exploration, collisions and the used parent edge have vanishing effects. The limiting process is a two-type Galton–Watson process with Poisson offspring and mean matrix

$$
M=\begin{pmatrix}0&a\\a&0\end{pmatrix}.
$$

The spectral radius is $a$. Equivalently, two generations return to the original type with expected offspring count $a^2$. The critical value is therefore **$a=1$**. For fixed $a<1$, the largest component has order $\log n$ with high probability. At criticality the largest components have scale $n^{2/3}$. For fixed $a>1$, both types have the same survival probability $s$, the positive solution of

$$
s=1-\exp(-as).
$$

This is the limiting fraction in the giant component. The second-largest component is then of order $\log n$ with high probability.

The table reports mean **$C_1$ / $C_2$ in vertices** across all 20 graphs per cell.

| $a$ | n = 10,000 | n = 100,000 | n = 1,000,000 |
|---:|---:|---:|---:|
| 0.90 | 155.00 / 99.85 | 276.30 / 201.85 | 570.60 / 405.45 |
| 0.95 | 265.45 / 121.55 | 632.30 / 402.65 | 1,208.65 / 900.40 |
| 0.98 | 304.50 / 180.25 | 1,172.55 / 584.35 | 3,333.45 / 1,891.00 |
| 1.00 | 432.95 / 192.95 | 1,895.00 / 877.80 | 7,157.10 / 4,110.40 |
| 1.02 | 684.40 / 207.45 | 3,812.10 / 1,004.85 | 37,368.20 / 4,036.90 |
| 1.05 | 817.20 / 214.65 | 9,029.90 / 842.20 | 92,686.45 / 1,326.15 |
| 1.10 | 1,474.95 / 197.85 | 17,376.65 / 330.45 | 176,931.30 / 459.85 |

At $a=1$, the mean giant fraction falls from 4.33% to 0.72% as $n$ rises from $10^4$ to $10^6$. At $a=1.10$ the million-node graphs have a mean giant fraction of 17.69%, close to the predicted 17.61%. Their mean $C_2$ falls from 4,110 at $a=1$ to 460 at $a=1.10$. This separation is a useful diagnostic of the transition.

### B. Connectivity and effective diameter

Now $p=a\log(m)/m$. Let $I$ count isolated vertices. Its expectation satisfies

$$
\mathbb E I=2m(1-p)^m\sim 2m^{1-a}.
$$

For fixed $a<1$, isolation events on the left side are independent because they use disjoint edge sets. The probability of no isolated left vertex is $(1-(1-p)^m)^m\to0$. For $a>1$, Markov's inequality rules out isolated vertices with high probability.

To check other causes of disconnection, a component of size $2\le k\le m$ needs a spanning tree and no outgoing edges. If $x$ of its vertices lie on the left, its cut contains $km-2x(k-x)\ge km-k^2/2$ possible edges. A union bound over subsets and labeled trees gives

$$
\Pr(\text{some component has size }k)
\le \binom{2m}{k} k^{k-2}p^{k-1}e^{-p(km-k^2/2)}
\le \frac{[2e m p\, e^{-p(m-k/2)}]^k}{pk^2}.
$$

For $k\le m/2$ the bracket is $O(\log m\,m^{-3a/4})$, so the sum starting at $k=2$ tends to zero for $a\ge1$. For larger $k$ it is $O(\log m\,m^{-a/2})$, raised to a power above $m/2$. This also tends to zero after summation. A disconnected graph has a component of size at most $m$.

At $a=1$, $I$ converges to a Poisson variable of mean 2. Indeed, for any fixed $k$, isolating $k$ specified vertices with $x$ on the left requires $km-x(k-x)$ absent edges. Its probability is asymptotic to $m^{-k}$, giving limiting factorial moments $2^k$. Thus the limiting connectivity probability is **0 for $a<1$, $e^{-2}\approx0.135$ for $a=1$, and 1 for $a>1$**.

For each connected graph we sampled 16 distinct sources uniformly and ran breadth-first search (BFS) from each. Pooling distances to every other vertex, $D_{90}$ is the smallest integer hop count covering at least 90% of these ordered pairs. A histogram avoids storing an all-pairs matrix.

Each entry gives **mean vertices outside $C_1$ / connected runs out of 20 / mean $D_{90}$**.

| $a$ | n = 10,000 | n = 100,000 | n = 1,000,000 |
|---:|---:|---:|---:|
| 0.90 | 4.45 / 1 / 6.00 | 5.80 / 0 / – | 6.95 / 0 / – |
| 0.95 | 3.30 / 0 / – | 2.80 / 3 / 6.00 | 3.50 / 0 / – |
| 0.98 | 2.30 / 1 / 6.00 | 1.95 / 1 / 6.00 | 2.35 / 5 / 7.00 |
| 1.00 | 1.45 / 6 / 6.00 | 2.05 / 1 / 6.00 | 2.70 / 1 / 7.00 |
| 1.02 | 1.70 / 6 / 6.00 | 1.80 / 3 / 6.00 | 1.10 / 5 / 7.00 |
| 1.05 | 1.55 / 2 / 6.00 | 1.60 / 3 / 6.00 | 0.95 / 7 / 7.00 |
| 1.10 | 0.95 / 7 / 6.00 | 0.75 / 10 / 6.00 | 0.50 / 10 / 7.00 |
| 1.20 | 0.30 / 15 / 5.13 | 0.15 / 17 / 6.00 | 0.10 / 18 / 6.17 |

In every regime B graph, all vertices outside the largest component were isolated. Thus $C_2$ was 1 whenever disconnected and 0 otherwise. At $n=10^6$ the connected fraction rose from 0/20 at $a=0.90$ to 18/20 at $a=1.20$. Even a large connected graph has short typical paths here. At $a=1.20$ the average of the observed 90th percentiles increased from 5.13 to only 6.17 hops over a hundredfold increase in size.

## 2. Spatial indexing in the unit square

The input consists of independent uniform points. Hash every point $x$ into the cell with integer coordinates $\lfloor x/r\rfloor$. Two points at Euclidean distance less than $r$ differ by less than $r$ in each coordinate, so their cells are identical or adjacent. The implementation checks unordered pairs within each cell and only the lexicographically positive offsets between different cells. Every eligible pair is visited exactly once. Squared distance must be **strictly below** $r^2$.

### Time and storage

- **Implicit graph.** In fixed dimension, each point requires one expected constant-time dictionary insertion. There are at most $n$ occupied cells. The resulting index takes expected $O(n)$ time and $O(n)$ memory to build. One distance comparison decides adjacency of two specified vertices. The `SpatialGrid.neighbors` method searches only the local cells and yields neighbors on demand.
- **Enumeration.** In two dimensions the possible neighbors of a point lie in nine cells of total area at most $9r^2$. Conditional on its position, the expected candidate count is at most $9(n-1)r^2$. Summing over vertices and halving gives at most $9\binom n2 r^2$ expected checks. Including cell visits, expected time is $O(n+n^2r^2)$. This gives $O(\log n)$ checks per vertex at the specified upper scale and $O(1)$ for $r=O(n^{-1/2})$.
- **Output cost.** For $r=\Theta(\sqrt{\log n/n})$, an interior vertex has neighbor probability $\pi r^2$ per other point, and the interior fraction approaches one. Hence $\mathbb E|E|=\Theta(n\log n)$. Writing all edges already costs that much time. The linear-time construction in the question is possible for the implicit index, or for explicit enumeration at the sparse scale. Streaming blocks of at most 65,536 pairs keeps working memory linear. Materializing a compressed sparse row (CSR) adjacency requires $O(n+|E|)$ storage. A pathological concentration of all points in one cell can require quadratic work.

We measured checks on the same 10 point sets at each size under both $r=1/\sqrt{\pi n}$ and $r=\sqrt{\log n/(\pi n)}$. Checks per vertex divide the number of unordered comparisons by $n$. Mean degree is $2|E|/n$. [Grid trials](lab10/grid.csv)

| n | Sparse checks/node | Sparse degree | Log checks/node | Log degree |
|---:|---:|---:|---:|---:|
| 1,000 | 1.385 | 0.969 | 9.202 | 6.621 |
| 10,000 | 1.420 | 0.999 | 12.847 | 9.077 |
| 100,000 | 1.428 | 0.999 | 16.350 | 11.452 |

At $n=100{,}000$ and the logarithmic radius, the grid performed about 1.64 million comparisons per graph versus about 5 billion for an all-pairs scan. In the sparse case the checks per vertex stayed near 1.4 across all sizes.

## 3. Geometric graphs in the unit cube

We sampled independent uniform points in $[0,1]^3$ with ordinary Euclidean distances and no wraparound. Here the index searches at most 27 cells per vertex. The radius is

$$
r=\left(\frac{3a\log n}{4\pi n}\right)^{1/3}.
$$

The model gives an interior mean degree of $(1-1/n)a\log n$. A point within $r$ of a face loses part of its neighborhood. The fraction in this boundary layer is $1-(1-2r)^3\sim6r$, reflecting the cube's surface-to-volume ratio of six.

### Why the threshold changes

Write $v=4\pi r^3/3$. An interior vertex is isolated with probability $(1-v)^{n-1}\sim n^{-a}$. The bulk calculation alone predicts a threshold of 1, as in a periodic cube. Near $j$ intersecting faces, a neighborhood at the intersection retains a fraction $2^{-j}$ of its volume. The corresponding layer contains order $nr^j$ vertices. Up to logarithmic factors the expected isolation contributions therefore have powers

$$
n^{1-j/3-a/2^j},\qquad j=0,1,2,3.
$$

For the upper bound use the smallest available volume fraction in each layer. For the matching powers, restrict the distances to the $j$ faces to at most $r/\log n$. This loses only logarithmic factors in the number of vertices and changes the retained volume fraction by $O(1/\log n)$. Interior, face, edge and corner critical coefficients are respectively $1,4/3,4/3,0$. The face and edge terms explain why the leading connectivity threshold is **$a=4/3$**. The random geometric graph connectivity theorem for a cube gives disconnection with high probability for fixed $a<4/3$ and connectivity with high probability for fixed $a>4/3$ (M. Penrose, *Random Geometric Graphs*, 2003, Chapter 13). The power comparison alone does not resolve the critical window.

### Components and diameter

The [cube data](lab10/cube.csv) cover 20 trials per pair, increased to 100 at $a=1.20$ because connectivity was rare. The extra $a=1.60$ row is an above-threshold control. Each entry gives **mean $C_1$ / mean $C_2$ / connected count**.

| $a$ | n = 1,000 | n = 10,000 | n = 100,000 |
|---:|---:|---:|---:|
| 0.80 | 956.65 / 8.95 / 0 | 9,955.90 / 4.30 / 0 | 99,943.60 / 5.65 / 0 |
| 0.90 | 977.60 / 4.55 / 0 | 9,974.60 / 4.05 / 0 | 99,973.70 / 3.15 / 0 |
| 0.95 | 980.35 / 5.30 / 0 | 9,981.85 / 2.80 / 0 | 99,981.85 / 2.65 / 0 |
| 1.00 | 985.90 / 3.90 / 0 | 9,986.20 / 2.85 / 0 | 99,985.45 / 2.20 / 0 |
| 1.05 | 984.85 / 4.80 / 0 | 9,989.10 / 2.60 / 0 | 99,989.00 / 2.35 / 0 |
| 1.10 | 990.15 / 3.20 / 0 | 9,991.70 / 2.15 / 0 | 99,992.95 / 1.65 / 0 |
| 1.20 | 992.90 / 2.69 / 0 | 9,995.12 / 1.69 / 3 | 99,996.00 / 1.41 / 2 |
| 1.60 | 998.00 / 1.40 / 6 | 9,999.15 / 0.50 / 11 | 99,999.30 / 0.50 / 10 |

For an exact diameter on a connected graph, a BFS from $s$ gives its eccentricity $e(s)=\max_v d(s,v)$. The largest eccentricity seen so far is a lower bound on the diameter. For every $v$, the triangle inequality gives $e(v)\le d(v,s)+e(s)$. Tighten the per-vertex upper bounds with each search, starting at $n-1$, then search a vertex with largest remaining bound. Once that bound is at most the lower bound, the diameter is certified. The method uses linear extra memory and at worst one BFS per vertex.

| n | $a$ | Connected / trials | Mean exact diameter | Range (hops) |
|---:|---:|---:|---:|---:|
| 10,000 | 1.20 | 3 / 100 | 36.67 | 36–37 |
| 100,000 | 1.20 | 2 / 100 | 70.00 | 70 |
| 1,000 | 1.60 | 6 / 20 | 17.50 | 17–19 |
| 10,000 | 1.60 | 11 / 20 | 31.73 | 31–33 |
| 100,000 | 1.60 | 10 / 20 | 61.50 | 61–62 |

At $a=1.20$, the expected degree in the interior is already above $\log n$. Yet for $n=100{,}000$ the largest component missed only four vertices on average and **only 2 of 100 graphs were connected**. The boundary layer contained 18.0% of the points but 289 of 298 isolated vertices (97.0%). At $n=1{,}000$ it contained 58.0% of the points and 316 of 327 isolated vertices. The layer shrinks with $n$ while continuing to account for most isolates. These observations are consistent with a cube threshold higher than the bulk prediction. Even at $a=1.60$, connectivity is far from certain at the tested sizes. The conditional diameter estimates at $a=1.20$ rely on very few graphs.

![Mean isolated vertices in the cube and empirical activation probability at low seed densities](lab10/spatial.png)

## 4. Irreversible two-neighbor bootstrap percolation

Each of 201 independent trials draws a fresh graph with $n=10^4$, $a=3$ and $r=(9\log n/(4\pi n))^{1/3}$. For adjacency matrix $A$, let $x_i(t)$ be 1 for an active node and 0 otherwise. Independent uniforms $U_i$ initialize $x_i(0)=\mathbf{1}\{U_i\le p_0\}$. Every round uses the previous state for all vertices simultaneously.

$$
x_i(t+1)=\max\left(x_i(t),\mathbf{1}\{(Ax(t))_i\ge2\}\right).
$$

The process stops at the first $T$ with $x(T+1)=x(T)$. Each changing round adds at least one active vertex, so $T\le n-\sum_i x_i(0)$. We count changing rounds only. Each graph and set of uniforms is shared across densities to make paired comparisons. Trials at a given density remain independent. [All 1,005 observations](lab10/bootstrap.csv)

| Initial probability | Over 95% active | Fully active | Mean $T$ | Sample SD of $T$ |
|---:|---:|---:|---:|---:|
| 5% | 201/201 | 179/201 (89.1%) | 4.98 | 0.55 |
| 10% | 201/201 | 180/201 (89.6%) | 3.81 | 0.50 |
| 15% | 201/201 | 183/201 (91.0%) | 3.20 | 0.42 |
| 20% | 201/201 | 183/201 (91.0%) | 3.00 | 0.36 |
| 25% | 201/201 | 183/201 (91.0%) | 2.61 | 0.57 |

Every run reached at least 9,997 active vertices. Complete activation is more demanding because an initially inactive vertex of degree zero or one can never activate. Raising $p_0$ from 5% to 25% almost halved the mean convergence time.

### Locating the transition below the assigned grid

Define the finite-size critical density $p_c$ by a 50% chance of ending with **strictly more than 95%** active. All five assigned probabilities are already above the observed transition. To resolve it, sort the uniforms on each graph. The final active set grows monotonically as seeds are added. Binary search finds the smallest prefix whose closure exceeds 9,500 vertices. The last uniform in this prefix is the trial's threshold, and the empirical distribution of those 201 thresholds gives the probability curve in the right panel above.

The sample median is **$p_c\approx0.001076$ (0.108%)**, about 11 initial seeds in expectation. A distribution-free 95% interval for the median from the 87th and 115th ordered thresholds is **0.0992% to 0.1226%**. The ranks follow from the $\mathrm{Binomial}(201,1/2)$ distribution of the number of thresholds below the population median. This estimate applies to the specified finite graph ensemble and success criterion. It does not imply a threshold for complete activation or an infinite-size limit.

### Replaying the median trial

In trial 108, the first 11 seeds activated no additional vertices. Including the next seed activated 4,426 vertices by round 10 and all 10,000 by round 20. The [illustration](lab10/cascade.png) projects the same 3D coordinates at each step. Run `python -m lab10.cascade` to recreate it from the recorded threshold and trial seed.

## Reproduction

The simulations use Python, NumPy and SciPy. Analysis adds pandas and Matplotlib. The reference run used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and Matplotlib 3.10.8. The base seed is 10. Each trial has a separate random stream derived from the experiment and trial identifiers. Changing the worker count preserves the output order and seeds.

Run the following from the repository root to test the algorithms and regenerate both figures from the committed CSVs.

~~~sh
python -m unittest -v test_laboratorio10
python plot_laboratorio10.py
~~~

To repeat the simulations in a separate directory and summarize the resulting data, run

~~~sh
python laboratorio10.py --workers 4 --output rerun
python plot_laboratorio10.py rerun
~~~

For a single experiment, add `--part bipartite`, `--part grid`, `--part cube` or `--part bootstrap` to the simulation command. The default uses one worker and writes to the `lab10` directory. The million-node runs need the most memory. Reduce the worker count on machines with limited RAM.
