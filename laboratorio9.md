# Lab 9 · Misinformation in a heterogeneous online population

[Simulation](laboratorio9.py) · [Tests](test_laboratorio9.py) · [Project overview](README.md)

**Question.** If the platform can protect 600 users a day, should it prioritize the people most likely to believe a claim or the people whose posts reach the most readers?

In the simulated network, **hub priority plus 21 days of throttling** gives the smallest peak. The share of users spreading the claim peaks at 0.311%, down from 5.110% under ordinary moderation. The recommendation depends on network structure. Removing the extra weight on hub posts reverses the ranking of the two targeted campaigns.

![Baseline spreaders by group, throttling alone, and three allocation strategies with and without throttling](laboratorio9.png)

The upper left panel uses each group's own population as its denominator. The other panels use all 100,000 users. Shading marks temporary throttling. The bottom panels share a vertical scale so the change in peak height is directly visible.

## 1. Population, exposure and transitions

The parameters below are illustrative. Time is in days. Index $i$ denotes a reader group and $j$ a source group, in the order shown. Activity counts opportunities to see a post. Susceptibility is the probability of starting to share after an effective exposure.

| Group | Users $N_i$ | Activity $a_i$ per day | Susceptibility $p_i$ | Initial latent | Initial active |
|---|---:|---:|---:|---:|---:|
| Regular | 75,000 | 3 | 0.08 | 45 | 0 |
| High susceptibility | 20,000 | 4 | 0.17 | 5 | 0 |
| Hubs | 5,000 | 7 | 0.10 | 0 | 10 |

Each user occupies one of five states. $S_i$ counts susceptible users, $L_i$ hesitant users who quietly share unverified posts, and $A_i$ committed spreaders. $M_i$ counts detected users whose posts the platform suppresses completely. $R_i$ counts temporarily protected users who have lost interest, debunked the claim or received a label. Initially $M_i=R_i=0$ and $S_i=N_i-L_i-A_i$.

### Directed feeds

Let $C_{ij}$ be the share of reader $i$'s feed drawn from group $j$. Start with the matrix $B$ and multiply the weight of hub posts in non-hub feeds by $h$. Normalize each row to keep activity fixed.

$$
B=\begin{pmatrix}
0.83&0.12&0.05\\
0.45&0.50&0.05\\
0.60&0.20&0.20
\end{pmatrix},
\qquad
W=\begin{pmatrix}
1&1&h\\
1&1&h\\
1&1&1
\end{pmatrix},
\qquad
C_{ij}=\frac{B_{ij}W_{ij}}{\sum_k B_{ik}W_{ik}}.
$$

At the default $h=5$, hubs represent 5% of users yet supply $0.25/1.20=20.83\%$ of regular users' feeds. In the reverse direction, regular users supply 60% of hub feeds. The high-susceptibility group draws 41.67% of its feed from its own 20% of the population, modeling an echo chamber. Setting $h=1$ removes the extra hub boost while preserving the original mixing patterns.

### Mean-field derivation

Assume a reader samples sources independently and uniformly within the selected source group. A source from $j$ is active with probability $A_j/N_j$ or latent with probability $L_j/N_j$. Latent sharing has relative effectiveness $\eta=0.35$. Averaging over source groups, multiplying by activity, susceptibility and a forwarding multiplier $f(t)$ gives the rate per susceptible user

$$
\lambda_i(t)=a_i p_i f(t)\sum_j C_{ij}\frac{A_j+\eta L_j}{N_j}.
$$

Over a short interval $\Delta t$, the expected number of new hesitant spreaders is $\lambda_i S_i\Delta t+o(\Delta t)$. Other transitions follow independent constant hazards, except for the controlled label flow $u_i(t)$ measured in users per day.

| Transition | Meaning | Rate per user per day |
|---|---|---:|
| $L\to A$ | Becoming convinced | $\sigma=0.25$ |
| $L\to R$ | Disengaging before conviction | $\gamma_L=0.10$ |
| $A\to R$ | Debunking or losing interest | $\gamma_A=0.15$ |
| $L\to M$ | Early detection | $m\delta_L=0.08m$ |
| $A\to M$ | Active spreader detection | $m\delta_A=0.06m$ |
| $M\to R$ | Leaving restriction after disengagement | $\rho=0.25$ |
| $R\to S$ | Forgetting or encountering a reframed variant | $\omega=1/D$ |

Moderation operates from day zero, with baseline intensity $m=1$. The baseline mean protection duration is $D=45$ days. Taking inflows minus outflows and passing to the continuous-time limit gives 15 coupled ODEs, five per group.

$$
\begin{aligned}
\dot S_i &= \omega R_i-\lambda_iS_i-u_i,\\
\dot L_i &= \lambda_iS_i-(\sigma+\gamma_L+m\delta_L)L_i,\\
\dot A_i &= \sigma L_i-(\gamma_A+m\delta_A)A_i,\\
\dot M_i &= m\delta_LL_i+m\delta_AA_i-\rho M_i,\\
\dot R_i &= \gamma_LL_i+\gamma_AA_i+\rho M_i+u_i-\omega R_i.
\end{aligned}
$$

Every flow appears with opposite signs in two equations. Therefore $\dot S_i+\dot L_i+\dot A_i+\dot M_i+\dot R_i=0$ and each group retains exactly $N_i$ users. Restriction leaves accounts in the population. All outflows vanish when their source state is empty, including label delivery, so nonnegative initial counts remain nonnegative.

## 2. Capacity and rollout

Labels start at $t_0=14$ and continue through follow-up. A successful label moves one susceptible user directly to $R$. After protection expires, a user can receive another label. The budget counts deliveries, including repeats.

| Allocation | Relative weights $w$ in group order |
|---|---|
| Proportional to current susceptible counts | $(1,1,1)$ |
| Hub priority | $(1,1,6)$ |
| High-susceptibility priority | $(1,6,1)$ |

Let $Z=\sum_j w_j S_j$. With no campaign, before rollout, or when $Z=0$, set $u_i=0$. Otherwise, with daily capacity $R_{\max}=600$ and a maximum individual delivery hazard $\kappa=1$ per day, use

$$
u_i=w_i S_i\min\left(\frac{R_{\max}}{Z},\frac{\kappa}{\max_j w_j}\right).
$$

Thus $\sum_i u_i\le R_{\max}$ and $u_i\le\kappa S_i$. The second bound prevents extreme delivery rates when few eligible people remain. In the default experiments, every campaign uses all 600 labels per day at every sampled time from rollout. Priority gives each eligible person in the selected group six times the delivery rate of a regular user.

For the throttled runs, $f(t)=0.5$ on $[t_0,t_0+21)$ and $1$ otherwise. This reduces resharing across all groups without changing detection or label capacity. The controls use $f(t)=1$ throughout.

## 3. Simulation and sensitivity

The solver integrates with SciPy's adaptive DOP853 method, restarting at each policy boundary. It reports counts every 0.1 day. Prevalence is $P(t)=100\sum_i(L_i+A_i)/\sum_i N_i$. Restricted users cannot spread and are excluded. Peak and peak day use the first 180 days. Time averages use trapezoidal integration. The means over days 150–180 and 510–540 measure persistence at two horizons to distinguish delayed waves from sustained suppression.

### One parameter at a time

All rows use ordinary forwarding and no labels. Only the indicated parameter changes from $(h,m,D)=(5,1,45)$. All prevalence columns are percentages.

| Change | Peak | Day | Mean 150–180 | Mean 510–540 |
|---|---:|---:|---:|---:|
| Baseline | 5.110 | 66.4 | 2.205 | 2.453 |
| Reach 1 | 3.628 | 81.1 | 1.694 | 1.966 |
| Reach 3 | 4.488 | 71.5 | 1.964 | 2.260 |
| Reach 9 | 5.961 | 60.8 | 2.572 | 2.698 |
| Reach 15 | 6.732 | 56.7 | 2.919 | 2.905 |
| Moderation 0 | 16.678 | 47.8 | 7.108 | 6.885 |
| Moderation 0.5 | 9.763 | 54.8 | 4.312 | 4.216 |
| Moderation 1.5 | 2.160 | 88.7 | 1.109 | 1.262 |
| Moderation 2 | 0.535 | 156.1 | 0.531 | 0.442 |
| Immunity 15 days | 6.830 | 74.9 | 5.875 | 5.875 |
| Immunity 30 days | 5.550 | 68.5 | 3.408 | 3.461 |
| Immunity 90 days | 4.668 | 64.2 | 0.677 | 1.307 |
| Immunity 180 days | 4.447 | 63.1 | 0.168 | 0.502 |

- **Reach.** Higher hub visibility brings the peak forward by 24.4 days between the two extremes. The hubs start with active spreaders and have the highest activity rate.
- **Moderation.** Detection shortens the time users can share. It also lowers the probability that a latent user becomes active, $\sigma/(\sigma+\gamma_L+m\delta_L)$, from 71.4% without detection to 49.0% at $m=2$.
- **Memory.** Longer protection slows the return to susceptibility. Increasing $D$ from 15 to 180 days reduces the follow-up mean from 5.875% to 0.502%. The increase from 0.168% at the earlier horizon shows why a single quiet month can be misleading.

### Allocation and throttling together

| Allocation | Throttle | Peak | Day | Mean 0–180 | Mean 150–180 | Mean 510–540 |
|---|---|---:|---:|---:|---:|---:|
| None | No | 5.110 | 66.4 | 2.427 | 2.205 | 2.453 |
| None | Yes | 5.033 | 96.3 | 2.081 | 1.996 | 2.453 |
| Proportional | No | 2.349 | 64.2 | 1.104 | 0.578 | 0.675 |
| Proportional | Yes | 1.258 | 117.3 | 0.707 | 0.903 | 0.676 |
| Hubs | No | 1.377 | 57.5 | 0.639 | 0.222 | 0.064 |
| Hubs | Yes | **0.311** | 107.3 | **0.229** | 0.241 | 0.069 |
| High susceptibility | No | 1.557 | 62.0 | 0.764 | 0.314 | 0.152 |
| High susceptibility | Yes | 0.423 | 121.2 | 0.295 | 0.367 | 0.158 |

Throttling alone delays the peak by 29.9 days and reduces it by only 0.077 percentage points. With hub priority, throttling cuts a further 1.066 points from the peak. The slowdown gives labels time to protect highly visible users before sharing accelerates again. Together the two interventions reduce the baseline peak by **93.9%**.

The lowest peak and lowest late prevalence occur in different runs. Under hub priority, throttling shifts the peak later and raises the days 150–180 mean slightly, from 0.222% to 0.241%. By days 510–540, both hub strategies are near 0.07%. Sustained labeling accounts for most of the long-term reduction.

**Does targeting hubs always win?** Repeating the unthrottled campaigns at $h=1$ gives peaks of 1.177% for proportional allocation, 0.992% for hubs and **0.453% for high susceptibility**. The highest-risk group is then the better target. The preferred policy depends on the visibility of the accounts it protects.

These comparisons assume perfect identification of eligible users, effective labels, fixed group membership and random mixing within groups. Deterministic fractions can persist below one user. Small simulated values cannot establish extinction, and the scenarios are not forecasts for a specific platform.

## 4. Reproduction

From the repository root with Python 3.10+ and NumPy 2, SciPy and Matplotlib installed, run

~~~sh
python laboratorio9.py --plot laboratorio9.png
python -m unittest -v test_laboratorio9
~~~

Omit the plot option to print the 23 scenarios without Matplotlib. For a different rollout, try `python laboratorio9.py --start 7 --capacity 300`. The tests check feed direction, budget and eligibility, restriction, group conservation, timing and the zero-budget control.
