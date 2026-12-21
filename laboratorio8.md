# Lab 8 · Extinction in an alternating environment

**Can the average number of offspring exceed one while extinction remains certain?** Yes. A favorable generation followed by an unfavorable one can leave the expected population unchanged over a complete cycle.

[Simulation](laboratorio8.py) · [Tests](test_laboratorio8.py) · [Project overview](README.md)

## A two-generation cycle

Start with one individual. Every parent independently produces a Poisson number of offspring. The mean alternates between $\mu_e=1.5\alpha$ in even generations and $\mu_o=(2/3)\alpha$ in odd generations. If $Z_t=z$, independence and the Poisson sum rule give

$$
Z_{t+1}\mid Z_t=z \sim \operatorname{Poisson}(z\mu_t).
$$

This lets the simulator draw one population total for each surviving replicate. Once a replicate reaches zero it cannot recover.

Observe the process every two generations. Each founder has an expected $\mu_e\mu_o=\alpha^2$ grandchildren. The resulting Galton–Watson process has positive long-run survival probability exactly when $\alpha>1$. At $\alpha=1$ the arithmetic mean of the two rates is $13/12$, but their product is 1. The process is critical and becomes extinct with probability one.

## Comparing simulation with theory

For a Poisson offspring mean $\mu$, the probability generating function is $f_\mu(s)=\exp(\mu(s-1))$. Conditioning on the first generation gives the two-generation map $F(s)=f_{\mu_e}(f_{\mu_o}(s))$. Starting at $q_0=0$, iterate $q_{2k+2}=F(q_{2k})$ to obtain the probability of extinction by each even generation. The limiting extinction probability $q$ is the smallest fixed point of $F$ in $[0,1]$.

For each setting, the simulator selects the first even generation $N\ge2$ for which $q-q_N\le0.0005$. It compares the Monte Carlo estimate with the exact probability at that same horizon. The tolerance controls the gap to the limit. Sampling error is separate.

| $\alpha$ | Generation $N$ | Simulated $q_N$ | Exact $q_N$ | Limiting $q$ |
|---:|---:|---:|---:|---:|
| 0.85 | 40 | 0.99950 | 0.99956 | 1.00000 |
| 0.95 | 106 | 0.99956 | 0.99952 | 1.00000 |
| 1.00 | 4,796 | 0.99963 | 0.99950 | 1.00000 |
| 1.05 | 106 | 0.88823 | 0.88769 | 0.88819 |
| 1.15 | 42 | 0.70529 | 0.70567 | 0.70608 |

At criticality, reaching the same tolerance took **4,796 generations**, compared with just 106 on either side at 0.95 and 1.05. A short simulation at the critical point can therefore overstate the chance of long-term survival.

## Reproduction

Run `python laboratorio8.py --replicates 100000 --seed 8` from the repository root. The five settings use 500,000 independent population histories in total. Use `python laboratorio8.py --help` to change the alternating rates or the values of $\alpha$.
