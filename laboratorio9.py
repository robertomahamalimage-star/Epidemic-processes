"""Lab 9. Mean-field misinformation dynamics and capacity-limited pre-bunking."""

import argparse

import numpy as np
from scipy.integrate import solve_ivp

GROUPS = ("Regular", "High susceptibility", "Hubs")
POPULATION = np.array([75_000, 20_000, 5_000])
ACTIVITY = np.array([3, 4, 7])  # feed items per user per day
SUSCEPTIBILITY = np.array([0.08, 0.17, 0.10])
# Rows are readers, columns are sources, in GROUPS order.
BASE_FEED = np.array([
    [0.83, 0.12, 0.05],
    [0.45, 0.50, 0.05],
    [0.60, 0.20, 0.20],
])
PRIORITIES = {
    "proportional": np.array([1, 1, 1]),
    "hubs": np.array([1, 1, 6]),
    "susceptible": np.array([1, 6, 1]),
}
THROTTLE_DAYS = 21
HORIZON = 180
FOLLOW_UP = 540
SAMPLES_PER_DAY = 10


def feed_matrix(reach):
    """Multiply the odds of seeing a hub post in each non-hub feed."""
    feed = BASE_FEED.copy()
    feed[:2, 2] *= reach
    return feed / feed.sum(axis=1, keepdims=True)


def label_rates(susceptible, weights, capacity):
    """Allocate labels per day, limiting the delivery hazard to one per day."""
    demand = susceptible * weights
    total = demand.sum()
    if capacity == 0 or total == 0:
        return np.zeros_like(susceptible)
    return demand * min(capacity / total, 1 / weights.max())


def derivatives(t, state, feed, moderation, immunity_days, forwarding, weights, capacity):
    """Flows in users/day for one interval of constant platform policy."""
    S, L, A, M, R = state.reshape(5, len(GROUPS))
    exposure = feed @ ((0.35 * L + A) / POPULATION)
    new = S * ACTIVITY * SUSCEPTIBILITY * forwarding * exposure
    labels = label_rates(S, weights, capacity)
    detected_L = moderation * 0.08 * L
    detected_A = moderation * 0.06 * A
    forgotten = R / immunity_days
    return np.array([
        forgotten - new - labels,
        new - 0.25 * L - 0.10 * L - detected_L,
        0.25 * L - 0.15 * A - detected_A,
        detected_L + detected_A - 0.25 * M,
        0.10 * L + 0.15 * A + 0.25 * M + labels - forgotten,
    ]).ravel()


def simulate(*, reach=5, moderation=1, immunity_days=45, strategy="none",
             throttle=False, start=14, capacity=600):
    """Return days and counts indexed by compartment, group and sample."""
    if not 0 <= start <= HORIZON - THROTTLE_DAYS or capacity < 0:
        raise ValueError("Use a start day from 0 to 159 and a nonnegative capacity")
    if reach < 0 or moderation < 0 or immunity_days <= 0:
        raise ValueError("Invalid reach, moderation or immunity duration")
    feed = feed_matrix(reach)
    if strategy == "none":
        capacity = 0
        strategy = "proportional"
    weights = PRIORITIES[strategy]
    initial = np.zeros((5, len(GROUPS)))
    initial[1] = [45, 5, 0]  # latent
    initial[2] = [0, 0, 10]  # active
    initial[0] = POPULATION - initial.sum(axis=0)

    # Restart at discontinuities so no adaptive step straddles a policy change.
    end = start + THROTTLE_DAYS
    phases = [
        (0, start, 1.0, 0),
        (start, end, 0.5 if throttle else 1.0, capacity),
        (end, FOLLOW_UP, 1.0, capacity),
    ]
    times = np.arange(FOLLOW_UP * SAMPLES_PER_DAY + 1) / SAMPLES_PER_DAY
    counts = np.empty((initial.size, times.size))
    state = initial.ravel()
    for left, right, forwarding, budget in phases:
        if left == right:
            continue
        result = solve_ivp(
            derivatives, (left, right), state, method="DOP853",
            args=(feed, moderation, immunity_days, forwarding, weights, budget),
            dense_output=True, rtol=1e-9, atol=1e-9,
        )
        if not result.success:
            raise RuntimeError(result.message)
        samples = (times >= left) & (times <= right)
        counts[:, samples] = result.sol(times[samples])
        state = result.y[:, -1]
    return times, counts.reshape(5, len(GROUPS), -1)


def prevalence(counts):
    """Percentage of the whole population still able to amplify the claim."""
    return 100 * counts[1:3].sum(axis=(0, 1)) / POPULATION.sum()


def summarize(times, counts):
    """Peak, peak day, time mean and two final-month means (percentages)."""
    p = prevalence(counts)

    def mean(left, right):
        window = (times >= left) & (times <= right)
        return np.trapezoid(p[window], times[window]) / (right - left)

    peak = np.argmax(p[times <= HORIZON])
    return (p[peak], times[peak], mean(0, HORIZON),
            mean(HORIZON - 30, HORIZON), mean(FOLLOW_UP - 30, FOLLOW_UP))


def experiments(start, capacity):
    """Run one-factor sweeps and the allocation-by-throttling comparison."""
    print(f"Start day {start}, up to {capacity} labels/day. Prevalence in %.")
    print(f"{'Scenario':<30} {'Peak':>7} {'Day':>6} {'0-180':>8} {'150-180':>8} {'510-540':>8}")

    def run(name, **options):
        times, counts = simulate(start=start, capacity=capacity, **options)
        peak, day, avg, late, follow = summarize(times, counts)
        print(f"{name:<30} {peak:7.3f} {day:6.1f} {avg:8.3f} {late:8.3f} {follow:8.3f}")
        return times, counts

    times, baseline = run("Baseline")
    for parameter, values in [
        ("reach", (1, 3, 9, 15)),
        ("moderation", (0, 0.5, 1.5, 2)),
        ("immunity_days", (15, 30, 90, 180)),
    ]:
        for value in values:
            run(f"{parameter} = {value}", **{parameter: value})

    policies = {("none", False): prevalence(baseline)}
    for throttle in (False, True):
        for strategy in ("none", *PRIORITIES):
            if (strategy, throttle) in policies:
                continue
            name = strategy + (" + throttle" if throttle else "")
            _, counts = run(name, strategy=strategy, throttle=throttle)
            policies[strategy, throttle] = prevalence(counts)

    for strategy in PRIORITIES:
        run(f"reach = 1, {strategy}", reach=1, strategy=strategy)
    return times, baseline, policies


def plot_results(path, start, times, baseline, policies):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, layout="constrained")
    groups, controls, labels, combined = axes.flat
    colors = ("#245692", "#bb4924", "#087865")
    by_group = 100 * baseline[1:3].sum(axis=0) / POPULATION[:, None]
    for name, curve, color in zip(GROUPS, by_group, colors):
        groups.plot(times, curve, label=name, color=color)
    groups.set_title("Baseline spreaders within each group")
    controls.set_title("Temporary throttling alone")
    controls.plot(times, policies["none", False], label="Baseline", color="#3a4253")
    controls.plot(times, policies["none", True], label="Throttled", color="#84469b")
    labels.set_title("Pre-bunking alone")
    combined.set_title("Pre-bunking with temporary throttling")
    policy_colors = {"proportional": "#575f79", "hubs": colors[2], "susceptible": colors[1]}
    peak = max(curve[times <= HORIZON].max()
               for (strategy, _), curve in policies.items() if strategy != "none")
    for ax, throttle in [(labels, False), (combined, True)]:
        for strategy, color in policy_colors.items():
            ax.plot(times, policies[strategy, throttle], label=strategy.capitalize(), color=color)
        ax.set_ylim(0, 1.1 * peak)
        ax.set_xlabel("Day")
    for ax in (controls, combined):
        ax.axvspan(start, start + THROTTLE_DAYS, color="#84469b", alpha=0.10)
    for ax in axes.flat:
        ax.set_xlim(0, HORIZON)
        ax.set_ylim(bottom=0)
        ax.set_xticks(range(0, HORIZON + 1, 30))
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=14, help="first day of rollout")
    parser.add_argument("--capacity", type=int, default=600, help="maximum labels per day")
    parser.add_argument("--plot", help="optional figure path, e.g. laboratorio9.png")
    args = parser.parse_args()
    try:
        results = experiments(args.start, args.capacity)
    except ValueError as error:
        parser.error(str(error))
    if args.plot:
        plot_results(args.plot, args.start, *results)


if __name__ == "__main__":
    main()
