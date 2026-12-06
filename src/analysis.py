import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2

from pricing import (ROOT, load_data, classify_rainfall, transition_counts,
                     transition_matrix, stationary_distribution,
                     exact_probability, monte_carlo)


OUT = ROOT / "results"
A = 10000
DURATIONS = (7, 14, 21, 30)
RUNS = (2, 3, 4, 5)
SEASONS = {"Winter": (12, 1, 2), "Spring": (3, 4, 5),
           "Summer": (6, 7, 8), "Autumn": (9, 10, 11)}


def fit(df, low=1., high=10.):
    states = classify_rainfall(df, low, high)
    counts = transition_counts(df, states)
    P = transition_matrix(counts)
    pi = stationary_distribution(P)
    empirical = np.bincount(states, minlength=3) / len(states)
    return counts, P, pi, empirical


def log_likelihood(counts, P):
    mask = counts > 0
    return np.sum(counts[mask] * np.log(P[mask]))


def iid_test(counts, P):
    q = counts.sum(axis=0) / counts.sum()
    iid = np.tile(q, (3, 1))
    lr = 2 * (log_likelihood(counts, P) - log_likelihood(counts, iid))
    return lr, 4, chi2.sf(lr, 4)


def heterogeneity_test(groups):
    pooled = sum(groups)
    ll0 = log_likelihood(pooled, transition_matrix(pooled))
    ll1 = sum(log_likelihood(c, transition_matrix(c)) for c in groups)
    lr = 2 * (ll1 - ll0)
    df = 6 * (len(groups) - 1)
    return lr, df, chi2.sf(lr, df)


def triplet_test(df):
    states = classify_rainfall(df)
    gaps = df["date"].diff().dt.days.to_numpy()
    counts = np.zeros((3, 3, 3), dtype=int)

    for t in range(2, len(states)):
        if gaps[t - 1] == 1 and gaps[t] == 1:
            i, j, k = states[t - 2:t + 1]
            counts[i, j, k] += 1

    stat = 0.
    min_expected = np.inf

    # Test independence of previous and next states given current state j.
    for j in range(3):
        observed = counts[:, j, :]
        expected = np.outer(observed.sum(axis=1),
                            observed.sum(axis=0)) / observed.sum()
        stat += np.sum((observed - expected)**2 / expected)
        min_expected = min(min_expected, expected.min())

    return stat, 12, chi2.sf(stat, 12), min_expected


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=180)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    df = load_data()

    groups = {"Annual": df}
    for name, months in SEASONS.items():
        groups[name] = df[df["date"].dt.month.isin(months)]
    groups["1931-1977"] = df[df["date"].dt.year <= 1977]
    groups["1978-2025"] = df[df["date"].dt.year >= 1978]
    models = {name: fit(data) for name, data in groups.items()}

    matrices, summary = [], []
    for name, (counts, P, pi, empirical) in models.items():
        p = exact_probability(P, pi, 14, 3)
        summary.append([name, len(groups[name]), counts.sum(),
                        *empirical, *pi, p, A * p])

        for i in range(3):
            for j in range(3):
                matrices.append([name, i, j, counts[i, j], P[i, j]])

    pd.DataFrame(matrices, columns=["model", "from", "to", "count",
                 "probability"]).to_csv(OUT / "transition_matrices.csv", index=False)

    summary = pd.DataFrame(summary, columns=["model", "days", "transitions",
                           "empirical_0", "empirical_1", "empirical_2",
                           "stationary_0", "stationary_1", "stationary_2",
                           "payout_14_3", "premium"])
    summary.to_csv(OUT / "model_summary.csv", index=False)

    counts, P, pi, _ = models["Annual"]

    tests = [
        ["Markov vs iid", *iid_test(counts, P)],
        ["Seasonal vs pooled", *heterogeneity_test([models[s][0] for s in SEASONS])],
        ["Historical vs pooled", *heterogeneity_test(
            [models[s][0] for s in ("1931-1977", "1978-2025")])]
    ]

    stat, dof, p, min_expected = triplet_test(df)
    tests.append(["First-order Markov", stat, dof, p])

    tests = pd.DataFrame(tests, columns=["test", "statistic", "df", "p_value"])
    tests["p_value"] = tests["p_value"].map(
        lambda p: "<1e-300" if p == 0 else f"{p:.6g}")
    tests.to_csv(OUT / "model_tests.csv", index=False)
    print("Smallest expected triplet count:", min_expected)

    # Use the same stationary one-day probabilities for insurance pricing.
    iid = np.tile(pi, (3, 1))
    rows = []
    for n in DURATIONS:
        for r in RUNS:
            exact = exact_probability(P, pi, n, r)
            mc, se, lo, hi = monte_carlo(P, pi, n, r)
            p_iid = exact_probability(iid, pi, n, r)
            rows.append([n, r, exact, mc, se, lo, hi,
                         p_iid, A * exact, A * p_iid])

    grid = pd.DataFrame(rows, columns=["n", "r", "exact", "mc", "se",
                        "ci_lower", "ci_upper", "iid", "premium", "iid_premium"])
    grid.to_csv(OUT / "payout_grid.csv", index=False)

    thresholds = []
    for low, high in ((.5, 10), (1, 10), (2, 10), (1, 5), (1, 15)):
        _, Pt, pit, _ = fit(df, low, high)
        p = exact_probability(Pt, pit, 14, 3)
        thresholds.append([low, high, p, A * p])

    pd.DataFrame(thresholds, columns=["wet_mm", "very_wet_mm", "probability",
                 "premium"]).to_csv(OUT / "threshold_sensitivity.csv", index=False)

    exact = exact_probability(P, pi, 14, 3)
    mc_rows = []
    for N in (100, 1000, 10000, 100000):
        mc, se, lo, hi = monte_carlo(P, pi, 14, 3, N)
        mc_rows.append([N, mc, se, lo, hi, exact])

    convergence = pd.DataFrame(mc_rows, columns=["paths", "probability", "se",
                               "lower", "upper", "exact"])
    convergence.to_csv(OUT / "monte_carlo_convergence.csv", index=False)

    fig, ax = plt.subplots()
    ax.errorbar(convergence["paths"], convergence["probability"],
                yerr=1.96 * convergence["se"], fmt="o-", capsize=4,
                label="Monte Carlo (approx. 95% interval)")
    ax.axhline(exact, color="black", linestyle="--", label="Exact")
    ax.set_xscale("log")
    ax.set_xlabel("Simulated paths")
    ax.set_ylabel("Payout probability")
    ax.legend()
    save(fig, "monte_carlo_convergence")

    fig, ax = plt.subplots()
    sub = grid[grid["r"] == 3]
    ax.plot(sub["n"], sub["exact"], "o-", label="Markov")
    ax.plot(sub["n"], sub["iid"], "s--", label="Independent")
    ax.set(xlabel="Policy duration (days)", ylabel="Payout probability",
           title="Run length: 3 days", ylim=(0, 1))
    ax.legend()
    save(fig, "model_comparison")

    fig, ax = plt.subplots()
    for r in RUNS:
        sub = grid[grid["r"] == r]
        ax.plot(sub["n"], sub["premium"], "o-", label=f"r = {r}")
    ax.set(xlabel="Policy duration (days)", ylabel="Pure premium (£)",
           ylim=(0, A))
    ax.legend()
    save(fig, "premium_sensitivity")

    print("Annual transition matrix:\n", P)
    print("Annual stationary distribution:", pi)
    print(summary.to_string(index=False))
    print(tests.to_string(index=False))
    print(grid[(grid.n == 14) & (grid.r == 3)].to_string(index=False))


if __name__ == "__main__":
    main()
