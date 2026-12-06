from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "HadCEP_daily_totals.txt"
START, END = "1931-01-01", "2025-12-31"
SEED = 2026


def load_data(path=DATA):
    df = pd.read_csv(path, sep=r"\s+", skiprows=2)
    df.columns = ["date", "rainfall"]
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    df = df[df["date"].between(START, END)]
    df = df.sort_values("date").reset_index(drop=True)

    expected = pd.date_range(START, END)
    if not df["date"].equals(pd.Series(expected)):
        raise ValueError("Missing or duplicate dates")
    if not np.isfinite(df["rainfall"]).all() or (df["rainfall"] < 0).any():
        raise ValueError("Invalid rainfall observations")
    return df


def classify_rainfall(df, low=1., high=10.):
    if not 0 < low < high:
        raise ValueError("Invalid rainfall thresholds")

    rain = df["rainfall"].to_numpy()
    states = np.zeros(len(rain), dtype=int)
    states[rain >= low] = 1
    states[rain >= high] = 2
    return states


def transition_counts(df, states):
    counts = np.zeros((3, 3), dtype=int)
    gaps = df["date"].diff().dt.days.to_numpy()

    # Do not count transitions across gaps in the data (e.g. between seasons).
    for t in range(1, len(states)):
        if gaps[t] == 1:
            counts[states[t - 1], states[t]] += 1
    return counts


def transition_matrix(counts):
    totals = counts.sum(axis=1, keepdims=True)
    if (totals == 0).any():
        raise ValueError("A state has no outgoing observations")
    return counts / totals


def stationary_distribution(P):
    # Solve pi P = pi, subject to sum(pi) = 1.
    a = P.T - np.eye(3)
    a[-1] = 1
    b = np.array([0., 0., 1.])
    pi = np.linalg.solve(a, b)

    if (pi < -1e-12).any() or not np.allclose(pi @ P, pi):
        raise ValueError("Invalid stationary distribution")
    return pi


def augmented_matrix(P, r):
    states = [(0, 0)]
    for k in range(1, r):
        states.extend([(1, k), (2, k)])

    index = {state: i for i, state in enumerate(states)}
    Q = np.zeros((2 * r, 2 * r))

    # The last state represents a payout and is absorbing.
    for s, (i, k) in enumerate(states):
        for j in range(3):
            if j == 0:
                target = 0
            elif k + 1 >= r:
                target = 2 * r - 1
            else:
                target = index[(j, k + 1)]
            Q[s, target] += P[i, j]

    Q[-1, -1] = 1.
    return Q


def exact_probability(P, pi, n, r):
    if n < 1 or r < 1:
        raise ValueError("n and r must be positive")
    if r > n:
        return 0.

    Q = augmented_matrix(P, r)
    v = np.zeros(2 * r)
    v[0] = pi[0]

    # The initial distribution already accounts for day one.
    if r == 1:
        v[-1] = pi[1:].sum()
    else:
        v[1:3] = pi[1:]

    v = v @ np.linalg.matrix_power(Q, n - 1)
    return float(np.clip(v[-1], 0, 1))


def monte_carlo(P, pi, n, r, sims=100000, seed=SEED):
    if n < 1 or r < 1 or sims < 1:
        raise ValueError("n, r and sims must be positive")

    rng = np.random.default_rng(seed)
    state = rng.choice(3, size=sims, p=pi)
    run = (state > 0).astype(int)
    hit = run >= r
    cdf = np.cumsum(P, axis=1)

    for _ in range(n - 1):
        u = rng.random(sims)
        state = np.where(u < cdf[state, 0], 0,
                         np.where(u < cdf[state, 1], 1, 2))
        run = np.where(state > 0, run + 1, 0)
        hit = hit | (run >= r)

    p = hit.mean()
    se = np.sqrt(p * (1 - p) / sims)

    lower = max(0., p - 1.96 * se)
    upper = min(1., p + 1.96 * se)

    return float(p), float(se), lower, upper


def main():
    df = load_data()
    states = classify_rainfall(df)
    counts = transition_counts(df, states)
    P = transition_matrix(counts)
    pi = stationary_distribution(P)

    try:
        A = float(input("Payout amount (£): "))
        n = int(input("Policy duration (days): "))
        r = int(input("Required consecutive wet days: "))
        if not np.isfinite(A) or A < 0 or n < 1 or r < 1:
            raise ValueError("A must be non-negative; n and r must be positive")
    except ValueError as e:
        print(f"Invalid input: {e}")
        return

    exact = exact_probability(P, pi, n, r)
    mc, se, lower, upper = monte_carlo(P, pi, n, r)

    print(f"Exact payout probability: {exact:.6f}")
    print(f"Monte Carlo probability: {mc:.6f}")
    print(f"Monte Carlo standard error: {se:.6f}")
    if 0 < mc < 1:
        print(f"Approximate 95% MC interval: [{lower:.6f}, {upper:.6f}]")
    print(f"Pure premium (exact): £{A * exact:,.2f}")


if __name__ == "__main__":
    main()
