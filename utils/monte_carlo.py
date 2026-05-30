"""
utils/monte_carlo.py — Regime-switching Monte Carlo simulation.

Simple Markov-chain approach for stress-testing a trading strategy:

1. Classify historical returns into K regimes (bull / neutral / bear)
   using rolling volatility thresholds.
2. Estimate a K×K transition matrix from the observed regime sequence.
3. Simulate N paths by:
   a) sampling the next regime from the transition row,
   b) sampling a return from the historical bucket of that regime.
4. Produce equity curves, summary statistics, and distribution plots.

No HMM or EM — just empirical classification + Markov transitions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd


# ═════════════════════════════════════════════════════════════════════════════
# Configuration
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class RegimeConfig:
    """
    Parameters for regime classification and simulation.

    Parameters
    ----------
    n_regimes :
        Number of regimes (2 or 3).
    labels :
        Human-readable names for each regime.
        Must have length == n_regimes.
    vol_window :
        Rolling window (trading days) for realized volatility.
    quantile_thresholds :
        Quantile boundaries for vol-based classification.
        For 3 regimes: [0.33, 0.67] means bottom-third vol = bull,
        mid-third = neutral, top-third = bear.
        For 2 regimes: [0.50] means below-median vol = bull, above = bear.
    n_paths :
        Number of Monte Carlo paths to simulate.
    horizon :
        Length of each simulated path (trading days).
        Defaults to the length of the input series.
    seed :
        Random seed for reproducibility. None = non-deterministic.
    """

    n_regimes: int = 3
    labels: list[str] = field(default_factory=lambda: ["bull", "neutral", "bear"])
    vol_window: int = 21
    quantile_thresholds: list[float] = field(default_factory=lambda: [0.33, 0.67])
    n_paths: int = 1_000
    horizon: int | None = None
    seed: int | None = 42


# ═════════════════════════════════════════════════════════════════════════════
# 1. Regime classification
# ═════════════════════════════════════════════════════════════════════════════

def classify_regimes(
    returns: pd.Series,
    cfg: RegimeConfig,
) -> pd.Series:
    """
    Assign each return to a regime based on rolling realized volatility.

    Low vol  → bull   (regime 0)
    Mid vol  → neutral (regime 1)   [only if n_regimes == 3]
    High vol → bear   (regime 2 or 1)

    Returns a Series of integer regime labels (0, 1, ..., K-1),
    aligned with the input index (NaN during warm-up dropped).
    """
    vol = returns.rolling(cfg.vol_window).std().dropna()

    thresholds = sorted(cfg.quantile_thresholds)
    boundaries = [vol.quantile(q) for q in thresholds]

    regimes = pd.Series(np.nan, index=vol.index, dtype=float)

    if cfg.n_regimes == 2:
        regimes[vol <= boundaries[0]] = 0
        regimes[vol > boundaries[0]] = 1
    elif cfg.n_regimes == 3:
        regimes[vol <= boundaries[0]] = 0                # bull
        regimes[(vol > boundaries[0]) & (vol <= boundaries[1])] = 1  # neutral
        regimes[vol > boundaries[1]] = 2                 # bear
    else:
        # General case: K regimes from K-1 boundaries
        for i in range(len(boundaries)):
            if i == 0:
                regimes[vol <= boundaries[i]] = i
            else:
                regimes[(vol > boundaries[i - 1]) & (vol <= boundaries[i])] = i
        regimes[vol > boundaries[-1]] = len(boundaries)

    regimes = regimes.dropna().astype(int)
    return regimes


# ═════════════════════════════════════════════════════════════════════════════
# 2. Transition matrix
# ═════════════════════════════════════════════════════════════════════════════

def estimate_transition_matrix(
    regimes: pd.Series,
    n_regimes: int,
) -> np.ndarray:
    """
    Estimate a K×K Markov transition matrix from observed regime sequence.

    T[i, j] = P(regime_{t+1} = j | regime_t = i)

    Rows sum to 1. Laplace smoothing (add 1) avoids zero rows.
    """
    counts = np.ones((n_regimes, n_regimes))  # Laplace prior

    vals = regimes.values
    for t in range(len(vals) - 1):
        i, j = int(vals[t]), int(vals[t + 1])
        counts[i, j] += 1

    # Normalize rows to probabilities
    row_sums = counts.sum(axis=1, keepdims=True)
    trans = counts / row_sums
    return trans


# ═════════════════════════════════════════════════════════════════════════════
# 3. Regime return buckets
# ═════════════════════════════════════════════════════════════════════════════

def build_regime_buckets(
    returns: pd.Series,
    regimes: pd.Series,
    n_regimes: int,
) -> dict[int, np.ndarray]:
    """
    Split historical returns into arrays, one per regime.
    Only uses dates present in both returns and regimes.
    """
    common = returns.index.intersection(regimes.index)
    r = returns.reindex(common)
    g = regimes.reindex(common)

    buckets = {}
    for k in range(n_regimes):
        mask = g == k
        bucket = r[mask].dropna().values
        if len(bucket) == 0:
            # Fallback: use all returns (should not happen with Laplace)
            bucket = r.dropna().values
        buckets[k] = bucket
    return buckets


# ═════════════════════════════════════════════════════════════════════════════
# 4. Monte Carlo simulation
# ═════════════════════════════════════════════════════════════════════════════

def simulate_paths(
    transition_matrix: np.ndarray,
    buckets: dict[int, np.ndarray],
    n_paths: int,
    horizon: int,
    seed: int | None = None,
) -> np.ndarray:
    """
    Simulate `n_paths` equity return paths of length `horizon`.

    At each step:
      1. Sample next regime from transition_matrix[current_regime].
      2. Sample a return uniformly from buckets[next_regime].

    Returns
    -------
    paths : np.ndarray of shape (n_paths, horizon)
        Daily returns for each path.
    """
    rng = np.random.default_rng(seed)
    K = transition_matrix.shape[0]

    paths = np.empty((n_paths, horizon))

    # Initial regime: sample from stationary distribution (or uniform)
    # Stationary = left eigenvector of T with eigenvalue 1.
    try:
        eigvals, eigvecs = np.linalg.eig(transition_matrix.T)
        idx = np.argmin(np.abs(eigvals - 1.0))
        stationary = np.abs(eigvecs[:, idx].real)
        stationary /= stationary.sum()
    except Exception:
        stationary = np.ones(K) / K

    for p in range(n_paths):
        regime = rng.choice(K, p=stationary)

        for t in range(horizon):
            # Transition
            regime = rng.choice(K, p=transition_matrix[regime])
            # Sample return from bucket
            paths[p, t] = rng.choice(buckets[regime])

    return paths


# ═════════════════════════════════════════════════════════════════════════════
# 5. Summary statistics
# ═════════════════════════════════════════════════════════════════════════════

def _max_drawdown(equity_curve: np.ndarray) -> float:
    """Max drawdown from an equity curve (cumulative wealth, starting at 1)."""
    running_max = np.maximum.accumulate(equity_curve)
    drawdowns = equity_curve / running_max - 1.0
    return float(np.min(drawdowns))


def compute_path_stats(
    paths: np.ndarray,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """
    Compute per-path summary statistics.

    Returns DataFrame with one row per path:
      total_return, cagr, ann_vol, sharpe, max_drawdown, final_wealth
    """
    n_paths, horizon = paths.shape
    years = horizon / periods_per_year

    records = []
    for p in range(n_paths):
        cum = np.cumprod(1.0 + paths[p])
        final = cum[-1]
        total_ret = final - 1.0
        cagr = final ** (1.0 / years) - 1.0 if years > 0 else np.nan
        ann_vol = paths[p].std(ddof=1) * np.sqrt(periods_per_year)
        sharpe = (paths[p].mean() * periods_per_year) / ann_vol if ann_vol > 1e-12 else np.nan
        mdd = _max_drawdown(cum)
        records.append({
            "total_return": total_ret,
            "cagr": cagr,
            "ann_vol": ann_vol,
            "sharpe": sharpe,
            "max_drawdown": mdd,
            "final_wealth": final,
        })

    return pd.DataFrame(records)


def compute_summary(path_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate distribution of outcomes across all paths.
    Reports mean, median, std, and key percentiles.
    """
    agg = {}
    for col in path_stats.columns:
        s = path_stats[col]
        agg[col] = {
            "mean": s.mean(),
            "median": s.median(),
            "std": s.std(),
            "p5": s.quantile(0.05),
            "p25": s.quantile(0.25),
            "p75": s.quantile(0.75),
            "p95": s.quantile(0.95),
        }
    return pd.DataFrame(agg).T


# ═════════════════════════════════════════════════════════════════════════════
# 6. Plotting
# ═════════════════════════════════════════════════════════════════════════════

def plot_simulation(
    paths: np.ndarray,
    path_stats: pd.DataFrame,
    actual_returns: pd.Series | None = None,
    cfg: RegimeConfig | None = None,
    max_display: int = 200,
    title: str = "Regime-Switching Monte Carlo",
):
    """
    3-panel figure:
      1) Simulated equity curves (sample) + actual (if provided)
      2) Distribution of final wealth
      3) Distribution of max drawdown
    """
    import matplotlib.pyplot as plt

    n_paths, horizon = paths.shape
    show = min(n_paths, max_display)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # --- Panel 1: equity curves ---
    ax = axes[0]
    for p in range(show):
        cum = np.cumprod(1.0 + paths[p])
        ax.plot(cum, linewidth=0.3, alpha=0.15, color="#457B9D")

    # Median path
    all_cum = np.cumprod(1.0 + paths, axis=1)
    median_curve = np.median(all_cum, axis=0)
    ax.plot(median_curve, linewidth=2.0, color="#E63946", label="Median sim.")

    # P5 / P95 envelope
    p5_curve = np.percentile(all_cum, 5, axis=0)
    p95_curve = np.percentile(all_cum, 95, axis=0)
    ax.fill_between(range(horizon), p5_curve, p95_curve,
                     alpha=0.10, color="#E63946", label="90% CI")

    if actual_returns is not None:
        actual_cum = np.cumprod(1.0 + actual_returns.values)
        ax.plot(actual_cum[:horizon], linewidth=2.2, color="#0B6E4F",
                label="Actual", zorder=5)

    ax.set_title("Equity Curves")
    ax.set_xlabel("Trading days")
    ax.set_ylabel("Wealth (starting = 1)")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.2)

    # --- Panel 2: final wealth distribution ---
    ax = axes[1]
    ax.hist(path_stats["final_wealth"], bins=60, color="#457B9D",
            edgecolor="white", alpha=0.8)
    if actual_returns is not None:
        actual_final = np.cumprod(1.0 + actual_returns.values)[-1]
        ax.axvline(actual_final, color="#0B6E4F", linewidth=2.0,
                   linestyle="--", label=f"Actual = {actual_final:.2f}")
        ax.legend(fontsize=8, frameon=False)
    ax.set_title("Final Wealth Distribution")
    ax.set_xlabel("Final wealth")
    ax.grid(alpha=0.2)

    # --- Panel 3: max drawdown distribution ---
    ax = axes[2]
    ax.hist(path_stats["max_drawdown"], bins=60, color="#BC4749",
            edgecolor="white", alpha=0.8)
    if actual_returns is not None:
        actual_cum = np.cumprod(1.0 + actual_returns.values)
        actual_mdd = _max_drawdown(actual_cum)
        ax.axvline(actual_mdd, color="#0B6E4F", linewidth=2.0,
                   linestyle="--", label=f"Actual = {actual_mdd:.1%}")
        ax.legend(fontsize=8, frameon=False)
    ax.set_title("Max Drawdown Distribution")
    ax.set_xlabel("Max drawdown")
    ax.grid(alpha=0.2)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_regimes(
    returns: pd.Series,
    regimes: pd.Series,
    cfg: RegimeConfig,
    title: str = "Regime Classification",
):
    """Scatter returns colored by regime + rolling vol with thresholds."""
    import matplotlib.pyplot as plt

    common = returns.index.intersection(regimes.index)
    r = returns.reindex(common)
    g = regimes.reindex(common)

    colors = {0: "#2A9D8F", 1: "#E9C46A", 2: "#E76F51"}
    vol = returns.rolling(cfg.vol_window).std().reindex(common)

    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

    ax = axes[0]
    for k in range(cfg.n_regimes):
        mask = g == k
        label = cfg.labels[k] if k < len(cfg.labels) else f"regime {k}"
        ax.scatter(r.index[mask], r[mask], s=4, alpha=0.5,
                   color=colors.get(k, "#6C757D"), label=label)
    ax.set_ylabel("Daily return")
    ax.legend(fontsize=8, frameon=False, markerscale=3)
    ax.grid(alpha=0.2)

    ax = axes[1]
    ax.plot(vol.index, vol.values, linewidth=1.0, color="#264653")
    thresholds = sorted(cfg.quantile_thresholds)
    boundaries = [vol.quantile(q) for q in thresholds]
    for b in boundaries:
        ax.axhline(b, linestyle="--", color="#E76F51", alpha=0.6, linewidth=0.8)
    ax.set_ylabel("Rolling vol")
    ax.set_xlabel("Date")
    ax.grid(alpha=0.2)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


# ═════════════════════════════════════════════════════════════════════════════
# 7. Orchestrator
# ═════════════════════════════════════════════════════════════════════════════

def run_monte_carlo(
    returns: pd.Series,
    cfg: RegimeConfig | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Full regime-switching Monte Carlo pipeline.

    Parameters
    ----------
    returns :
        Daily return series of the strategy.
    cfg :
        Simulation configuration. Defaults to 3-regime, 1000 paths.

    Returns
    -------
    dict with keys:
        regimes, transition_matrix, buckets, paths, path_stats, summary,
        cfg, returns
    """
    if cfg is None:
        cfg = RegimeConfig()

    if len(cfg.labels) != cfg.n_regimes:
        raise ValueError(f"labels length ({len(cfg.labels)}) != n_regimes ({cfg.n_regimes})")
    if len(cfg.quantile_thresholds) != cfg.n_regimes - 1:
        raise ValueError(
            f"quantile_thresholds length ({len(cfg.quantile_thresholds)}) "
            f"!= n_regimes - 1 ({cfg.n_regimes - 1})"
        )

    returns = returns.dropna().astype(float)
    horizon = cfg.horizon if cfg.horizon is not None else len(returns)

    # Step 1: classify
    regimes = classify_regimes(returns, cfg)
    if verbose:
        for k in range(cfg.n_regimes):
            n = (regimes == k).sum()
            pct = n / len(regimes)
            label = cfg.labels[k] if k < len(cfg.labels) else f"regime {k}"
            print(f"  Regime {k} ({label:8s}): {n:5d} days ({pct:.1%})")

    # Step 2: transition matrix
    trans = estimate_transition_matrix(regimes, cfg.n_regimes)
    if verbose:
        print(f"\n  Transition matrix ({cfg.n_regimes}x{cfg.n_regimes}):")
        for i in range(cfg.n_regimes):
            row = "    " + "  ".join(f"{trans[i, j]:.3f}" for j in range(cfg.n_regimes))
            print(f"  {cfg.labels[i]:8s} -> [{row}]")

    # Step 3: buckets
    buckets = build_regime_buckets(returns, regimes, cfg.n_regimes)
    if verbose:
        for k in range(cfg.n_regimes):
            b = buckets[k]
            print(f"  Bucket {cfg.labels[k]:8s}: n={len(b)}, "
                  f"mean={b.mean():.5f}, vol={b.std():.5f}")

    # Step 4: simulate
    if verbose:
        print(f"\n  Simulating {cfg.n_paths} paths x {horizon} days ...")
    paths = simulate_paths(trans, buckets, cfg.n_paths, horizon, cfg.seed)

    # Step 5: stats
    path_stats = compute_path_stats(paths)
    summary = compute_summary(path_stats)
    if verbose:
        print(f"\n  Summary (across {cfg.n_paths} paths):")
        print(summary.to_string(float_format=lambda x: f"{x:.4f}"))

    return {
        "returns": returns,
        "regimes": regimes,
        "transition_matrix": trans,
        "buckets": buckets,
        "paths": paths,
        "path_stats": path_stats,
        "summary": summary,
        "cfg": cfg,
        "horizon": horizon,
    }
