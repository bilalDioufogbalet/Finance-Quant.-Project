"""
utils/backtest_multi_v1.py
First modular version of a multi-sleeve backtest engine.

Goals:
- Keep this module separated from the current strategy code.
- Reuse existing project bricks through adapters.
- Simulate a smooth daily NAV with:
  - transaction fees
  - optional slippage
  - management fees (daily accrual)
- Output complete diagnostics, logs, and performance statistics.

This engine is designed for long-only sleeves but is intentionally generic:
each sleeve only needs to provide target weights on rebalance dates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import contextlib
import io
import warnings

import numpy as np
import pandas as pd

from utils.journal_generation import compute_trade_fee_cad

EPS = 1e-12


# =============================================================================
# Configuration objects
# =============================================================================

WeightProvider = Callable[[pd.Timestamp, "SleeveStateSnapshot"], Mapping[str, float] | pd.Series | None]


@dataclass
class SleeveConfig:
    """
    Configuration for one sleeve.

    Parameters
    ----------
    name:
        Sleeve identifier.
    allocation:
        Share of initial total NAV allocated to this sleeve (ex: 0.45).
        Allocations are normalized internally if they do not sum exactly to 1.
    weight_provider:
        Callable that returns target weights {ticker: weight} at rebalance date.
    rebalance_rule:
        Pandas frequency string (ex: "W-FRI", "M", "BM"). Ignored if
        rebalance_dates is provided.
    rebalance_dates:
        Optional explicit rebalance dates.
    asset_class:
        Passed to compute_trade_fee_cad ("equity" or "bond").
    min_weight_delta:
        Rebalance threshold in weight points. Small moves are kept unchanged.
    slippage_bps:
        Additional linear execution cost in basis points on traded notional.
    management_fee_annual:
        Annual management fee for this sleeve (ex: 0.0075 for 75 bps).
    min_rebalance_turnover:
        One-way turnover threshold to trigger an executed rebalance.
        If realized turnover (after min_weight_delta filtering) is below this
        threshold, the rebalance is skipped entirely.
    allow_empty_target:
        If True, an empty provider output keeps current positions unchanged.
    min_trade_notional_cad:
        Optional per-sleeve minimum trade notional floor (absolute CAD).
        If set, trades below this threshold are not executed for this sleeve.
        If None, BacktestConfig.trade_epsilon_cad is used.
    """

    name: str
    allocation: float
    weight_provider: WeightProvider
    rebalance_rule: str | None = "W-FRI"
    rebalance_dates: Sequence[pd.Timestamp] | None = None
    asset_class: str = "equity"
    min_weight_delta: float = 0.0
    slippage_bps: float = 0.0
    management_fee_annual: float = 0.0
    min_rebalance_turnover: float = 0.0
    allow_empty_target: bool = True
    min_trade_notional_cad: float | None = None


@dataclass
class BacktestConfig:
    """
    Global simulation settings.
    """

    initial_nav_cad: float = 100_000_000.0
    periods_per_year: int = 252
    base_management_fee_annual: float = 0.0
    force_initial_rebalance: bool = True
    fill_missing_returns_with_zero: bool = True
    trade_epsilon_cad: float = 50_000.0
    # Point-in-time safety: providers are called with date t-lag
    # (in trading-index steps). With lag=1, weights at execution date t are
    # computed using info available up to previous trading day.
    signal_lag_steps: int = 1


@dataclass
class SleeveStateSnapshot:
    """
    Lightweight read-only snapshot passed to weight providers.
    """

    name: str
    date: pd.Timestamp
    nav_cad: float
    current_weights: pd.Series
    previous_target_weights: pd.Series


@dataclass
class _SleeveRuntimeState:
    """
    Internal mutable sleeve state.

    The ``paper_*`` attributes mirror holdings/cash with the SAME rebalance
    decisions but no costs whatsoever — used to compute a true gross track.
    """

    name: str
    holdings_cad: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    cash_cad: float = 0.0
    previous_target_weights: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    paper_holdings_cad: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    paper_cash_cad: float = 0.0

    def nav(self) -> float:
        return float(self.holdings_cad.sum() + self.cash_cad)

    def paper_nav(self) -> float:
        return float(self.paper_holdings_cad.sum() + self.paper_cash_cad)

    def current_weights(self) -> pd.Series:
        nav = self.nav()
        if nav <= EPS or self.holdings_cad.empty:
            return pd.Series(dtype=float)
        return (self.holdings_cad / nav).sort_index()


# =============================================================================
# Utilities
# =============================================================================

def _to_ts(x: Any) -> pd.Timestamp:
    ts = pd.Timestamp(x)
    if ts.tz is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def _normalize_weights(weights: Mapping[str, float] | pd.Series | None) -> pd.Series:
    if weights is None:
        return pd.Series(dtype=float)

    if isinstance(weights, pd.Series):
        w = weights.astype(float).copy()
    else:
        w = pd.Series(dict(weights), dtype=float)

    if w.empty:
        return pd.Series(dtype=float)

    w = w.replace([np.inf, -np.inf], np.nan).dropna()
    w = w[w > 0.0]
    if w.empty:
        return pd.Series(dtype=float)

    s = float(w.sum())
    if s <= EPS:
        return pd.Series(dtype=float)

    w = (w / s).sort_index()
    return w


def _apply_weight_delta_threshold(prev_w: pd.Series, tgt_w: pd.Series, min_delta: float) -> pd.Series:
    """
    Apply a turnover-suppression threshold.

    Only freeze positions where BOTH prev and target are non-trivial
    (i.e. currently held AND still in the target book) and the weight
    change is below min_delta. Net entries (prev=0) and net exits (tgt=0)
    are always executed — otherwise the first rebalance would destroy
    the target portfolio's diversification.
    """
    if min_delta <= 0.0:
        return tgt_w

    exec_w = tgt_w.copy()
    held = prev_w > EPS
    targeted = tgt_w > EPS
    both = held & targeted
    small_moves = both & ((exec_w - prev_w).abs() < float(min_delta))
    exec_w.loc[small_moves] = prev_w.loc[small_moves]

    s = float(exec_w.sum())
    if s > EPS:
        exec_w = exec_w / s
    return exec_w


def _apply_trade_notional_floor(
    prev_w: pd.Series,
    tgt_w: pd.Series,
    nav_cad: float,
    min_notional_cad: float,
    max_iter: int = 5,
) -> pd.Series:
    """
    Freeze trades whose absolute notional is below a CAD floor.

    This applies to *all* deltas, including net entries/exits. The routine
    keeps frozen names at previous weights and rescales the remaining target
    weights to stay fully invested (sum = 1) whenever feasible.
    """
    if min_notional_cad <= 0.0 or nav_cad <= EPS:
        return tgt_w

    all_idx = prev_w.index.union(tgt_w.index)
    prev = prev_w.reindex(all_idx, fill_value=0.0).astype(float)
    out = tgt_w.reindex(all_idx, fill_value=0.0).astype(float).clip(lower=0.0)
    target_sum = float(out.sum())
    if target_sum <= EPS:
        return out

    floor = float(min_notional_cad)
    for _ in range(max_iter):
        trade_values = nav_cad * (out - prev)
        small = trade_values.abs() <= floor
        if not bool(small.any()):
            break

        # Freeze tiny trades exactly at previous weights.
        out.loc[small] = prev.loc[small]

        fixed_sum = float(out.loc[small].sum())
        free = ~small
        free_target = out.loc[free].clip(lower=0.0)

        # Keep portfolio normalized while preserving relative target profile
        # on unfrozen names (up to the original target weight sum).
        budget_left = max(target_sum - fixed_sum, 0.0)
        free_sum = float(free_target.sum())
        if free_sum > EPS and budget_left > EPS:
            out.loc[free] = free_target * (budget_left / free_sum)
        else:
            out.loc[free] = 0.0

    out = out.clip(lower=0.0)
    return out


def _align_rebalance_dates_to_index(dates: Sequence[pd.Timestamp], trading_index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    if len(trading_index) == 0:
        return []

    aligned = []
    idx_vals = trading_index.values
    for raw_d in dates:
        d = _to_ts(raw_d)
        pos = np.searchsorted(idx_vals, np.datetime64(d), side="right") - 1
        if pos < 0:
            continue
        aligned.append(pd.Timestamp(trading_index[pos]).normalize())

    if not aligned:
        return []
    return sorted(set(aligned))


def _build_schedule(sleeve: SleeveConfig, trading_index: pd.DatetimeIndex) -> set[pd.Timestamp]:
    if len(trading_index) == 0:
        return set()

    if sleeve.rebalance_dates is not None:
        aligned = _align_rebalance_dates_to_index(sleeve.rebalance_dates, trading_index)
        return set(aligned)

    rule = sleeve.rebalance_rule
    if rule is None:
        return set()

    # Pandas deprecates "M"/"BM" in favor of "ME"/"BME".
    rule_norm = {"M": "ME", "BM": "BME"}.get(rule, rule)

    raw = pd.date_range(start=trading_index.min(), end=trading_index.max(), freq=rule_norm)
    aligned = _align_rebalance_dates_to_index(list(raw), trading_index)
    return set(aligned)


def _deduct_fee_from_state(state: _SleeveRuntimeState, fee_cad: float) -> float:
    """
    Deduct fee from sleeve cash first, then pro-rata from holdings.
    Returns actual deducted fee.
    """
    fee = float(max(fee_cad, 0.0))
    if fee <= EPS:
        return 0.0

    nav = state.nav()
    if nav <= EPS:
        state.cash_cad = 0.0
        state.holdings_cad = state.holdings_cad * 0.0
        return 0.0

    if fee >= nav:
        deducted = nav
        state.cash_cad = 0.0
        state.holdings_cad = state.holdings_cad * 0.0
        return deducted

    deducted = 0.0
    cash_take = min(state.cash_cad, fee)
    if cash_take > 0:
        state.cash_cad -= cash_take
        deducted += cash_take
        fee -= cash_take

    if fee > EPS:
        hsum = float(state.holdings_cad.sum())
        if hsum > EPS:
            multiplier = max((hsum - fee) / hsum, 0.0)
            state.holdings_cad = state.holdings_cad * multiplier
            deducted += fee

    return float(deducted)


def _safe_return_series(row: pd.Series, tickers: pd.Index) -> pd.Series:
    """
    Return aligned daily returns with missing values set to zero.
    """
    out = row.reindex(tickers).astype(float).fillna(0.0)
    # Defensive cap for data errors
    out = out.clip(lower=-0.999999, upper=np.inf)
    return out


def _compute_drawdown(nav: pd.Series) -> pd.Series:
    if nav.empty:
        return pd.Series(dtype=float)
    running_max = nav.cummax()
    return nav / running_max - 1.0


# =============================================================================
# Performance statistics
# =============================================================================

def compute_performance_stats(
    net_returns: pd.Series,
    nav: pd.Series,
    periods_per_year: int = 252,
    gross_returns: pd.Series | None = None,
    pre_mgmt_returns: pd.Series | None = None,
    benchmark_returns: pd.Series | None = None,
    rebalance_log: pd.DataFrame | None = None,
    daily_fees: pd.DataFrame | None = None,
) -> dict[str, float]:
    """
    Compute a complete metrics pack for reporting.
    """
    r = pd.Series(net_returns, dtype=float).dropna()
    if r.empty:
        return {}

    years = len(r) / float(periods_per_year)
    total_return = float((1.0 + r).prod() - 1.0)
    cagr = float((1.0 + total_return) ** (1.0 / years) - 1.0) if years > 0 else np.nan
    ann_vol = float(r.std(ddof=1) * np.sqrt(periods_per_year)) if len(r) > 1 else np.nan
    ann_mean = float(r.mean() * periods_per_year)
    sharpe = float(ann_mean / ann_vol) if ann_vol and ann_vol > EPS else np.nan

    downside = r[r < 0.0]
    downside_vol = float(downside.std(ddof=1) * np.sqrt(periods_per_year)) if len(downside) > 1 else np.nan
    sortino = float(ann_mean / downside_vol) if downside_vol and downside_vol > EPS else np.nan

    nav_s = pd.Series(nav, dtype=float).dropna()
    dd = _compute_drawdown(nav_s)
    max_dd = float(dd.min()) if not dd.empty else np.nan
    calmar = float(cagr / abs(max_dd)) if max_dd and max_dd < -EPS else np.nan

    var_95 = float(r.quantile(0.05))
    cvar_95 = float(r[r <= var_95].mean()) if (r <= var_95).any() else np.nan
    omega_denom = abs(float(r[r < 0].sum()))
    omega = float(r[r > 0].sum() / omega_denom) if omega_denom > EPS else np.nan
    win_rate = float((r > 0).mean())

    out = {
        "n_days": float(len(r)),
        "total_return": total_return,
        "cagr": cagr,
        "annualized_return": ann_mean,
        "annualized_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown": max_dd,
        "var_95_daily": var_95,
        "cvar_95_daily": cvar_95,
        "omega": omega,
        "win_rate": win_rate,
    }

    def _cagr(series: pd.Series) -> float:
        if series.empty:
            return np.nan
        tot = float((1.0 + series).prod() - 1.0)
        return float((1.0 + tot) ** (periods_per_year / len(series)) - 1.0)

    net_cagr = _cagr(r)
    out["net_cagr"] = net_cagr

    if gross_returns is not None:
        g = pd.Series(gross_returns, dtype=float).reindex(r.index).dropna()
        if len(g) > 0:
            gross_total = float((1.0 + g).prod() - 1.0)
            gross_cagr = _cagr(g)
            out["gross_total_return"] = gross_total
            out["gross_cagr"] = gross_cagr
            out["total_fee_drag_bps_annual"] = (
                float((gross_cagr - net_cagr) * 10_000)
                if np.isfinite(gross_cagr) and np.isfinite(net_cagr)
                else np.nan
            )

    if pre_mgmt_returns is not None:
        pm = pd.Series(pre_mgmt_returns, dtype=float).reindex(r.index).dropna()
        if len(pm) > 0:
            pre_mgmt_cagr = _cagr(pm)
            out["pre_mgmt_cagr"] = pre_mgmt_cagr
            out["mgmt_fee_drag_bps_annual"] = (
                float((pre_mgmt_cagr - net_cagr) * 10_000)
                if np.isfinite(pre_mgmt_cagr) and np.isfinite(net_cagr)
                else np.nan
            )
            if "gross_cagr" in out and np.isfinite(out["gross_cagr"]):
                out["tx_fee_drag_bps_annual"] = (
                    float((out["gross_cagr"] - pre_mgmt_cagr) * 10_000)
                    if np.isfinite(pre_mgmt_cagr)
                    else np.nan
                )

    if benchmark_returns is not None:
        b = pd.Series(benchmark_returns, dtype=float).dropna()
        common = r.index.intersection(b.index)
        if len(common) > 2:
            rr = r.reindex(common)
            bb = b.reindex(common)
            diff = rr - bb
            cov = float(np.cov(rr.values, bb.values, ddof=1)[0, 1])
            var_b = float(np.var(bb.values, ddof=1))
            beta = cov / var_b if var_b > EPS else np.nan
            alpha_daily = float(rr.mean() - beta * bb.mean()) if np.isfinite(beta) else np.nan
            alpha_ann = alpha_daily * periods_per_year if np.isfinite(alpha_daily) else np.nan
            te = float(diff.std(ddof=1) * np.sqrt(periods_per_year)) if len(diff) > 1 else np.nan
            ir = float((diff.mean() * periods_per_year) / te) if te and te > EPS else np.nan
            out["beta_vs_benchmark"] = beta
            out["alpha_ann_vs_benchmark"] = alpha_ann
            out["tracking_error_ann"] = te
            out["information_ratio"] = ir

    if rebalance_log is not None and not rebalance_log.empty:
        rb = rebalance_log.copy()
        rb["turnover"] = rb["turnover"].astype(float)
        avg_to = float(rb["turnover"].mean())
        out["avg_turnover_per_rebalance"] = avg_to
        out["n_rebalances"] = float(len(rb))
        out["annualized_turnover"] = float(avg_to * (len(rb) / years)) if years > EPS else np.nan

    if daily_fees is not None and not daily_fees.empty:
        ff = daily_fees.copy()
        total_fees = float(ff["fees_total_cad"].sum())
        out["fees_total_cad"] = total_fees
        out["fees_transaction_cad"] = float(ff["tx_fees_cad"].sum())
        out["fees_slippage_cad"] = float(ff["slippage_cad"].sum())
        out["fees_management_cad"] = float(ff["management_fees_cad"].sum())

    return out


# =============================================================================
# Core simulation engine
# =============================================================================

def run_multi_sleeve_backtest(
    daily_returns: pd.DataFrame,
    sleeves: Sequence[SleeveConfig],
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    config: BacktestConfig | None = None,
    benchmark_returns: pd.Series | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Run a full multi-sleeve daily backtest.

    Parameters
    ----------
    daily_returns:
        DataFrame of daily returns, index=dates, columns=tickers.
    sleeves:
        List of sleeve configurations.
    start_date, end_date:
        Optional date filters applied to daily_returns.
    config:
        Global simulation settings.
    benchmark_returns:
        Optional benchmark daily return series.
    verbose:
        If True, prints compact progress checkpoints.
    """
    if config is None:
        config = BacktestConfig()

    if daily_returns is None or daily_returns.empty:
        raise ValueError("daily_returns est vide.")

    if not sleeves:
        raise ValueError("Aucun sleeve fourni.")

    ret = daily_returns.copy()
    ret.index = pd.DatetimeIndex(pd.to_datetime(ret.index)).tz_localize(None).normalize()
    ret = ret.sort_index()
    if start_date is not None:
        ret = ret[ret.index >= _to_ts(start_date)]
    if end_date is not None:
        ret = ret[ret.index <= _to_ts(end_date)]
    if ret.empty:
        raise ValueError("daily_returns est vide sur la fenêtre demandée.")

    if config.fill_missing_returns_with_zero:
        ret = ret.fillna(0.0)

    # Normalize allocations defensively
    alloc = pd.Series({s.name: max(float(s.allocation), 0.0) for s in sleeves}, dtype=float)
    if alloc.sum() <= EPS:
        raise ValueError("Somme des allocations des sleeves non positive.")
    alloc = alloc / alloc.sum()

    # Build schedules
    schedules: dict[str, set[pd.Timestamp]] = {}
    first_day = pd.Timestamp(ret.index[0]).normalize()
    for s in sleeves:
        sch = _build_schedule(s, ret.index)
        if config.force_initial_rebalance:
            sch.add(first_day)
        schedules[s.name] = sch

    # Initialize runtime states
    states: dict[str, _SleeveRuntimeState] = {}
    for s in sleeves:
        st = _SleeveRuntimeState(name=s.name)
        cash0 = float(config.initial_nav_cad * alloc[s.name])
        st.cash_cad = cash0
        st.paper_cash_cad = cash0
        states[s.name] = st

    daily_records: list[dict[str, Any]] = []
    sleeve_nav_records: list[dict[str, Any]] = []
    rebalance_records: list[dict[str, Any]] = []
    trade_records: list[dict[str, Any]] = []

    n_days = len(ret.index)
    checkpoint = max(n_days // 8, 1)

    for i, day in enumerate(ret.index):
        day = pd.Timestamp(day).normalize()
        r_day = ret.loc[day]
        nav_bod = float(sum(st.nav() for st in states.values()))
        signal_idx = max(0, i - int(max(config.signal_lag_steps, 0)))
        signal_day = pd.Timestamp(ret.index[signal_idx]).normalize()

        # --------------------------
        # 1) Rebalances at start-of-day
        # --------------------------
        tx_fees_day = 0.0
        slippage_day = 0.0
        traded_notional_day = 0.0

        for s in sleeves:
            if day not in schedules[s.name]:
                continue

            st = states[s.name]
            nav_before = st.nav()
            current_w = st.current_weights()
            snapshot = SleeveStateSnapshot(
                name=s.name,
                date=day,
                nav_cad=nav_before,
                current_weights=current_w.copy(),
                previous_target_weights=st.previous_target_weights.copy(),
            )

            target_raw = s.weight_provider(signal_day, snapshot)
            target_w = _normalize_weights(target_raw)
            if target_w.empty and s.allow_empty_target:
                continue
            if target_w.empty and not s.allow_empty_target:
                raise ValueError(f"Sleeve {s.name}: weight_provider returned empty weights on {day.date()}.")

            tickers = current_w.index.union(target_w.index)
            prev_w = current_w.reindex(tickers, fill_value=0.0)
            tgt_w = target_w.reindex(tickers, fill_value=0.0)
            exec_w = _apply_weight_delta_threshold(prev_w, tgt_w, s.min_weight_delta)
            min_trade_notional = float(
                s.min_trade_notional_cad
                if s.min_trade_notional_cad is not None
                else config.trade_epsilon_cad
            )
            exec_w = _apply_trade_notional_floor(
                prev_w=prev_w,
                tgt_w=exec_w,
                nav_cad=nav_before,
                min_notional_cad=min_trade_notional,
            )
            exec_w = exec_w[exec_w > EPS]

            current_values = st.holdings_cad.reindex(tickers, fill_value=0.0)
            target_values = nav_before * exec_w.reindex(tickers, fill_value=0.0)
            trade_values = target_values - current_values

            # Turnover on weights (one-way convention: sum(|Δw|) / 2).
            delta_w = exec_w.reindex(tickers, fill_value=0.0) - prev_w
            turnover_twoway = float(delta_w.abs().sum())
            turnover = turnover_twoway / 2.0
            if turnover < float(max(s.min_rebalance_turnover, 0.0)):
                continue

            tx_fee = 0.0
            slippage = 0.0
            n_trades = 0
            for ticker, notional in trade_values.items():
                notional = float(notional)
                if abs(notional) <= min_trade_notional:
                    continue
                fee_tx = float(compute_trade_fee_cad(notional, asset_class=s.asset_class))
                fee_slip = float(abs(notional) * (float(s.slippage_bps) / 10_000.0))
                tx_fee += fee_tx
                slippage += fee_slip
                traded_notional_day += abs(notional)
                n_trades += 1

                trade_records.append(
                    {
                        "date": day,
                        "sleeve": s.name,
                        "ticker": ticker,
                        "trade_notional_cad": notional,
                        "weight_prev": float(prev_w.get(ticker, 0.0)),
                        "weight_target": float(tgt_w.get(ticker, 0.0)),
                        "weight_exec": float(exec_w.get(ticker, 0.0)),
                        "asset_class": s.asset_class,
                        "tx_fee_cad": fee_tx,
                        "slippage_cad": fee_slip,
                    }
                )

            total_rebal_fee = tx_fee + slippage
            _deduct_fee_from_state(st, total_rebal_fee)
            nav_after_fee = st.nav()

            if exec_w.empty:
                st.holdings_cad = pd.Series(dtype=float)
                st.cash_cad = nav_after_fee
            else:
                new_holdings = (nav_after_fee * exec_w).astype(float)
                new_holdings = new_holdings[new_holdings > EPS].sort_index()
                st.holdings_cad = new_holdings
                st.cash_cad = float(max(nav_after_fee - st.holdings_cad.sum(), 0.0))

            # Paper track: same weight decisions, no costs at all.
            paper_nav_before = st.paper_nav()
            if exec_w.empty:
                st.paper_holdings_cad = pd.Series(dtype=float)
                st.paper_cash_cad = paper_nav_before
            else:
                paper_new = (paper_nav_before * exec_w).astype(float)
                paper_new = paper_new[paper_new > EPS].sort_index()
                st.paper_holdings_cad = paper_new
                st.paper_cash_cad = float(max(paper_nav_before - st.paper_holdings_cad.sum(), 0.0))

            st.previous_target_weights = target_w.copy()

            tx_fees_day += tx_fee
            slippage_day += slippage

            rebalance_records.append(
                {
                    "date": day,
                    "sleeve": s.name,
                    "nav_before_cad": nav_before,
                    "nav_after_rebalance_cad": st.nav(),
                    "turnover": turnover,              # one-way (standard)
                    "turnover_twoway": turnover_twoway,
                    "n_trades": int(n_trades),
                    "traded_notional_cad": float(trade_values.abs().sum()),
                    "tx_fees_cad": tx_fee,
                    "slippage_cad": slippage,
                    "fees_total_cad": total_rebal_fee,
                    "rebalance_rule": s.rebalance_rule,
                    "signal_date": signal_day,
                }
            )

        # Capture paper NAV at start-of-day (post-rebalance paper) for gross-return calc.
        paper_nav_bod = float(sum(st.paper_nav() for st in states.values()))

        # --------------------------
        # 2) Market move for the day
        # --------------------------
        for s in sleeves:
            st = states[s.name]
            if not st.holdings_cad.empty:
                rr = _safe_return_series(r_day, st.holdings_cad.index)
                st.holdings_cad = (st.holdings_cad * (1.0 + rr)).astype(float)
                st.holdings_cad = st.holdings_cad[st.holdings_cad > EPS]
            # Paper: same market move, no costs.
            if not st.paper_holdings_cad.empty:
                rr_p = _safe_return_series(r_day, st.paper_holdings_cad.index)
                st.paper_holdings_cad = (st.paper_holdings_cad * (1.0 + rr_p)).astype(float)
                st.paper_holdings_cad = st.paper_holdings_cad[st.paper_holdings_cad > EPS]

        nav_after_market = float(sum(st.nav() for st in states.values()))
        paper_nav_eod = float(sum(st.paper_nav() for st in states.values()))

        # --------------------------
        # 3) Daily management fees
        # --------------------------
        mgmt_fees_day = 0.0
        for s in sleeves:
            st = states[s.name]
            annual_fee = float(config.base_management_fee_annual + s.management_fee_annual)
            if annual_fee <= 0.0:
                continue
            fee = float(st.nav() * annual_fee / float(config.periods_per_year))
            deducted = _deduct_fee_from_state(st, fee)
            mgmt_fees_day += deducted

        nav_eod = float(sum(st.nav() for st in states.values()))

        # Return definitions (cost attribution, from gross to net):
        #   gross_return         : true gross, no tx/slippage/mgmt (paper track)
        #   return_pre_mgmt      : after tx+slippage, before mgmt fee
        #   net_return           : after all costs
        gross_return = (paper_nav_eod / paper_nav_bod - 1.0) if paper_nav_bod > EPS else np.nan
        return_pre_mgmt = (nav_after_market / nav_bod - 1.0) if nav_bod > EPS else np.nan
        net_return = (nav_eod / nav_bod - 1.0) if nav_bod > EPS else np.nan

        daily_records.append(
            {
                "date": day,
                "nav_bod_cad": nav_bod,
                "nav_after_market_cad": nav_after_market,
                "nav_eod_cad": nav_eod,
                "paper_nav_cad": paper_nav_eod,
                "gross_return": gross_return,
                "return_pre_mgmt": return_pre_mgmt,
                "net_return": net_return,
                "tx_fees_cad": tx_fees_day,
                "slippage_cad": slippage_day,
                "management_fees_cad": mgmt_fees_day,
                "fees_total_cad": tx_fees_day + slippage_day + mgmt_fees_day,
                "traded_notional_cad": traded_notional_day,
            }
        )

        row = {"date": day}
        for s in sleeves:
            row[s.name] = states[s.name].nav()
        sleeve_nav_records.append(row)

        if verbose and ((i == 0) or ((i + 1) % checkpoint == 0) or (i == n_days - 1)):
            print(
                f"[{i+1:>4d}/{n_days}] {day.date()} | NAV={nav_eod:,.0f} "
                f"| net={net_return:.3%} | fees={tx_fees_day + slippage_day + mgmt_fees_day:,.0f}"
            )

    daily_df = pd.DataFrame(daily_records).set_index("date").sort_index()
    sleeve_nav_df = pd.DataFrame(sleeve_nav_records).set_index("date").sort_index()
    rebalance_df = pd.DataFrame(rebalance_records).sort_values(["date", "sleeve"]).reset_index(drop=True)
    trades_df = pd.DataFrame(trade_records).sort_values(["date", "sleeve", "ticker"]).reset_index(drop=True)

    daily_df["cum_net"] = (1.0 + daily_df["net_return"].fillna(0.0)).cumprod()
    daily_df["cum_pre_mgmt"] = (1.0 + daily_df["return_pre_mgmt"].fillna(0.0)).cumprod()
    daily_df["cum_gross"] = (1.0 + daily_df["gross_return"].fillna(0.0)).cumprod()
    daily_df["drawdown"] = _compute_drawdown(daily_df["nav_eod_cad"])

    stats = compute_performance_stats(
        net_returns=daily_df["net_return"],
        nav=daily_df["nav_eod_cad"],
        periods_per_year=config.periods_per_year,
        gross_returns=daily_df["gross_return"],
        pre_mgmt_returns=daily_df["return_pre_mgmt"],
        benchmark_returns=benchmark_returns,
        rebalance_log=rebalance_df,
        daily_fees=daily_df[["tx_fees_cad", "slippage_cad", "management_fees_cad", "fees_total_cad"]],
    )

    return {
        "daily": daily_df,
        "sleeve_nav": sleeve_nav_df,
        "rebalance_log": rebalance_df,
        "trade_log": trades_df,
        "stats": stats,
        "meta": {
            "start_date": pd.Timestamp(daily_df.index.min()) if not daily_df.empty else None,
            "end_date": pd.Timestamp(daily_df.index.max()) if not daily_df.empty else None,
            "n_days": int(len(daily_df)),
            "n_sleeves": int(len(sleeves)),
            "allocations": alloc.to_dict(),
        },
    }


# =============================================================================
# Adapters to existing project strategies
# =============================================================================

def make_ff5_provider(
    tickers: Sequence[str],
    start_date: str = "2010-01-01",
    window_months: int = 60,
    gamma: float = 2.0,
    min_w: float = 0.01,
    max_w: float = 0.10,
    fallback_to_previous: bool = True,
) -> WeightProvider:
    """
    Adapter for utils.ff5_fmb.generate_ff5_weights.
    """
    from utils.ff5_fmb import generate_ff5_weights

    tickers_list = list(tickers)

    def _provider(rebalance_date: pd.Timestamp, snapshot: SleeveStateSnapshot):
        try:
            weights, _diag = generate_ff5_weights(
                tickers=tickers_list,
                rebalance_date=rebalance_date,
                start_date=start_date,
                window_months=window_months,
                gamma=gamma,
                min_w=min_w,
                max_w=max_w,
            )
            return weights
        except Exception:
            if fallback_to_previous and not snapshot.previous_target_weights.empty:
                return snapshot.previous_target_weights
            return {}

    return _provider


def precompute_ff5_weights_fast(
    tickers: Sequence[str],
    rebalance_dates: Sequence[pd.Timestamp],
    start_date: str = "2010-01-01",
    window_months: int = 60,
    gamma: float = 2.0,
    min_w: float = 0.01,
    max_w: float = 0.10,
    n_lags_nw: int = 4,
    fallback_to_previous: bool = True,
    verbose: bool = True,
    suppress_internal_output: bool = True,
) -> dict[pd.Timestamp, dict[str, float]]:
    """
    Fast FF5 precomputation:
    - downloads FF5/excess-return inputs once
    - computes weights for each rebalance date from historical slices

    This is significantly faster than calling generate_ff5_weights separately
    at each rebalance date.
    """
    from utils.ff5_fmb import (
        _generate_ff5_weights_from_history,
        _prepare_ff5_estimation_inputs,
    )

    rb_dates = sorted({_to_ts(d) for d in rebalance_dates})
    if not rb_dates:
        return {}

    tickers_list = list(tickers)
    end_date = rb_dates[-1].strftime("%Y-%m-%d")
    ff5, excess = _prepare_ff5_estimation_inputs(tickers_list, start_date, end_date)

    common_months = ff5.index.intersection(excess.index).sort_values()
    if len(common_months) == 0:
        return {}

    # Guard: warn loudly if history is too short to cover the first rebalance.
    needed_start = rb_dates[0] - pd.DateOffset(months=window_months + 1)
    history_start = common_months.min()
    if history_start > needed_start:
        first_feasible = history_start + pd.DateOffset(months=window_months)
        warnings.warn(
            f"[precompute_ff5_weights_fast] Historique FF5 insuffisant: "
            f"commence {history_start.date()}, requis >= {needed_start.date()} "
            f"pour window_months={window_months}. "
            f"Les rebalances avant {first_feasible.date()} seront vides "
            f"(sleeve tombera en cash si allow_empty_target=True).",
            stacklevel=2,
        )

    out: dict[pd.Timestamp, dict[str, float]] = {}
    previous_ok: dict[str, float] | None = None

    for d in rb_dates:
        # Monthly FF5 data: map rebalance date to latest available month <= date
        idx = common_months[common_months <= d]
        if len(idx) == 0:
            if fallback_to_previous and previous_ok is not None:
                out[d] = dict(previous_ok)
            continue
        as_of_month = pd.Timestamp(idx[-1])

        try:
            hist_excess = excess.loc[:as_of_month]
            hist_ff5 = ff5.loc[:as_of_month]

            if suppress_internal_output and not verbose:
                # Silence verbose prints coming from internal FF5 routines.
                with contextlib.redirect_stdout(io.StringIO()):
                    w, _diag = _generate_ff5_weights_from_history(
                        excess_returns_hist=hist_excess,
                        ff5_factors_hist=hist_ff5,
                        window_months=window_months,
                        gamma=gamma,
                        min_w=min_w,
                        max_w=max_w,
                        n_lags_nw=n_lags_nw,
                    )
            else:
                w, _diag = _generate_ff5_weights_from_history(
                    excess_returns_hist=hist_excess,
                    ff5_factors_hist=hist_ff5,
                    window_months=window_months,
                    gamma=gamma,
                    min_w=min_w,
                    max_w=max_w,
                    n_lags_nw=n_lags_nw,
                )
            out[d] = dict(w)
            previous_ok = dict(w)
            if verbose:
                print(f"[FF5 precompute] {d.date()} <- {as_of_month.date()} | n={len(w)}")
        except Exception as exc:
            if fallback_to_previous and previous_ok is not None:
                out[d] = dict(previous_ok)
                if verbose:
                    print(f"[FF5 precompute] {d.date()} fallback previous ({exc})")
            elif verbose:
                print(f"[FF5 precompute] {d.date()} skipped ({exc})")

    return out


def make_precomputed_weight_provider(
    weights_by_date: Mapping[pd.Timestamp, Mapping[str, float] | pd.Series],
    fallback_to_previous: bool = True,
) -> WeightProvider:
    """
    Build a provider from precomputed date->weights.
    If exact date is missing, it uses the latest date <= rebalance_date.
    """
    if not weights_by_date:
        normalized: dict[pd.Timestamp, pd.Series] = {}
    else:
        normalized = {
            _to_ts(d): _normalize_weights(w)
            for d, w in weights_by_date.items()
        }
    known_dates = sorted(normalized.keys())

    def _provider(rebalance_date: pd.Timestamp, snapshot: SleeveStateSnapshot):
        if not known_dates:
            if fallback_to_previous and not snapshot.previous_target_weights.empty:
                return snapshot.previous_target_weights
            return {}

        d = _to_ts(rebalance_date)
        # latest known date <= d
        candidate_dates = [k for k in known_dates if k <= d]
        if not candidate_dates:
            if fallback_to_previous and not snapshot.previous_target_weights.empty:
                return snapshot.previous_target_weights
            return {}

        key = candidate_dates[-1]
        w = normalized.get(key, pd.Series(dtype=float))
        if w.empty:
            if fallback_to_previous and not snapshot.previous_target_weights.empty:
                return snapshot.previous_target_weights
            return {}
        return w

    return _provider


def prepare_bond_inputs(
    start_date: str,
    end_date: str | pd.Timestamp,
    include_credit: bool = True,
    include_tips: bool = True,
    include_hy: bool = False,
    mom_fast: int = 63,
    mom_slow: int = 252,
    vol_window: int = 20,
) -> dict[str, Any]:
    """
    Pre-compute bond features once, then reuse them during backtest.
    """
    from utils.bonds import (
        compute_bond_features,
        compute_curve_regime,
        fetch_fred_curve,
        fetch_prices_yf,
        get_bond_universe,
    )

    tickers = get_bond_universe(
        include_credit=include_credit,
        include_tips=include_tips,
        include_hy=include_hy,
    )
    end_ts = _to_ts(end_date)
    curve = fetch_fred_curve(start_date=start_date, end_date=end_ts)
    curve_regime = compute_curve_regime(curve)
    prices = fetch_prices_yf(tickers=tickers, start_date=start_date, end_date=end_ts)
    features = compute_bond_features(prices, mom_fast=mom_fast, mom_slow=mom_slow, vol_window=vol_window)
    return {
        "tickers": tickers,
        "curve_regime": curve_regime,
        "features": features,
    }


def make_bond_provider(
    features: pd.DataFrame,
    curve_regime: pd.DataFrame,
    long_only: bool = True,
    q: float = 0.30,
    min_w: float = 0.01,
    max_w: float = 0.10,
    use_inverse_vol: bool = True,
    vol_floor: float = 1e-6,
    fallback_to_previous: bool = True,
) -> WeightProvider:
    """
    Adapter for utils.bonds.build_bond_weights_for_date using precomputed inputs.
    """
    from utils.bonds import build_bond_weights_for_date

    def _provider(rebalance_date: pd.Timestamp, snapshot: SleeveStateSnapshot):
        try:
            w = build_bond_weights_for_date(
                features,
                curve_regime,
                rebalance_date=rebalance_date,
                long_only=long_only,
                q=q,
                min_w=min_w,
                max_w=max_w,
                use_inverse_vol=use_inverse_vol,
                vol_floor=vol_floor,
            )
            return w
        except Exception:
            if fallback_to_previous and not snapshot.previous_target_weights.empty:
                return snapshot.previous_target_weights
            return {}

    return _provider


def make_lstm_provider(
    last_model: Any,
    last_scaler: Any,
    xt_aligned: pd.DataFrame,
    r_aligned: pd.DataFrame,
    fallback_to_previous: bool = True,
) -> WeightProvider:
    """
    Adapter for utils.LSTM.infer_clustering_weights.

    Note:
    - For each target date, this adapter slices inputs to <= target_date before
      inference to stay strictly point-in-time.
    """
    from utils.LSTM import infer_clustering_weights

    xt = xt_aligned.copy()
    rr = r_aligned.copy()
    xt.index = pd.DatetimeIndex(pd.to_datetime(xt.index)).tz_localize(None).normalize()
    rr.index = pd.DatetimeIndex(pd.to_datetime(rr.index)).tz_localize(None).normalize()

    def _provider(rebalance_date: pd.Timestamp, snapshot: SleeveStateSnapshot):
        ts = _to_ts(rebalance_date)
        try:
            xt_slice = xt.loc[xt.index <= ts]
            rr_slice = rr.loc[rr.index <= ts]
            if xt_slice.empty or rr_slice.empty:
                if fallback_to_previous and not snapshot.previous_target_weights.empty:
                    return snapshot.previous_target_weights
                return {}

            w = infer_clustering_weights(
                last_model=last_model,
                last_scaler=last_scaler,
                xt_aligned=xt_slice,
                R_aligned=rr_slice,
                target_date=ts,
            )
            if w is None:
                if fallback_to_previous and not snapshot.previous_target_weights.empty:
                    return snapshot.previous_target_weights
                return {}
            return w
        except Exception:
            if fallback_to_previous and not snapshot.previous_target_weights.empty:
                return snapshot.previous_target_weights
            return {}

    return _provider


# =============================================================================
# Data helper
# =============================================================================

def build_daily_return_matrix(
    tickers: Sequence[str],
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    business_days_only: bool = True,
) -> pd.DataFrame:
    """
    Build a daily return matrix aligned on *contemporaneous* dates:
    ret.loc[t] = return(t-1 -> t).

    The anti-look-ahead protection is performed exclusively by the engine via
    BacktestConfig.signal_lag_steps. Do NOT pre-lag prices here (it would
    double-shift the returns relative to signals / benchmarks).

    Uses yfinance auto-adjusted close directly.
    """
    import yfinance as yf

    start = _to_ts(start_date).strftime("%Y-%m-%d")
    end_ts = _to_ts(end_date)
    # yfinance end is exclusive; pad a few days to include the final bar.
    end = (end_ts + pd.Timedelta(days=3)).strftime("%Y-%m-%d")

    tickers_list = list(tickers)
    raw = yf.download(
        tickers_list,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        px = raw["Close"].copy()
    else:
        px = raw[["Close"]].copy()
        if len(tickers_list) == 1:
            px.columns = [tickers_list[0]]

    px = px.sort_index()
    # Restrict to the requested window (yfinance padding)
    px = px.loc[px.index <= end_ts]

    ret = px.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    ret.index = pd.DatetimeIndex(pd.to_datetime(ret.index)).tz_localize(None).normalize()
    if business_days_only:
        ret = ret[ret.index.dayofweek < 5]
    # Drop the first row (NaN from pct_change turned into 0 but carries no info)
    ret = ret.iloc[1:] if len(ret) > 0 else ret
    return ret


# Backward-compatible alias (DEPRECATED name kept so older cells still import).
def build_lagged_daily_return_matrix(
    tickers: Sequence[str],
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    business_days_only: bool = True,
) -> pd.DataFrame:
    """
    DEPRECATED: the former implementation double-lagged returns.
    This is now a thin alias to build_daily_return_matrix().
    """
    warnings.warn(
        "build_lagged_daily_return_matrix is deprecated: use "
        "build_daily_return_matrix (returns are now non-pre-lagged; "
        "rely on BacktestConfig.signal_lag_steps for look-ahead protection).",
        DeprecationWarning,
        stacklevel=2,
    )
    return build_daily_return_matrix(
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        business_days_only=business_days_only,
    )


# =============================================================================
# Plot helper
# =============================================================================

def plot_backtest_dashboard(
    result: Mapping[str, Any],
    benchmark_returns: pd.Series | Mapping[str, pd.Series] | None = None,
    title: str = "Backtest Multi-Sleeves",
):
    """
    Plot a compact 2x2 dashboard for final reporting.
    """
    import matplotlib.pyplot as plt

    daily = pd.DataFrame(result["daily"]).copy()
    if daily.empty:
        raise ValueError("Result has empty daily dataframe.")

    nav = daily["nav_eod_cad"]
    nav_norm = nav / float(nav.iloc[0])
    drawdown = daily["drawdown"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax1, ax2, ax3, ax4 = axes.flatten()

    # 1) Cumulative performance
    ax1.plot(nav_norm.index, nav_norm.values, label="Portfolio (Net)", linewidth=2.0, color="#0B6E4F")
    if benchmark_returns is not None:
        if isinstance(benchmark_returns, Mapping):
            palette = ["#6C757D", "#495057", "#8D99AE", "#ADB5BD", "#343A40"]
            for j, (label, b_ser) in enumerate(benchmark_returns.items()):
                b = pd.Series(b_ser, dtype=float).reindex(daily.index).fillna(0.0)
                b_cum = (1.0 + b).cumprod()
                b_cum = b_cum / float(b_cum.iloc[0])
                ax1.plot(
                    b_cum.index,
                    b_cum.values,
                    label=str(label),
                    linewidth=1.5,
                    color=palette[j % len(palette)],
                    alpha=0.9,
                )
        else:
            b = pd.Series(benchmark_returns, dtype=float).reindex(daily.index).fillna(0.0)
            b_cum = (1.0 + b).cumprod()
            b_cum = b_cum / float(b_cum.iloc[0])
            ax1.plot(b_cum.index, b_cum.values, label="Benchmark", linewidth=1.6, color="#6C757D", alpha=0.85)
    ax1.set_title("Cumulative Performance")
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False)

    # 2) Drawdown
    ax2.fill_between(drawdown.index, drawdown.values, 0.0, color="#BC4749", alpha=0.25)
    ax2.plot(drawdown.index, drawdown.values, color="#BC4749", linewidth=1.6)
    ax2.set_title("Drawdown")
    ax2.grid(alpha=0.25)

    # 3) Fee decomposition (cumulative)
    fee_cols = ["tx_fees_cad", "slippage_cad", "management_fees_cad"]
    fee_cum = daily[fee_cols].cumsum()
    for c, col in zip(fee_cols, ["#1D3557", "#457B9D", "#A8DADC"]):
        ax3.plot(fee_cum.index, fee_cum[c], label=c.replace("_cad", ""), color=col, linewidth=1.6)
    ax3.set_title("Cumulative Fees (CAD)")
    ax3.grid(alpha=0.25)
    ax3.legend(frameon=False)

    # 4) Turnover by rebalance date
    rb = pd.DataFrame(result["rebalance_log"]).copy()
    if not rb.empty:
        to = rb.groupby("date")["turnover"].sum().sort_index()
        ax4.bar(to.index, to.values, color="#F4A261", alpha=0.8)
    ax4.set_title("Turnover at Rebalance")
    ax4.grid(alpha=0.25)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig
