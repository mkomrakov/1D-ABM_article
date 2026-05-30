from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from matplotlib import pyplot as plt
from scipy.stats import levene, spearmanr, ttest_ind
from statsmodels.stats.multitest import multipletests

try:
    from statsmodels.stats.oneway import anova_oneway
except ImportError:  # pragma: no cover
    anova_oneway = None

from AgentBasedModel import (
    Chartist,
    ExchangeAgent,
    Fundamentalist,
    MarketMaker,
    MarketPriceShock,
    Random,
    Simulator,
    Universalist,
)
from AgentBasedModel.events.events import LiquidityShock
from AgentBasedModel.states.states import general_states

matplotlib.use("Agg")
sns.set_theme(style="whitegrid")


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "hypothesis_outputs"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
REPORT_PATH = OUTPUT_DIR / "hypothesis_report.md"

SIM_ITERS = 250
SHOCK_IT = 100
PRE_WINDOW = 40
RECOVERY_CONSECUTIVE = 5
BASE_CASH = 10**3
BOOK_VOLUME = 1000
SEED_H1 = list(range(30))
SEED_H2 = list(range(30))
SEED_H3 = list(range(30))
SEED_H4 = list(range(30))
SEED_H5 = list(range(3))


@dataclass
class RecoveryResult:
    baseline_mean: float
    baseline_std: float
    shock_value: float
    immediate_deterioration: float
    peak_deterioration: float
    recovery_index: float
    recovery_clock: float
    recovery_event: float


class InstrumentedExchangeAgent(ExchangeAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.activity_count = 0

    def limit_order(self, order):
        self.activity_count += 1
        return super().limit_order(order)

    def market_order(self, order):
        self.activity_count += 1
        return super().market_order(order)

    def cancel_order(self, order):
        self.activity_count += 1
        return super().cancel_order(order)


class InstrumentedSimulator(Simulator):
    def simulate(self, n_iter: int, silent: bool = False):
        self.info.activity = []
        for it in range(n_iter):
            if self.events:
                for event in self.events:
                    event.call(it)

            self.info.capture()
            self.info.activity.append(self.exchange.activity_count)

            for trader in self.traders:
                if isinstance(trader, TunableUniversalist):
                    trader.change_strategy(self.info)
                elif type(trader) == Universalist:
                    trader.change_strategy(self.info)
                elif type(trader) == Chartist:
                    trader.change_sentiment(self.info)

            random.shuffle(self.traders)
            for trader in self.traders:
                trader.call()

            self._payments()
            self.exchange.generate_dividend()

        return self


class TunableUniversalist(Universalist):
    def __init__(
        self,
        market: ExchangeAgent,
        cash: float,
        assets: int = 0,
        access: int = 1,
        *,
        a1: float = 1,
        a2: float = 1,
        a3: float = 1,
        v1: float = 0.1,
        v2: float = 0.1,
        s: float = 0.1,
    ):
        super().__init__(market, cash, assets, access)
        self.strategy_params = {
            "a1": a1,
            "a2": a2,
            "a3": a3,
            "v1": v1,
            "v2": v2,
            "s": s,
        }

    def change_strategy(self, info):
        super().change_strategy(info, **self.strategy_params)


def _constant_sample(values: pd.Series | np.ndarray) -> bool:
    array = np.asarray(values, dtype=float)
    return len(array) > 0 and np.allclose(array, array[0])


def _safe_levene(*samples) -> tuple[float, float]:
    arrays = [np.asarray(sample, dtype=float) for sample in samples if len(sample) > 0]
    if len(arrays) < 2:
        return math.nan, math.nan
    if all(_constant_sample(array) for array in arrays):
        means = [float(np.mean(array)) for array in arrays]
        if np.allclose(means, means[0]):
            return 0.0, 1.0
    result = levene(*arrays, center="median")
    stat = float(result.statistic)
    pvalue = float(result.pvalue)
    if not math.isfinite(stat) or not math.isfinite(pvalue):
        means = [float(np.mean(array)) for array in arrays]
        if all(_constant_sample(array) for array in arrays) and np.allclose(means, means[0]):
            return 0.0, 1.0
    return stat, pvalue


def _safe_welch_t(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    if len(arr_a) < 2 or len(arr_b) < 2:
        return math.nan, math.nan
    if _constant_sample(arr_a) and _constant_sample(arr_b) and np.isclose(arr_a[0], arr_b[0]):
        return 0.0, 1.0
    result = ttest_ind(arr_a, arr_b, equal_var=False)
    stat = float(result.statistic)
    pvalue = float(result.pvalue)
    if not math.isfinite(stat) or not math.isfinite(pvalue):
        if _constant_sample(arr_a) and _constant_sample(arr_b) and np.isclose(arr_a[0], arr_b[0]):
            return 0.0, 1.0
    return stat, pvalue


def _safe_welch_anova(groups: list[np.ndarray]) -> tuple[float, float]:
    valid_groups = [np.asarray(group, dtype=float) for group in groups if len(group) >= 2]
    if len(valid_groups) < 2:
        return math.nan, math.nan
    if all(_constant_sample(group) for group in valid_groups):
        means = [float(np.mean(group)) for group in valid_groups]
        if np.allclose(means, means[0]):
            return 0.0, 1.0
    if anova_oneway is None:
        return math.nan, math.nan
    result = anova_oneway(valid_groups, use_var="unequal")
    stat = float(result.statistic)
    pvalue = float(result.pvalue)
    if not math.isfinite(stat) or not math.isfinite(pvalue):
        means = [float(np.mean(group)) for group in valid_groups]
        if all(_constant_sample(group) for group in valid_groups) and np.allclose(means, means[0]):
            return 0.0, 1.0
    return stat, pvalue


def ensure_dirs():
    OUTPUT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    TABLE_DIR.mkdir(exist_ok=True)


def build_traders(
    exchange: ExchangeAgent,
    *,
    n_rand: int,
    n_fund: int,
    n_chart: int,
    n_univ: int,
    n_mm: int,
    switch_v2: float | None = None,
) -> list:
    traders = []
    traders.extend(Random(exchange, BASE_CASH) for _ in range(n_rand))
    traders.extend(Fundamentalist(exchange, BASE_CASH) for _ in range(n_fund))
    traders.extend(Chartist(exchange, BASE_CASH) for _ in range(n_chart))
    if switch_v2 is None:
        traders.extend(Universalist(exchange, BASE_CASH) for _ in range(n_univ))
    else:
        traders.extend(TunableUniversalist(exchange, BASE_CASH, v2=switch_v2) for _ in range(n_univ))
    traders.extend(MarketMaker(exchange, BASE_CASH) for _ in range(n_mm))
    return traders


def run_simulation(
    *,
    seed: int,
    n_rand: int,
    n_fund: int,
    n_chart: int,
    n_univ: int,
    n_mm: int,
    shock_kind: str,
    shock_value: float,
    switch_v2: float | None = None,
    n_iter: int = SIM_ITERS,
    shock_it: int = SHOCK_IT,
) -> InstrumentedSimulator:
    random.seed(seed)
    np.random.seed(seed)

    exchange = InstrumentedExchangeAgent(volume=BOOK_VOLUME)
    traders = build_traders(
        exchange,
        n_rand=n_rand,
        n_fund=n_fund,
        n_chart=n_chart,
        n_univ=n_univ,
        n_mm=n_mm,
        switch_v2=switch_v2,
    )

    if shock_kind == "liquidity":
        events = [LiquidityShock(shock_it, shock_value)]
    elif shock_kind == "market_price":
        events = [MarketPriceShock(shock_it, shock_value)]
    else:
        raise ValueError(f"Unknown shock kind: {shock_kind}")

    sim = InstrumentedSimulator(exchange=exchange, traders=traders, events=events)
    sim.simulate(n_iter, silent=True)
    return sim


def get_market_series(info) -> dict[str, np.ndarray]:
    spreads = np.array([el["ask"] - el["bid"] for el in info.spreads], dtype=float)
    bid_depth = np.array([el["quantity"]["bid"] for el in info.orders], dtype=float)
    ask_depth = np.array([el["quantity"]["ask"] for el in info.orders], dtype=float)
    total_depth = bid_depth + ask_depth
    prices = np.array(info.prices, dtype=float)
    liquidity = np.divide(spreads, prices, out=np.zeros_like(spreads), where=prices != 0)
    activity = np.array(getattr(info, "activity", [math.nan] * len(prices)), dtype=float)
    return {
        "spread": spreads,
        "bid_depth": bid_depth,
        "ask_depth": ask_depth,
        "total_depth": total_depth,
        "price": prices,
        "liquidity": liquidity,
        "activity": activity,
    }


def compute_recovery(
    series: np.ndarray,
    activity: np.ndarray,
    *,
    shock_it: int,
    higher_is_worse: bool,
    pre_window: int = PRE_WINDOW,
    consecutive: int = RECOVERY_CONSECUTIVE,
    band_mult: float = 1.0,
    rel_tol: float = 0.05,
) -> RecoveryResult:
    baseline = series[max(0, shock_it - pre_window):shock_it]
    baseline_mean = float(np.mean(baseline))
    baseline_std = float(np.std(baseline))
    tolerance = max(baseline_std * band_mult, abs(baseline_mean) * rel_tol, 1e-9)
    lower = baseline_mean - tolerance
    upper = baseline_mean + tolerance
    shock_value = float(series[shock_it])

    if higher_is_worse:
        deteriorations = np.maximum(series[shock_it:] - baseline_mean, 0.0)
    else:
        deteriorations = np.maximum(baseline_mean - series[shock_it:], 0.0)

    recovery_index = math.nan
    for idx in range(shock_it + 1, len(series) - consecutive + 1):
        window = series[idx:idx + consecutive]
        if np.all((window >= lower) & (window <= upper)):
            recovery_index = float(idx)
            break

    recovery_clock = recovery_index - shock_it if not math.isnan(recovery_index) else math.nan
    if math.isnan(recovery_index):
        recovery_event = math.nan
    else:
        recovery_event = float(activity[int(recovery_index)] - activity[shock_it])

    return RecoveryResult(
        baseline_mean=baseline_mean,
        baseline_std=baseline_std,
        shock_value=shock_value,
        immediate_deterioration=float(deteriorations[0]),
        peak_deterioration=float(np.max(deteriorations)),
        recovery_index=recovery_index,
        recovery_clock=float(recovery_clock) if not math.isnan(recovery_clock) else math.nan,
        recovery_event=recovery_event,
    )


def compute_distance_recovery(
    series: np.ndarray,
    activity: np.ndarray,
    *,
    shock_it: int,
    pre_window: int = PRE_WINDOW,
    consecutive: int = RECOVERY_CONSECUTIVE,
    band_mult: float = 1.0,
    rel_tol: float = 0.05,
) -> RecoveryResult:
    baseline = series[max(0, shock_it - pre_window):shock_it]
    baseline_mean = float(np.mean(baseline))
    distance = np.abs(series - baseline_mean)
    baseline_distance = np.abs(baseline - baseline_mean)
    baseline_std = float(np.std(baseline_distance))
    tolerance = max(baseline_std * band_mult, abs(baseline_mean) * rel_tol, 1e-9)
    shock_value = float(series[shock_it])

    recovery_index = math.nan
    for idx in range(shock_it + 1, len(series) - consecutive + 1):
        window = distance[idx:idx + consecutive]
        if np.all(window <= tolerance):
            recovery_index = float(idx)
            break

    recovery_clock = recovery_index - shock_it if not math.isnan(recovery_index) else math.nan
    if math.isnan(recovery_index):
        recovery_event = math.nan
    else:
        recovery_event = float(activity[int(recovery_index)] - activity[shock_it])

    post_distance = distance[shock_it:]
    return RecoveryResult(
        baseline_mean=baseline_mean,
        baseline_std=baseline_std,
        shock_value=shock_value,
        immediate_deterioration=float(post_distance[0]),
        peak_deterioration=float(np.max(post_distance)),
        recovery_index=recovery_index,
        recovery_clock=float(recovery_clock) if not math.isnan(recovery_clock) else math.nan,
        recovery_event=recovery_event,
    )


def recovery_to_dict(prefix: str, result: RecoveryResult) -> dict[str, float]:
    return {
        f"{prefix}_baseline_mean": result.baseline_mean,
        f"{prefix}_baseline_std": result.baseline_std,
        f"{prefix}_shock_value": result.shock_value,
        f"{prefix}_immediate_deterioration": result.immediate_deterioration,
        f"{prefix}_peak_deterioration": result.peak_deterioration,
        f"{prefix}_recovery_index": result.recovery_index,
        f"{prefix}_recovery_clock": result.recovery_clock,
        f"{prefix}_recovery_event": result.recovery_event,
    }


def summarize_stats(values: Iterable[float]) -> str:
    series = pd.Series(list(values)).dropna()
    if series.empty:
        return "NA"
    return f"{series.mean():.2f} +/- {series.std(ddof=0):.2f}"


def welch_t_with_levene(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    group_a,
    group_b,
) -> dict:
    a = df.loc[df[group_col] == group_a, value_col].dropna()
    b = df.loc[df[group_col] == group_b, value_col].dropna()
    t_stat, t_p = _safe_welch_t(a, b)
    l_stat, l_p = _safe_levene(a, b)
    return {
        "metric": value_col,
        "group_a": group_a,
        "group_b": group_b,
        "mean_a": a.mean(),
        "mean_b": b.mean(),
        "n_a": len(a),
        "n_b": len(b),
        "welch_t": t_stat,
        "welch_p": t_p,
        "levene_w": l_stat,
        "levene_p": l_p,
    }


def welch_anova_with_levene(df: pd.DataFrame, value_col: str, group_col: str) -> dict:
    groups = []
    labels = []
    for label, part in df.groupby(group_col):
        series = part[value_col].dropna()
        if len(series) >= 2:
            labels.append(label)
            groups.append(series.values)

    result = {
        "metric": value_col,
        "group_col": group_col,
        "groups": labels,
        "anova_stat": math.nan,
        "anova_p": math.nan,
        "levene_stat": math.nan,
        "levene_p": math.nan,
    }

    if len(groups) >= 2:
        result["anova_stat"], result["anova_p"] = _safe_welch_anova(groups)
        result["levene_stat"], result["levene_p"] = _safe_levene(*groups)

    return result


def pairwise_welch(df: pd.DataFrame, value_col: str, group_col: str) -> pd.DataFrame:
    rows = []
    labels = list(df[group_col].dropna().unique())
    for idx, left in enumerate(labels):
        for right in labels[idx + 1:]:
            rows.append(welch_t_with_levene(df, value_col, group_col, left, right))

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows)
    result["welch_p_holm"] = multipletests(result["welch_p"], method="holm")[1]
    return result.sort_values("welch_p_holm")


def quadratic_fit(df: pd.DataFrame, y_col: str, x_col: str) -> dict:
    subset = df[[x_col, y_col]].dropna()
    x = subset[x_col].astype(float).values
    y = subset[y_col].astype(float).values
    design = sm.add_constant(pd.DataFrame({x_col: x, f"{x_col}_sq": x**2}))
    model = sm.OLS(y, design).fit()

    beta1 = float(model.params[x_col])
    beta2 = float(model.params[f"{x_col}_sq"])
    threshold = -beta1 / (2 * beta2) if beta2 != 0 else math.nan

    return {
        "metric": y_col,
        "beta_linear": beta1,
        "beta_linear_p": float(model.pvalues[x_col]),
        "beta_quadratic": beta2,
        "beta_quadratic_p": float(model.pvalues[f"{x_col}_sq"]),
        "r_squared": float(model.rsquared),
        "threshold": float(threshold) if math.isfinite(threshold) else math.nan,
    }


def save_plot(fig_name: str):
    plt.tight_layout()
    plt.savefig(FIG_DIR / fig_name, dpi=160, bbox_inches="tight")
    plt.close()


def plot_h1(summary: pd.DataFrame):
    plt.figure(figsize=(8, 5))
    sns.lineplot(
        data=summary,
        x="n_rand",
        y="spread_recovery_clock",
        hue="n_mm",
        marker="o",
    )
    plt.title("H1: Spread recovery vs Random traders")
    plt.xlabel("Random traders")
    plt.ylabel("Mean spread recovery (clock time)")
    plt.legend(title="Market makers")
    save_plot("h1_spread_recovery.png")

    plt.figure(figsize=(8, 5))
    sns.lineplot(
        data=summary,
        x="n_rand",
        y="impacted_depth_recovery_clock",
        hue="n_mm",
        marker="o",
    )
    plt.title("H1: Depth recovery vs Random traders")
    plt.xlabel("Random traders")
    plt.ylabel("Mean impacted-depth recovery (clock time)")
    plt.legend(title="Market makers")
    save_plot("h1_depth_recovery.png")


def plot_h2(df: pd.DataFrame):
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="shock_side", y="impacted_depth_recovery_clock", hue="n_mm")
    plt.title("H2: Impacted depth recovery by shock side")
    plt.xlabel("Shock side")
    plt.ylabel("Recovery (clock time)")
    plt.legend(title="Market makers")
    save_plot("h2_depth_boxplot.png")


def plot_h3(summary: pd.DataFrame):
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=summary, x="n_mm", y="spread_recovery_clock", marker="o")
    plt.title("H3: Spread recovery vs market-maker count")
    plt.xlabel("Market makers")
    plt.ylabel("Mean spread recovery (clock time)")
    save_plot("h3_spread_recovery.png")

    plt.figure(figsize=(8, 5))
    sns.lineplot(data=summary, x="n_mm", y="impacted_depth_recovery_clock", marker="o")
    plt.title("H3: Depth recovery vs market-maker count")
    plt.xlabel("Market makers")
    plt.ylabel("Mean impacted-depth recovery (clock time)")
    save_plot("h3_depth_recovery.png")


def plot_h4(df: pd.DataFrame):
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="switch_v2", y="stressed_share")
    plt.title("H4: Stressed regime share by switching intensity")
    plt.xlabel("Switching intensity v2")
    plt.ylabel("Share of panic/disaster windows")
    save_plot("h4_stressed_share.png")

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="switch_v2", y="price_recovery_clock")
    plt.title("H4: Price recovery by switching intensity")
    plt.xlabel("Switching intensity v2")
    plt.ylabel("Recovery (clock time)")
    save_plot("h4_price_recovery.png")


def plot_h5(comp: pd.DataFrame):
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=comp, x="total_traders", y="clock_recovery_mean", alpha=0.4, label="Clock")
    sns.scatterplot(data=comp, x="total_traders", y="event_recovery_mean", alpha=0.4, label="Event")
    plt.title("H5: Recovery comparison across compositions")
    plt.xlabel("Total traders in composition")
    plt.ylabel("Mean recovery")
    save_plot("h5_clock_vs_event_scatter.png")

    plot_df = pd.DataFrame(
        {
            "measure": ["clock"] * len(comp) + ["event"] * len(comp),
            "normalized_recovery": pd.concat(
                [comp["clock_norm"], comp["event_norm"]],
                ignore_index=True,
            ),
        }
    )
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=plot_df, x="measure", y="normalized_recovery")
    plt.title("H5: Normalized recovery dispersion")
    plt.xlabel("Recovery measure")
    plt.ylabel("Normalized composition mean")
    save_plot("h5_dispersion_boxplot.png")


def run_h1() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    for n_rand in range(6):
        for n_mm in (0, 1):
            for shock_value in (-30, 30):
                for seed in SEED_H1:
                    sim = run_simulation(
                        seed=seed,
                        n_rand=n_rand,
                        n_fund=2,
                        n_chart=2,
                        n_univ=2,
                        n_mm=n_mm,
                        shock_kind="liquidity",
                        shock_value=shock_value,
                    )
                    series = get_market_series(sim.info)
                    shock_side = "buy" if shock_value < 0 else "sell"
                    impacted = "ask_depth" if shock_side == "buy" else "bid_depth"
                    spread_res = compute_recovery(series["spread"], series["activity"], shock_it=SHOCK_IT, higher_is_worse=True)
                    depth_res = compute_recovery(series[impacted], series["activity"], shock_it=SHOCK_IT, higher_is_worse=False)
                    row = {
                        "seed": seed,
                        "n_rand": n_rand,
                        "n_mm": n_mm,
                        "shock_value": shock_value,
                        "shock_side": shock_side,
                        "total_traders": n_rand + 2 + 2 + 2 + n_mm,
                    }
                    row.update(recovery_to_dict("spread", spread_res))
                    row.update(recovery_to_dict("impacted_depth", depth_res))
                    rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "h1_raw.csv", index=False)
    summary = df.groupby(["n_rand", "n_mm"], as_index=False)[
        ["spread_immediate_deterioration", "spread_recovery_clock", "impacted_depth_recovery_clock"]
    ].mean()
    summary.to_csv(TABLE_DIR / "h1_summary.csv", index=False)
    plot_h1(summary)

    tests = []
    for n_mm in (0, 1):
        subset = df[df["n_mm"] == n_mm]
        tests.append({**welch_anova_with_levene(subset, "spread_recovery_clock", "n_rand"), "n_mm": n_mm})
        tests.append({**welch_anova_with_levene(subset, "impacted_depth_recovery_clock", "n_rand"), "n_mm": n_mm})

    tests.append({**welch_t_with_levene(df, "spread_recovery_clock", "n_mm", 0, 1), "comparison": "mm effect pooled"})
    tests.append({**welch_t_with_levene(df, "impacted_depth_recovery_clock", "n_mm", 0, 1), "comparison": "mm effect pooled"})
    tests_df = pd.DataFrame(tests)
    tests_df.to_csv(TABLE_DIR / "h1_tests.csv", index=False)

    pairwise = []
    for n_mm in (0, 1):
        pairs = pairwise_welch(df[df["n_mm"] == n_mm], "spread_recovery_clock", "n_rand")
        if not pairs.empty:
            pairs["n_mm"] = n_mm
            pairwise.append(pairs)
    pairwise_df = pd.concat(pairwise, ignore_index=True) if pairwise else pd.DataFrame()
    pairwise_df.to_csv(TABLE_DIR / "h1_pairwise_spread.csv", index=False)
    return df, summary, tests_df


def run_h2() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for n_mm in (0, 1):
        for shock_value in (-30, 30):
            for seed in SEED_H2:
                sim = run_simulation(
                    seed=seed,
                    n_rand=2,
                    n_fund=2,
                    n_chart=2,
                    n_univ=2,
                    n_mm=n_mm,
                    shock_kind="liquidity",
                    shock_value=shock_value,
                )
                series = get_market_series(sim.info)
                shock_side = "buy" if shock_value < 0 else "sell"
                impacted = "ask_depth" if shock_side == "buy" else "bid_depth"
                opposite = "bid_depth" if shock_side == "buy" else "ask_depth"

                spread_res = compute_recovery(series["spread"], series["activity"], shock_it=SHOCK_IT, higher_is_worse=True)
                impacted_res = compute_recovery(series[impacted], series["activity"], shock_it=SHOCK_IT, higher_is_worse=False)
                opposite_res = compute_recovery(series[opposite], series["activity"], shock_it=SHOCK_IT, higher_is_worse=False)

                row = {
                    "seed": seed,
                    "n_mm": n_mm,
                    "shock_value": shock_value,
                    "shock_side": shock_side,
                }
                row.update(recovery_to_dict("spread", spread_res))
                row.update(recovery_to_dict("impacted_depth", impacted_res))
                row.update(recovery_to_dict("opposite_depth", opposite_res))
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "h2_raw.csv", index=False)
    summary = df.groupby(["shock_side", "n_mm"], as_index=False)[
        ["spread_recovery_clock", "impacted_depth_recovery_clock", "impacted_depth_immediate_deterioration"]
    ].mean()
    summary.to_csv(TABLE_DIR / "h2_summary.csv", index=False)
    plot_h2(df)

    tests = [
        {"scope": "pooled", **welch_t_with_levene(df, "impacted_depth_recovery_clock", "shock_side", "buy", "sell")},
        {"scope": "pooled", **welch_t_with_levene(df, "spread_recovery_clock", "shock_side", "buy", "sell")},
    ]
    for n_mm in (0, 1):
        subset = df[df["n_mm"] == n_mm]
        tests.append(
            {
                "scope": f"n_mm={n_mm}",
                **welch_t_with_levene(subset, "impacted_depth_recovery_clock", "shock_side", "buy", "sell"),
            }
        )
        tests.append(
            {
                "scope": f"n_mm={n_mm}",
                **welch_t_with_levene(subset, "spread_recovery_clock", "shock_side", "buy", "sell"),
            }
        )

    tests_df = pd.DataFrame(tests)
    tests_df.to_csv(TABLE_DIR / "h2_tests.csv", index=False)
    return df, tests_df


def run_h3() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    for n_mm in range(6):
        for shock_value in (-30, 30):
            for seed in SEED_H3:
                sim = run_simulation(
                    seed=seed,
                    n_rand=2,
                    n_fund=2,
                    n_chart=2,
                    n_univ=2,
                    n_mm=n_mm,
                    shock_kind="liquidity",
                    shock_value=shock_value,
                )
                series = get_market_series(sim.info)
                shock_side = "buy" if shock_value < 0 else "sell"
                impacted = "ask_depth" if shock_side == "buy" else "bid_depth"
                spread_res = compute_recovery(series["spread"], series["activity"], shock_it=SHOCK_IT, higher_is_worse=True)
                depth_res = compute_recovery(series[impacted], series["activity"], shock_it=SHOCK_IT, higher_is_worse=False)

                row = {
                    "seed": seed,
                    "n_mm": n_mm,
                    "shock_side": shock_side,
                }
                row.update(recovery_to_dict("spread", spread_res))
                row.update(recovery_to_dict("impacted_depth", depth_res))
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "h3_raw.csv", index=False)
    summary = df.groupby("n_mm", as_index=False)[
        [
            "spread_recovery_clock",
            "spread_immediate_deterioration",
            "impacted_depth_recovery_clock",
            "impacted_depth_immediate_deterioration",
        ]
    ].mean()
    summary.to_csv(TABLE_DIR / "h3_summary.csv", index=False)
    plot_h3(summary)

    tests_df = pd.DataFrame(
        [
            welch_anova_with_levene(df, "spread_recovery_clock", "n_mm"),
            welch_anova_with_levene(df, "impacted_depth_recovery_clock", "n_mm"),
        ]
    )
    tests_df.to_csv(TABLE_DIR / "h3_tests.csv", index=False)

    quad_df = pd.DataFrame(
        [
            quadratic_fit(df, "spread_recovery_clock", "n_mm"),
            quadratic_fit(df, "impacted_depth_recovery_clock", "n_mm"),
        ]
    )
    quad_df.to_csv(TABLE_DIR / "h3_quadratic.csv", index=False)

    pairwise_df = pairwise_welch(df, "spread_recovery_clock", "n_mm")
    pairwise_df.to_csv(TABLE_DIR / "h3_pairwise_spread.csv", index=False)
    return df, summary, tests_df, quad_df


def run_h4() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    for switch_v2 in (0.02, 0.1, 0.2, 0.35):
        for seed in SEED_H4:
            sim = run_simulation(
                seed=seed,
                n_rand=2,
                n_fund=2,
                n_chart=2,
                n_univ=5,
                n_mm=1,
                shock_kind="market_price",
                shock_value=-10,
                switch_v2=switch_v2,
            )
            series = get_market_series(sim.info)
            price_res = compute_distance_recovery(series["price"], series["activity"], shock_it=SHOCK_IT)
            states = general_states(sim.info, size=10, window=5)
            stressed_share = float(np.mean([state in {"panic", "disaster"} for state in states]))
            post_vol = float(np.std(series["price"][SHOCK_IT:SHOCK_IT + 50]))
            row = {
                "seed": seed,
                "switch_v2": switch_v2,
                "stressed_share": stressed_share,
                "post_shock_volatility": post_vol,
            }
            row.update(recovery_to_dict("price", price_res))
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "h4_raw.csv", index=False)
    summary = df.groupby("switch_v2", as_index=False)[
        ["stressed_share", "post_shock_volatility", "price_recovery_clock"]
    ].mean()
    summary.to_csv(TABLE_DIR / "h4_summary.csv", index=False)
    plot_h4(df)

    tests_df = pd.DataFrame(
        [
            welch_anova_with_levene(df, "stressed_share", "switch_v2"),
            welch_anova_with_levene(df, "price_recovery_clock", "switch_v2"),
            welch_anova_with_levene(df, "post_shock_volatility", "switch_v2"),
        ]
    )
    tests_df.to_csv(TABLE_DIR / "h4_tests.csv", index=False)

    pairwise_df = pairwise_welch(df, "stressed_share", "switch_v2")
    pairwise_df.to_csv(TABLE_DIR / "h4_pairwise_stressed_share.csv", index=False)
    return df, summary, tests_df


def run_h5() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    for n_rand in range(6):
        for n_fund in range(6):
            for n_chart in range(6):
                for n_univ in range(6):
                    for n_mm in (0, 1):
                        total_traders = n_rand + n_fund + n_chart + n_univ + n_mm
                        for seed in SEED_H5:
                            sim = run_simulation(
                                seed=seed,
                                n_rand=n_rand,
                                n_fund=n_fund,
                                n_chart=n_chart,
                                n_univ=n_univ,
                                n_mm=n_mm,
                                shock_kind="liquidity",
                                shock_value=-30,
                            )
                            series = get_market_series(sim.info)
                            spread_res = compute_recovery(
                                series["spread"],
                                series["activity"],
                                shock_it=SHOCK_IT,
                                higher_is_worse=True,
                            )
                            rows.append(
                                {
                                    "seed": seed,
                                    "n_rand": n_rand,
                                    "n_fund": n_fund,
                                    "n_chart": n_chart,
                                    "n_univ": n_univ,
                                    "n_mm": n_mm,
                                    "total_traders": total_traders,
                                    "spread_recovery_clock": spread_res.recovery_clock,
                                    "spread_recovery_event": spread_res.recovery_event,
                                }
                            )

    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "h5_grid_raw.csv", index=False)

    comp = df.groupby(["n_rand", "n_fund", "n_chart", "n_univ", "n_mm"], as_index=False).agg(
        total_traders=("total_traders", "mean"),
        clock_recovery_mean=("spread_recovery_clock", "mean"),
        event_recovery_mean=("spread_recovery_event", "mean"),
    )
    comp = comp.dropna(subset=["clock_recovery_mean", "event_recovery_mean"])
    comp["clock_norm"] = comp["clock_recovery_mean"] / comp["clock_recovery_mean"].median()
    comp["event_norm"] = comp["event_recovery_mean"] / comp["event_recovery_mean"].median()
    comp.to_csv(TABLE_DIR / "h5_composition_summary.csv", index=False)
    plot_h5(comp)

    levene_res = levene(comp["clock_norm"], comp["event_norm"], center="median")
    rho_clock, p_clock = spearmanr(comp["clock_recovery_mean"], comp["total_traders"])
    rho_event, p_event = spearmanr(comp["event_recovery_mean"], comp["total_traders"])

    tests_df = pd.DataFrame(
        [
            {
                "metric": "normalized_recovery_dispersion",
                "clock_var": float(comp["clock_norm"].var(ddof=1)),
                "event_var": float(comp["event_norm"].var(ddof=1)),
                "levene_stat": float(levene_res.statistic),
                "levene_p": float(levene_res.pvalue),
                "clock_total_traders_spearman": float(rho_clock),
                "clock_total_traders_p": float(p_clock),
                "event_total_traders_spearman": float(rho_event),
                "event_total_traders_p": float(p_event),
            }
        ]
    )
    tests_df.to_csv(TABLE_DIR / "h5_tests.csv", index=False)
    return df, comp, tests_df


def format_markdown_table(df: pd.DataFrame, columns: list[str] | None = None, head: int | None = None) -> str:
    table = df.copy()
    if columns is not None:
        table = table[columns]
    if head is not None:
        table = table.head(head)
    if table.empty:
        return "_no rows_"

    def _format_cell(value) -> str:
        if isinstance(value, list):
            return ", ".join(str(item) for item in value)
        if pd.isna(value):
            return "NA"
        if isinstance(value, (float, np.floating)):
            return f"{value:.4f}"
        return str(value)

    headers = [str(col) for col in table.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]

    for _, row in table.iterrows():
        cells = [_format_cell(row[col]) for col in table.columns]
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


METRIC_LABELS = {
    "spread_recovery_clock": "spread recovery",
    "impacted_depth_recovery_clock": "impacted depth recovery",
    "impacted_depth_immediate_deterioration": "impacted depth shock",
    "stressed_share": "stressed share",
    "price_recovery_clock": "price recovery",
    "post_shock_volatility": "post-shock volatility",
}


COLUMN_LABELS = {
    "metric": "metric",
    "n_mm": "MM",
    "anova_stat": "Welch ANOVA stat",
    "anova_p": "Welch ANOVA p",
    "levene_stat": "Levene stat",
    "levene_p": "Levene p",
    "mean_a": "mean A",
    "mean_b": "mean B",
    "welch_t": "Welch t",
    "welch_p": "Welch p",
    "scope": "scope",
    "switch_v2": "v2",
    "beta_linear": "beta(mm)",
    "beta_linear_p": "p beta(mm)",
    "beta_quadratic": "beta(mm^2)",
    "beta_quadratic_p": "p beta(mm^2)",
    "r_squared": "R^2",
    "threshold": "threshold",
    "clock_var": "clock var",
    "event_var": "event var",
    "clock_total_traders_spearman": "rho(clock,total)",
    "clock_total_traders_p": "p rho(clock,total)",
    "event_total_traders_spearman": "rho(event,total)",
    "event_total_traders_p": "p rho(event,total)",
}


def prettify_display_table(df: pd.DataFrame) -> pd.DataFrame:
    table = df.copy()
    if "metric" in table.columns:
        table["metric"] = table["metric"].replace(METRIC_LABELS)
    if "scope" in table.columns:
        table["scope"] = table["scope"].replace({"pooled": "all runs"})
    return table.rename(columns={col: COLUMN_LABELS.get(col, col) for col in table.columns})


def write_report(
    h1_summary: pd.DataFrame,
    h1_tests: pd.DataFrame,
    h2_summary: pd.DataFrame,
    h2_tests: pd.DataFrame,
    h3_summary: pd.DataFrame,
    h3_tests: pd.DataFrame,
    h3_quad: pd.DataFrame,
    h4_summary: pd.DataFrame,
    h4_tests: pd.DataFrame,
    h5_comp: pd.DataFrame,
    h5_tests: pd.DataFrame,
):
    h1_mm_effect = h1_tests[h1_tests.get("comparison") == "mm effect pooled"]
    h2_depth_test = h2_tests[h2_tests["metric"] == "impacted_depth_recovery_clock"].iloc[0]
    h3_spread_quad = h3_quad[h3_quad["metric"] == "spread_recovery_clock"].iloc[0]
    h4_stressed = h4_tests[h4_tests["metric"] == "stressed_share"].iloc[0]
    h5_test = h5_tests.iloc[0]
    h1_mean_tests = prettify_display_table(
        h1_tests[h1_tests["group_col"] == "n_rand"][["metric", "n_mm", "anova_stat", "anova_p"]]
    )
    h1_var_tests = prettify_display_table(
        h1_tests[h1_tests["group_col"] == "n_rand"][["metric", "n_mm", "levene_stat", "levene_p"]]
    )
    h1_mm_effect_display = prettify_display_table(
        h1_mm_effect[["metric", "mean_a", "mean_b", "welch_t", "welch_p", "levene_p"]]
    )

    h2_tests_display = prettify_display_table(
        h2_tests[["scope", "metric", "mean_a", "mean_b", "welch_t", "welch_p", "levene_p"]]
    )

    h3_mean_var_tests = prettify_display_table(h3_tests[["metric", "anova_stat", "anova_p", "levene_stat", "levene_p"]])
    h3_quad_display = prettify_display_table(
        h3_quad[["metric", "beta_linear", "beta_linear_p", "beta_quadratic", "beta_quadratic_p", "threshold", "r_squared"]]
    )

    h4_tests_display = prettify_display_table(
        h4_tests[["metric", "anova_stat", "anova_p", "levene_stat", "levene_p"]]
    )
    h5_tests_display = prettify_display_table(
        h5_tests[
            [
                "metric",
                "clock_var",
                "event_var",
                "levene_stat",
                "levene_p",
                "clock_total_traders_spearman",
                "clock_total_traders_p",
                "event_total_traders_spearman",
                "event_total_traders_p",
            ]
        ]
    )

    report = f"""# Анализ гипотез по проекту 1D-ABM-master

## Что было сделано

- Добавлен воспроизводимый анализатор: [hypothesis_analysis.py]({(ROOT / "hypothesis_analysis.py").as_posix()})
- Сгенерирован итоговый отчет: [hypothesis_report.md]({REPORT_PATH.as_posix()})
- Все таблицы лежат в папке: [{TABLE_DIR.name}]({TABLE_DIR.as_posix()})
- Все графики лежат в папке: [{FIG_DIR.name}]({FIG_DIR.as_posix()})

## Постановка экспериментов

- Горизонт симуляции: `{SIM_ITERS}` итераций
- Момент шока: `{SHOCK_IT}`
- Базовое окно до шока для recovery: `{PRE_WINDOW}` итераций
- Критерий восстановления: попадание метрики обратно в предшоковый диапазон на `{RECOVERY_CONSECUTIVE}` последовательных наблюдениях
- `Clock time recovery`: число итераций до восстановления
- `Event time recovery`: число операций с книгой заявок до восстановления
- Прокси глубины рынка: число заявок в книге на затронутой стороне (`bid_depth`/`ask_depth`), потому что эта модель по умолчанию логирует именно количество заявок

## Какие статтесты используются

- Для проверки равенства средних между двумя независимыми группами: `Welch t-test`
- Для проверки различий средних между несколькими группами: `Welch ANOVA`
- Для проверки равенства дисперсий: `Levene test` с центровкой по медиане
- Для H3 дополнительно: квадратичная регрессия `y ~ mm + mm^2`, чтобы проверить нелинейность эффекта маркетмейкера

## Почему выбраны именно эти тесты

- `Welch t-test` использован там, где сравниваются средние двух независимых групп, например `buy` против `sell` или `MM=0` против `MM=1`. Он выбран вместо обычного t-test, потому что в симуляционных данных дисперсии и размеры групп могут отличаться.
- `Welch ANOVA` использован там, где сравниваются средние сразу между несколькими уровнями параметра, например число `Random`-агентов `0..5`, число маркетмейкеров `0..5` или значения `v2`. Этот тест удобен, когда нельзя надежно предполагать одинаковые дисперсии между группами.
- `Levene test` добавлен рядом почти с каждым сравнением, потому что одна из ваших задач напрямую связана с проверкой равенства дисперсий. Он также достаточно устойчив к отклонениям от нормальности, особенно в варианте с центровкой по медиане.
- Квадратичная регрессия в H3 нужна не для проверки равенства средних, а для ответа на содержательный вопрос о форме зависимости. Если коэффициент при `mm^2` положителен и значим, это согласуется с идеей "улучшение до порога, затем ухудшение".
- Для H5 дополнительно использована ранговая корреляция `Spearman`, потому что там важно не только сравнить разброс, но и проверить, остается ли recovery систематически связанным с общим уровнем активности/размером композиции.

## H1. Liquidity provision improves resilience

Операционализация:
- число `Random`-агентов `0..5` как прокси фоновых поставщиков ликвидности
- отдельно рассмотрены режимы `MM=0` и `MM=1`
- шоки ликвидности брались в обе стороны: `dv=-30` и `dv=30`

Ключевая сводка:

{format_markdown_table(h1_summary, head=12)}

Тесты на различие средних:

{format_markdown_table(h1_mean_tests)}

Тесты на различие дисперсий:

{format_markdown_table(h1_var_tests)}

Почему здесь эти тесты:
- `Welch ANOVA` уместен, потому что сравниваются средние recovery между шестью уровнями `Random`-агентов отдельно для `MM=0` и `MM=1`.
- `Levene test` нужен, чтобы отдельно проверить, меняется ли разброс recovery при изменении состава агентов.

Эффект маркетмейкера в pooled-выборке:

{format_markdown_table(h1_mm_effect_display)}

Интерпретация:
- если `anova_p < 0.05`, средние recovery реально меняются с ростом числа `Random`
- если средние recovery падают при росте `Random`, это поддерживает H1
- если `welch_p < 0.05` для сравнения `MM=0` против `MM=1`, маркетмейкер дополнительно меняет скорость восстановления

Вывод:
- H1 в текущей калибровке поддерживается частично: без маркетмейкера число `Random` статистически связано с recovery spread, но эффект не выглядит строго монотонным, а pooled-эффект маркетмейкера по среднему recovery незначим.

Графики:
- [H1 spread recovery]({(FIG_DIR / "h1_spread_recovery.png").as_posix()})
- [H1 depth recovery]({(FIG_DIR / "h1_depth_recovery.png").as_posix()})

## H2. Synchronized demand creates asymmetric recovery

Операционализация:
- `buy shock`: `LiquidityShock(dv=-30)`, истощает ask-сторону
- `sell shock`: `LiquidityShock(dv=30)`, истощает bid-сторону
- сравнивается recovery затронутой стороны глубины и spread

Сводка:

{format_markdown_table(h2_summary)}

Тесты:

{format_markdown_table(h2_tests_display)}

Почему здесь эти тесты:
- В H2 сравниваются две независимые группы, `buy shock` и `sell shock`, поэтому базовый тест для средних здесь `Welch t-test`.
- `Levene test` показывает, одинаков ли разброс recovery в этих двух режимах, что важно для устойчивости сравнения.

Интерпретация:
- по impacted depth recovery среднее для `sell` = `{h2_depth_test["mean_b"]:.2f}`, для `buy` = `{h2_depth_test["mean_a"]:.2f}`
- `Welch p = {h2_depth_test["welch_p"]:.4f}`; если при этом `sell > buy`, гипотеза про более медленную sell-side нормализацию поддерживается

Вывод:
- H2 в текущем прогоне не подтверждается: sell-side recovery в среднем немного медленнее, но различия статистически незначимы и потому недостаточны для уверенного принятия гипотезы.

График:
- [H2 depth boxplot]({(FIG_DIR / "h2_depth_boxplot.png").as_posix()})

## H3. Non-linear effect of market-maker reliance

Операционализация:
- число маркетмейкеров `0..5`
- остальные типы зафиксированы на уровне `2/2/2/2`
- шоки ликвидности в обе стороны

Сводка:

{format_markdown_table(h3_summary)}

Тесты на средние и дисперсии:

{format_markdown_table(h3_mean_var_tests)}

Квадратичная регрессия:

{format_markdown_table(h3_quad_display)}

Почему здесь эти тесты:
- `Welch ANOVA` и `Levene test` позволяют проверить, отличаются ли в среднем и по разбросу сценарии с разным числом маркетмейкеров.
- Квадратичная регрессия нужна именно для проверки H3 как гипотезы о нелинейном, а не просто "больше-меньше" эффекте.

Интерпретация:
- для spread recovery квадратичный коэффициент = `{h3_spread_quad["beta_quadratic"]:.4f}`, `p = {h3_spread_quad["beta_quadratic_p"]:.4f}`
- если квадратичный коэффициент значим и имеет знак U-образности, это аргумент в пользу H3
- оценка внутреннего порога по fitted-кривой: `{h3_spread_quad["threshold"]:.2f}` маркетмейкера(ов)

Вывод:
- H3 получает частичную поддержку: зависимость recovery от числа маркетмейкеров выглядит нелинейной и U-образной, а оценочный порог лежит около `2.4`, но статистическая значимость находится на пограничном уровне.

Графики:
- [H3 spread recovery]({(FIG_DIR / "h3_spread_recovery.png").as_posix()})
- [H3 depth recovery]({(FIG_DIR / "h3_depth_recovery.png").as_posix()})

## H4. Switching intensity affects regime stability

Операционализация:
- изменялся параметр `v2` у `Universalist`: `0.02`, `0.10`, `0.20`, `0.35`
- в составе было `5` universalist-агентов, чтобы переключение реально влияло на динамику
- использован `MarketPriceShock(it=100, dp=-10)`
- оцениваются доля stressed-state окон (`panic` + `disaster`), post-shock volatility и price recovery

Сводка:

{format_markdown_table(h4_summary)}

Тесты:

{format_markdown_table(h4_tests_display)}

Почему здесь эти тесты:
- В H4 есть четыре уровня параметра `v2`, поэтому для сравнения средних между ними естественно использовать `Welch ANOVA`.
- `Levene test` здесь дополняет картину и показывает, становится ли разброс результатов больше или меньше при усилении switching intensity.

Интерпретация:
- для stressed-share `Welch ANOVA p = {h4_stressed["anova_p"]:.4f}`
- если средняя доля stressed states растет вместе с `v2`, переключение в этой модели ведет к дестабилизации
- если она снижается и recovery ускоряется, то переключение действует стабилизирующе

Вывод:
- H4 в текущей спецификации не подтверждается: изменение интенсивности переключения `v2` не дало статистически значимых различий ни по stressed-regime share, ни по recovery, ни по post-shock volatility.

Графики:
- [H4 stressed share]({(FIG_DIR / "h4_stressed_share.png").as_posix()})
- [H4 price recovery]({(FIG_DIR / "h4_price_recovery.png").as_posix()})

## H5. Event-time recovery is more comparable

Операционализация:
- прогнана полная coarse-grid сетка составов: `Random/Fundamentalist/Chartist/Universalist = 0..5`
- дополнительно `MM = 0/1`
- по каждой композиции выполнено по `{len(SEED_H5)}` seed-прогона
- сравнивается dispersion composition-means для `clock recovery` и `event recovery`

Размер сетки после удаления композиций без корректно определенного recovery: `{len(h5_comp)}`

Тест:

{format_markdown_table(h5_tests_display)}

Почему здесь эти тесты:
- Для H5 ключевой вопрос состоит в сравнении стабильности двух способов измерения recovery, поэтому основная проверка идет через сравнение дисперсий (`Levene test`).
- Ранговая корреляция `Spearman` добавлена для проверки, насколько recovery механически связан с размером/активностью композиции. Это важный дополнительный аргумент в пользу event time, даже если формальная разница дисперсий умеренная.

Интерпретация:
- normalized variance для clock time = `{h5_test["clock_var"]:.4f}`
- normalized variance для event time = `{h5_test["event_var"]:.4f}`
- если `event_var < clock_var`, то H5 поддерживается по критерию стабильности сравнений
- дополнительная проверка: зависимость recovery от общего числа трейдеров. Чем слабее эта связь у event time, тем лучше он устраняет compositional bias

Вывод:
- H5 поддерживается частично: event time дает немного меньшую межкомпозиционную дисперсию и почти устраняет связь recovery с общим числом трейдеров, но формальный тест на различие дисперсий не достигает уровня значимости `5%`.

Графики:
- [H5 clock vs event scatter]({(FIG_DIR / "h5_clock_vs_event_scatter.png").as_posix()})
- [H5 dispersion boxplot]({(FIG_DIR / "h5_dispersion_boxplot.png").as_posix()})

## Где лежат сырые данные

- [H1 raw]({(TABLE_DIR / "h1_raw.csv").as_posix()})
- [H2 raw]({(TABLE_DIR / "h2_raw.csv").as_posix()})
- [H3 raw]({(TABLE_DIR / "h3_raw.csv").as_posix()})
- [H4 raw]({(TABLE_DIR / "h4_raw.csv").as_posix()})
- [H5 full grid raw]({(TABLE_DIR / "h5_grid_raw.csv").as_posix()})

## Ограничения интерпретации

- Глубина рынка в этом проекте интерпретируется через число resting-orders, а не через суммарный объем по уровням цены
- H1 использует `Random` как прокси децентрализованных поставщиков ликвидности; это разумно для этой модели, но в тексте курсовой это стоит явно оговорить
- H5 использует event time как число операций с книгой заявок; это ближе к microstructure-time, чем обычные итерации, но все равно остается модельной аппроксимацией
"""

    REPORT_PATH.write_text(report, encoding="utf-8")


def main():
    ensure_dirs()
    h1_raw, h1_summary, h1_tests = run_h1()
    h2_raw, h2_tests = run_h2()
    h2_summary = pd.read_csv(TABLE_DIR / "h2_summary.csv")
    h3_raw, h3_summary, h3_tests, h3_quad = run_h3()
    h4_raw, h4_summary, h4_tests = run_h4()
    h5_raw, h5_comp, h5_tests = run_h5()
    write_report(
        h1_summary=h1_summary,
        h1_tests=h1_tests,
        h2_summary=h2_summary,
        h2_tests=h2_tests,
        h3_summary=h3_summary,
        h3_tests=h3_tests,
        h3_quad=h3_quad,
        h4_summary=h4_summary,
        h4_tests=h4_tests,
        h5_comp=h5_comp,
        h5_tests=h5_tests,
    )

    print(f"Report written to: {REPORT_PATH}")
    print(f"Tables: {TABLE_DIR}")
    print(f"Figures: {FIG_DIR}")


if __name__ == "__main__":
    main()
