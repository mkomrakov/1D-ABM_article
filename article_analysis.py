from __future__ import annotations

import math
import random
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

from AgentBasedModel.agents.agents import (
    Chartist,
    ExchangeAgent,
    Fundamentalist,
    MarketMaker,
    Random,
    Universalist,
)
from AgentBasedModel.events.events import Event
from AgentBasedModel.simulator.simulator import Simulator


ROOT = Path(__file__).resolve().parent

SIM_ITERS_BASE = 250
SHOCK_IT = 100
PRE_WINDOW = 40
RECOVERY_WINDOWS = (3, 5, 10)
BASE_RECOVERY_WINDOW = 5
POST_SUMMARY_WINDOW = 5
ROLLING_VOL_WINDOW = 10
BASE_CASH = 10**3
BASE_ASSETS = 0
BOOK_PRICE = 100
BOOK_STD = 25
BOOK_VOLUME = 1000
RISK_FREE = 5e-4
TRANSACTION_COST = 0
BASE_COMPOSITION = {
    "n_rand": 2,
    "n_fund": 2,
    "n_chart": 2,
    "n_univ": 2,
    "n_mm": 1,
}
MAIN_SEEDS = list(range(30))
ROBUSTNESS_SEEDS = list(range(30))
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 20260624


ARTICLE_COLUMNS = [
    "run_id",
    "seed",
    "scenario",
    "shock_type",
    "shock_amplitude",
    "total_shock_amplitude",
    "K",
    "DeltaT",
    "shock_frequency",
    "beta",
    "R",
    "theta",
    "agent_type",
    "market_maker_share",
    "max_drawdown",
    "peak_failed_fraction",
    "final_failed_fraction",
    "recovery_time",
    "spread_before",
    "spread_after",
    "depth_before",
    "depth_after",
    "rolling_volatility_peak",
    "benchmark_like",
    "critical_frequency",
    "notes",
]


@dataclass(frozen=True)
class Scenario:
    name: str
    amplitude: float
    k: int
    delta_t: int | None
    seeds: list[int]
    n_rand: int = BASE_COMPOSITION["n_rand"]
    n_fund: int = BASE_COMPOSITION["n_fund"]
    n_chart: int = BASE_COMPOSITION["n_chart"]
    n_univ: int = BASE_COMPOSITION["n_univ"]
    n_mm: int = BASE_COMPOSITION["n_mm"]
    notes: str = ""

    @property
    def total_amplitude(self) -> float:
        return self.amplitude * self.k

    @property
    def last_shock_it(self) -> int:
        if self.delta_t is None:
            return SHOCK_IT
        return SHOCK_IT + (self.k - 1) * self.delta_t

    @property
    def n_iter(self) -> int:
        return max(SIM_ITERS_BASE, self.last_shock_it + 150)


class RelativeBookPriceCascade(Event):
    """Applies K additive percentage shocks relative to the first-shock price.

    The original repository provides MarketPriceShock as an absolute price-book
    shift. For article scenarios stated in percentages, this event stores the
    market midpoint at the first cascade date and then shifts every order by
    anchor_price * amplitude at each scheduled date. Thus 5 x -4% has the same
    additive total amplitude as one -20% shock relative to the first shock price.
    """

    def __init__(self, first_it: int, amplitude: float, k: int, delta_t: int | None):
        super().__init__(first_it)
        self.first_it = first_it
        self.amplitude = amplitude
        self.k = k
        self.delta_t = 0 if delta_t is None else delta_t
        self.schedule = {first_it + i * self.delta_t for i in range(k)}
        self.anchor_price: float | None = None

    def __repr__(self):
        return (
            f"relative book price cascade "
            f"(it={self.first_it}, amplitude={self.amplitude}, K={self.k}, DeltaT={self.delta_t})"
        )

    def call(self, it: int):
        if self.simulator is None:
            raise Exception("No simulator link found")
        if it not in self.schedule:
            return
        if self.anchor_price is None:
            self.anchor_price = self.simulator.exchange.price()
        delta = self.anchor_price * self.amplitude
        for order in chain(*self.simulator.exchange.order_book.values()):
            order.price = round(max(order.price + delta, 0.1), 1)


def build_traders(exchange: ExchangeAgent, scenario: Scenario) -> list:
    traders = []
    traders.extend(Random(exchange, BASE_CASH, BASE_ASSETS) for _ in range(scenario.n_rand))
    traders.extend(Fundamentalist(exchange, BASE_CASH, BASE_ASSETS) for _ in range(scenario.n_fund))
    traders.extend(Chartist(exchange, BASE_CASH, BASE_ASSETS) for _ in range(scenario.n_chart))
    traders.extend(Universalist(exchange, BASE_CASH, BASE_ASSETS) for _ in range(scenario.n_univ))
    traders.extend(MarketMaker(exchange, BASE_CASH, BASE_ASSETS) for _ in range(scenario.n_mm))
    return traders


def run_scenario(seed: int, scenario: Scenario) -> Simulator:
    random.seed(seed)
    np.random.seed(seed)
    exchange = ExchangeAgent(
        price=BOOK_PRICE,
        std=BOOK_STD,
        volume=BOOK_VOLUME,
        rf=RISK_FREE,
        transaction_cost=TRANSACTION_COST,
    )
    event = RelativeBookPriceCascade(
        first_it=SHOCK_IT,
        amplitude=scenario.amplitude,
        k=scenario.k,
        delta_t=scenario.delta_t,
    )
    sim = Simulator(exchange=exchange, traders=build_traders(exchange, scenario), events=[event])
    sim.simulate(scenario.n_iter, silent=True)
    return sim


def spreads(info) -> np.ndarray:
    return np.asarray([item["ask"] - item["bid"] for item in info.spreads], dtype=float)


def depths(info) -> np.ndarray:
    return np.asarray(
        [item["quantity"]["bid"] + item["quantity"]["ask"] for item in info.orders],
        dtype=float,
    )


def returns(prices: np.ndarray) -> np.ndarray:
    prev = prices[:-1]
    nxt = prices[1:]
    return np.divide(nxt - prev, prev, out=np.zeros_like(prev), where=prev != 0)


def max_drawdown(prices: np.ndarray, start_idx: int) -> float:
    path = prices[max(0, start_idx - 1):]
    if len(path) < 2:
        return math.nan
    running_peak = np.maximum.accumulate(path)
    drawdowns = np.divide(
        running_peak - path,
        running_peak,
        out=np.zeros_like(path),
        where=running_peak != 0,
    )
    return float(np.max(drawdowns))


def rolling_volatility_peak(prices: np.ndarray, start_idx: int) -> float:
    r = returns(prices)
    if len(r) < ROLLING_VOL_WINDOW:
        return math.nan
    start = max(0, start_idx - 1)
    post = r[start:]
    if len(post) < ROLLING_VOL_WINDOW:
        return math.nan
    vols = [float(np.std(post[i:i + ROLLING_VOL_WINDOW], ddof=0)) for i in range(len(post) - ROLLING_VOL_WINDOW + 1)]
    return float(np.max(vols)) if vols else math.nan


def recovery_time(
    series: np.ndarray,
    *,
    shock_it: int,
    last_shock_it: int,
    consecutive: int,
    pre_window: int = PRE_WINDOW,
    rel_tol: float = 0.05,
) -> tuple[float, float]:
    baseline = series[max(0, shock_it - pre_window):shock_it]
    baseline_mean = float(np.mean(baseline))
    baseline_std = float(np.std(baseline, ddof=0))
    tolerance = max(baseline_std, abs(baseline_mean) * rel_tol, 1e-9)
    low = baseline_mean - tolerance
    high = baseline_mean + tolerance
    scan_start = last_shock_it + 1
    for idx in range(scan_start, len(series) - consecutive + 1):
        window = series[idx:idx + consecutive]
        if np.all((window >= low) & (window <= high)):
            return float(idx - shock_it), float(idx - last_shock_it)
    return math.nan, math.nan


def summarize_run(seed: int, scenario: Scenario, sim: Simulator) -> dict:
    price = np.asarray(sim.info.prices, dtype=float)
    spread = spreads(sim.info)
    depth = depths(sim.info)
    pre_slice = slice(max(0, SHOCK_IT - PRE_WINDOW), SHOCK_IT)
    post_slice = slice(
        scenario.last_shock_it,
        min(len(price), scenario.last_shock_it + POST_SUMMARY_WINDOW),
    )
    rt5, rt5_after_last = recovery_time(
        price,
        shock_it=SHOCK_IT,
        last_shock_it=scenario.last_shock_it,
        consecutive=BASE_RECOVERY_WINDOW,
    )
    recovery_by_window = {}
    for window in RECOVERY_WINDOWS:
        rt, rt_after_last = recovery_time(
            price,
            shock_it=SHOCK_IT,
            last_shock_it=scenario.last_shock_it,
            consecutive=window,
        )
        recovery_by_window[f"recovery_time_w{window}"] = rt
        recovery_by_window[f"recovery_time_after_last_w{window}"] = rt_after_last

    total_agents = scenario.n_rand + scenario.n_fund + scenario.n_chart + scenario.n_univ + scenario.n_mm
    row = {
        "run_id": f"{scenario.name}_seed_{seed}",
        "seed": seed,
        "scenario": scenario.name,
        "shock_type": "relative_market_price_cascade",
        "shock_amplitude": scenario.amplitude,
        "total_shock_amplitude": scenario.total_amplitude,
        "K": scenario.k,
        "DeltaT": scenario.delta_t,
        "shock_frequency": math.nan if scenario.delta_t in (None, 0) else 1 / scenario.delta_t,
        "beta": math.nan,
        "R": math.nan,
        "theta": math.nan,
        "agent_type": math.nan,
        "market_maker_share": scenario.n_mm / total_agents if total_agents else math.nan,
        "n_rand": scenario.n_rand,
        "n_fund": scenario.n_fund,
        "n_chart": scenario.n_chart,
        "n_univ": scenario.n_univ,
        "n_mm": scenario.n_mm,
        "n_agents": total_agents,
        "n_iter": scenario.n_iter,
        "shock_it": SHOCK_IT,
        "last_shock_it": scenario.last_shock_it,
        "max_drawdown": max_drawdown(price, SHOCK_IT),
        "peak_failed_fraction": math.nan,
        "final_failed_fraction": math.nan,
        "recovery_time": rt5,
        "recovery_time_after_last": rt5_after_last,
        "spread_before": float(np.mean(spread[pre_slice])),
        "spread_after": float(np.mean(spread[post_slice])),
        "depth_before": float(np.mean(depth[pre_slice])),
        "depth_after": float(np.mean(depth[post_slice])),
        "price_before": float(np.mean(price[pre_slice])),
        "price_after": float(np.mean(price[post_slice])),
        "rolling_volatility_peak": rolling_volatility_peak(price, SHOCK_IT),
        "benchmark_like": math.nan,
        "critical_frequency": math.nan,
        "notes": scenario.notes,
    }
    row.update(recovery_by_window)
    return row


def scenario_grid() -> list[Scenario]:
    scenarios = [
        Scenario(
            name="single_price_minus20",
            amplitude=-0.20,
            k=1,
            delta_t=None,
            seeds=MAIN_SEEDS,
            notes="Single relative book-price shock implemented in article_analysis.py; original MarketPriceShock is absolute.",
        )
    ]
    for dt in (5, 10, 20, 40):
        scenarios.append(
            Scenario(
                name=f"cascade_5x_minus4_dt{dt}",
                amplitude=-0.04,
                k=5,
                delta_t=dt,
                seeds=MAIN_SEEDS,
                notes="Five relative book-price shocks; additive total amplitude is -20 percent of first-shock price.",
            )
        )
    for dt in (5, 10, 20, 40):
        scenarios.append(
            Scenario(
                name=f"cascade_20x_minus1_dt{dt}",
                amplitude=-0.01,
                k=20,
                delta_t=dt,
                seeds=MAIN_SEEDS,
                notes="Twenty relative book-price shocks; additive total amplitude is -20 percent of first-shock price.",
            )
        )
    scenarios.extend(
        [
            Scenario(
                name="robust_no_market_maker_cascade_5x_minus4_dt10",
                amplitude=-0.04,
                k=5,
                delta_t=10,
                seeds=ROBUSTNESS_SEEDS,
                n_mm=0,
                notes="Market-maker-share robustness scenario.",
            ),
            Scenario(
                name="robust_baseline_market_maker_cascade_5x_minus4_dt10",
                amplitude=-0.04,
                k=5,
                delta_t=10,
                seeds=ROBUSTNESS_SEEDS,
                n_mm=1,
                notes="Market-maker-share robustness scenario.",
            ),
            Scenario(
                name="robust_high_market_maker_cascade_5x_minus4_dt10",
                amplitude=-0.04,
                k=5,
                delta_t=10,
                seeds=ROBUSTNESS_SEEDS,
                n_mm=3,
                notes="Market-maker-share robustness scenario.",
            ),
        ]
    )
    return scenarios


def add_benchmark_indicators(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    benchmark = result.loc[result["scenario"] == "single_price_minus20", "max_drawdown"].dropna()
    if benchmark.empty:
        return result
    threshold = 0.9 * float(benchmark.median())
    result["benchmark_like"] = (result["max_drawdown"] >= threshold).astype(float)

    one_pct = result[result["scenario"].str.startswith("cascade_20x_minus1_dt")]
    critical_frequency = math.nan
    if not one_pct.empty:
        grouped = one_pct.groupby("DeltaT", dropna=True)["max_drawdown"].mean().reset_index()
        grouped["benchmark_like_mean"] = grouped["max_drawdown"] >= threshold
        hits = grouped[grouped["benchmark_like_mean"]].sort_values("DeltaT")
        if not hits.empty:
            critical_frequency = float(1 / hits.iloc[0]["DeltaT"])
    result.loc[result["scenario"].str.startswith("cascade_20x_minus1_dt"), "critical_frequency"] = critical_frequency
    return result


def save_raw_results() -> pd.DataFrame:
    rows = []
    for scenario in scenario_grid():
        for seed in scenario.seeds:
            sim = run_scenario(seed, scenario)
            rows.append(summarize_run(seed, scenario, sim))
    df = add_benchmark_indicators(pd.DataFrame(rows))
    cols = ARTICLE_COLUMNS + [col for col in df.columns if col not in ARTICLE_COLUMNS]
    df = df[cols]
    df.to_csv(ROOT / "article_raw_results.csv", index=False, na_rep="NA")
    return df


def descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scenario, part in df.groupby("scenario", sort=False):
        rows.append(
            {
                "scenario": scenario,
                "n_runs": len(part),
                "mean_max_drawdown": part["max_drawdown"].mean(),
                "std_max_drawdown": part["max_drawdown"].std(ddof=1),
                "median_max_drawdown": part["max_drawdown"].median(),
                "q25_max_drawdown": part["max_drawdown"].quantile(0.25),
                "q75_max_drawdown": part["max_drawdown"].quantile(0.75),
                "mean_peak_failed_fraction": part["peak_failed_fraction"].mean(),
                "std_peak_failed_fraction": part["peak_failed_fraction"].std(ddof=1),
                "mean_final_failed_fraction": part["final_failed_fraction"].mean(),
                "std_final_failed_fraction": part["final_failed_fraction"].std(ddof=1),
                "mean_recovery_time": part["recovery_time"].mean(),
                "std_recovery_time": part["recovery_time"].std(ddof=1),
                "mean_spread_after": part["spread_after"].mean(),
                "mean_depth_after": part["depth_after"].mean(),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / "article_descriptive_statistics.csv", index=False, na_rep="NA")
    result.to_latex(ROOT / "article_descriptive_statistics.tex", index=False, float_format="%.4f", na_rep="NA")
    return result


def bootstrap_ci_diff(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return math.nan, math.nan
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    diffs = []
    for _ in range(BOOTSTRAP_REPS):
        sample_a = rng.choice(a, size=len(a), replace=True)
        sample_b = rng.choice(b, size=len(b), replace=True)
        diffs.append(float(np.mean(sample_a) - np.mean(sample_b)))
    return tuple(np.percentile(diffs, [2.5, 97.5]))


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return math.nan
    pooled_var = ((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2)
    if pooled_var <= 0:
        return 0.0 if np.isclose(np.mean(a), np.mean(b)) else math.nan
    return float((np.mean(a) - np.mean(b)) / math.sqrt(pooled_var))


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return math.nan
    greater = 0
    lower = 0
    for value_a in a:
        greater += int(np.sum(value_a > b))
        lower += int(np.sum(value_a < b))
    return float((greater - lower) / (len(a) * len(b)))


def interpretation(metric: str, group_1: str, group_2: str, p_value: float, diff: float) -> str:
    if not math.isfinite(p_value):
        return "Not tested: insufficient non-missing simulation-level observations."
    direction = "higher" if diff > 0 else "lower"
    if p_value < 0.05:
        return f"{group_1} has statistically significant {direction} {metric} than {group_2}."
    return "No statistically reliable difference is found at the 5 percent level."


def pairwise_test(df: pd.DataFrame, comparison: str, metric: str, group_1: str, group_2: str) -> dict:
    a = df.loc[df["scenario"] == group_1, metric].dropna().to_numpy(dtype=float)
    b = df.loc[df["scenario"] == group_2, metric].dropna().to_numpy(dtype=float)
    n_1 = len(a)
    n_2 = len(b)
    mean_1 = float(np.mean(a)) if n_1 else math.nan
    mean_2 = float(np.mean(b)) if n_2 else math.nan
    diff = mean_1 - mean_2 if math.isfinite(mean_1) and math.isfinite(mean_2) else math.nan
    ci_low, ci_high = bootstrap_ci_diff(a, b)
    if n_1 >= 2 and n_2 >= 2:
        welch = stats.ttest_ind(a, b, equal_var=False, nan_policy="omit")
        mw = stats.mannwhitneyu(a, b, alternative="two-sided")
        welch_t = float(welch.statistic)
        welch_p = float(welch.pvalue)
        u_stat = float(mw.statistic)
        u_p = float(mw.pvalue)
    else:
        welch_t = welch_p = u_stat = u_p = math.nan
    d = cohens_d(a, b)
    cd = cliffs_delta(a, b)
    return {
        "comparison": comparison,
        "metric": metric,
        "group_1": group_1,
        "group_2": group_2,
        "n_1": n_1,
        "n_2": n_2,
        "mean_1": mean_1,
        "mean_2": mean_2,
        "difference": diff,
        "bootstrap_ci_low": ci_low,
        "bootstrap_ci_high": ci_high,
        "welch_t": welch_t,
        "welch_p": welch_p,
        "mann_whitney_u": u_stat,
        "mann_whitney_p": u_p,
        "effect_size_name": "cohen_d",
        "effect_size_value": d,
        "cohens_d": d,
        "cliffs_delta": cd,
        "anova_f": math.nan,
        "anova_p": math.nan,
        "kruskal_h": math.nan,
        "kruskal_p": math.nan,
        "multi_group_effect_size_name": math.nan,
        "multi_group_effect_size_value": math.nan,
        "interpretation": interpretation(metric, group_1, group_2, welch_p, diff),
    }


def multi_group_test(df: pd.DataFrame, comparison: str, metric: str, scenarios: list[str]) -> dict:
    groups = [df.loc[df["scenario"] == scenario, metric].dropna().to_numpy(dtype=float) for scenario in scenarios]
    groups = [group for group in groups if len(group) >= 2]
    if len(groups) < 2:
        anova_f = anova_p = kruskal_h = kruskal_p = effect = math.nan
        interp = "Not tested: fewer than two groups with at least two observations."
    else:
        anova = stats.f_oneway(*groups)
        kruskal = stats.kruskal(*groups)
        anova_f = float(anova.statistic)
        anova_p = float(anova.pvalue)
        kruskal_h = float(kruskal.statistic)
        kruskal_p = float(kruskal.pvalue)
        all_values = np.concatenate(groups)
        grand_mean = float(np.mean(all_values))
        ss_between = sum(len(group) * (float(np.mean(group)) - grand_mean) ** 2 for group in groups)
        ss_total = float(np.sum((all_values - grand_mean) ** 2))
        effect = ss_between / ss_total if ss_total > 0 else math.nan
        interp = (
            "One-way ANOVA detects a statistically reliable group difference."
            if anova_p < 0.05
            else "No statistically reliable multi-group difference is found at the 5 percent level."
        )
    return {
        "comparison": comparison,
        "metric": metric,
        "group_1": ", ".join(scenarios),
        "group_2": "multi_group",
        "n_1": int(sum(len(group) for group in groups)),
        "n_2": math.nan,
        "mean_1": math.nan,
        "mean_2": math.nan,
        "difference": math.nan,
        "bootstrap_ci_low": math.nan,
        "bootstrap_ci_high": math.nan,
        "welch_t": math.nan,
        "welch_p": math.nan,
        "mann_whitney_u": math.nan,
        "mann_whitney_p": math.nan,
        "effect_size_name": "eta_squared",
        "effect_size_value": effect,
        "cohens_d": math.nan,
        "cliffs_delta": math.nan,
        "anova_f": anova_f,
        "anova_p": anova_p,
        "kruskal_h": kruskal_h,
        "kruskal_p": kruskal_p,
        "multi_group_effect_size_name": "eta_squared",
        "multi_group_effect_size_value": effect,
        "interpretation": interp,
    }


def unavailable_test(comparison: str, metric: str, reason: str) -> dict:
    return {
        "comparison": comparison,
        "metric": metric,
        "group_1": "NA",
        "group_2": "NA",
        "n_1": 0,
        "n_2": 0,
        "mean_1": math.nan,
        "mean_2": math.nan,
        "difference": math.nan,
        "bootstrap_ci_low": math.nan,
        "bootstrap_ci_high": math.nan,
        "welch_t": math.nan,
        "welch_p": math.nan,
        "mann_whitney_u": math.nan,
        "mann_whitney_p": math.nan,
        "effect_size_name": "not_applicable",
        "effect_size_value": math.nan,
        "cohens_d": math.nan,
        "cliffs_delta": math.nan,
        "anova_f": math.nan,
        "anova_p": math.nan,
        "kruskal_h": math.nan,
        "kruskal_p": math.nan,
        "multi_group_effect_size_name": math.nan,
        "multi_group_effect_size_value": math.nan,
        "interpretation": f"Not tested: {reason}",
    }


def statistical_tests(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["max_drawdown", "recovery_time", "spread_after", "depth_after", "rolling_volatility_peak"]
    rows = []
    for metric in metrics:
        rows.append(
            pairwise_test(
                df,
                "single -20% shock vs cascade 5 x -4%",
                metric,
                "single_price_minus20",
                "cascade_5x_minus4_dt10",
            )
        )
        for dt in (10, 20, 40):
            rows.append(
                pairwise_test(
                    df,
                    f"cascade DeltaT=5 vs DeltaT={dt}",
                    metric,
                    "cascade_5x_minus4_dt5",
                    f"cascade_5x_minus4_dt{dt}",
                )
            )
        rows.append(
            multi_group_test(
                df,
                "cascade 5 x -4% across DeltaT",
                metric,
                [f"cascade_5x_minus4_dt{dt}" for dt in (5, 10, 20, 40)],
            )
        )
        rows.append(
            multi_group_test(
                df,
                "cascade 20 x -1% across DeltaT",
                metric,
                [f"cascade_20x_minus1_dt{dt}" for dt in (5, 10, 20, 40)],
            )
        )
    missing_reason = "the repository contains no beta/R/theta contagion or agent-failure layer."
    rows.extend(
        [
            unavailable_test("beta < 0.6 vs beta >= 0.6", "peak_failed_fraction", missing_reason),
            unavailable_test("R=0 vs R=5", "peak_failed_fraction", missing_reason),
            unavailable_test("chartists vs fundamentalists failed fraction", "final_failed_fraction", missing_reason),
            unavailable_test("market makers vs chartists failed fraction", "final_failed_fraction", missing_reason),
        ]
    )
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / "article_statistical_tests.csv", index=False, na_rep="NA")
    result.to_latex(ROOT / "article_statistical_tests.tex", index=False, float_format="%.4f", na_rep="NA")
    return result


def ci_mean(values: pd.Series) -> tuple[float, float]:
    values = values.dropna().to_numpy(dtype=float)
    if len(values) < 2:
        return math.nan, math.nan
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = [float(np.mean(rng.choice(values, size=len(values), replace=True))) for _ in range(BOOTSTRAP_REPS)]
    return tuple(np.percentile(means, [2.5, 97.5]))


def robustness_checks(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base = df[df["scenario"] == "cascade_5x_minus4_dt10"]
    for window in RECOVERY_WINDOWS:
        metric = f"recovery_time_w{window}"
        low, high = ci_mean(base[metric])
        rows.append(
            {
                "check_name": "recovery_window_sensitivity",
                "parameter_changed": "recovery_consecutive_observations",
                "parameter_value": window,
                "scenario": "cascade_5x_minus4_dt10",
                "metric": "recovery_time",
                "mean": base[metric].mean(),
                "std": base[metric].std(ddof=1),
                "bootstrap_ci_low": low,
                "bootstrap_ci_high": high,
                "interpretation": "Computed by changing the consecutive-observation requirement while keeping the same raw price paths.",
            }
        )
    for scenario in [
        "robust_no_market_maker_cascade_5x_minus4_dt10",
        "robust_baseline_market_maker_cascade_5x_minus4_dt10",
        "robust_high_market_maker_cascade_5x_minus4_dt10",
    ]:
        part = df[df["scenario"] == scenario]
        for metric in ("max_drawdown", "recovery_time", "spread_after", "depth_after"):
            low, high = ci_mean(part[metric])
            rows.append(
                {
                    "check_name": "market_maker_share_sensitivity",
                    "parameter_changed": "n_mm",
                    "parameter_value": part["n_mm"].iloc[0] if not part.empty else math.nan,
                    "scenario": scenario,
                    "metric": metric,
                    "mean": part[metric].mean(),
                    "std": part[metric].std(ddof=1),
                    "bootstrap_ci_low": low,
                    "bootstrap_ci_high": high,
                    "interpretation": "Computed by rerunning the same cascade with a different number of MarketMaker agents.",
                }
            )
    rows.extend(
        [
            {
                "check_name": "theta_sensitivity",
                "parameter_changed": "theta",
                "parameter_value": "lower/baseline/higher",
                "scenario": "NA",
                "metric": "failed_fraction",
                "mean": math.nan,
                "std": math.nan,
                "bootstrap_ci_low": math.nan,
                "bootstrap_ci_high": math.nan,
                "interpretation": "Not implemented: the repository has no theta_i failure-threshold mechanism.",
            },
            {
                "check_name": "beta_R_sensitivity",
                "parameter_changed": "beta,R",
                "parameter_value": "grid",
                "scenario": "NA",
                "metric": "failed_fraction",
                "mean": math.nan,
                "std": math.nan,
                "bootstrap_ci_low": math.nan,
                "bootstrap_ci_high": math.nan,
                "interpretation": "Not implemented: the repository has no beta/R contagion network.",
            },
        ]
    )
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / "article_robustness_checks.csv", index=False, na_rep="NA")
    result.to_latex(ROOT / "article_robustness_checks.tex", index=False, float_format="%.4f", na_rep="NA")
    return result


def p_summary(tests: pd.DataFrame, comparison: str, metric: str) -> str:
    subset = tests[(tests["comparison"] == comparison) & (tests["metric"] == metric)]
    if subset.empty:
        return "not tested"
    row = subset.iloc[0]
    p = row.get("welch_p", math.nan)
    if pd.notna(p):
        return f"Welch p={p:.4f}, d={row.get('cohens_d', math.nan):.3f}"
    p = row.get("anova_p", math.nan)
    if pd.notna(p):
        return f"ANOVA p={p:.4f}, eta^2={row.get('multi_group_effect_size_value', math.nan):.3f}"
    return str(row.get("interpretation", "not tested"))


def summary_findings(desc: pd.DataFrame, tests: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "Hypothesis": "H1: Cascading shocks generate stronger systemic effects than a single shock with comparable total amplitude.",
            "Expected effect": "Cascade 5 x -4% differs from or exceeds the single -20% benchmark.",
            "Main metric": "max_drawdown",
            "Result": p_summary(tests, "single -20% shock vs cascade 5 x -4%", "max_drawdown"),
            "Statistical support": "See article_statistical_tests.csv",
            "Interpretation": "Supported only if the cascade row has larger mean drawdown and the confidence interval excludes zero.",
        },
        {
            "Hypothesis": "H2: Higher shock frequency increases drawdown, failure fraction, and recovery time.",
            "Expected effect": "DeltaT=5 has stronger effects than DeltaT=10/20/40.",
            "Main metric": "max_drawdown; recovery_time",
            "Result": p_summary(tests, "cascade DeltaT=5 vs DeltaT=40", "max_drawdown"),
            "Statistical support": "See pairwise DeltaT tests and multi-group ANOVA/Kruskal rows.",
            "Interpretation": "Failure-fraction part is not testable because no failure layer exists in code.",
        },
        {
            "Hypothesis": "H3: Contagion strength beta creates a threshold-like transition in failed fraction.",
            "Expected effect": "Higher beta increases peak/final failed fraction.",
            "Main metric": "peak_failed_fraction",
            "Result": "Not computed",
            "Statistical support": "None",
            "Interpretation": "The repository has no beta contagion parameter.",
        },
        {
            "Hypothesis": "H4: Larger interaction radius R amplifies the spread of failures.",
            "Expected effect": "R=5 exceeds R=0 in failed fraction.",
            "Main metric": "peak_failed_fraction",
            "Result": "Not computed",
            "Statistical support": "None",
            "Interpretation": "The repository has no grid/network radius R.",
        },
        {
            "Hypothesis": "H5: Agent types differ in vulnerability, with chartists more exposed to cascading dynamics.",
            "Expected effect": "Chartist failed fraction exceeds fundamentalist failed fraction.",
            "Main metric": "final_failed_fraction by agent_type",
            "Result": "Not computed",
            "Statistical support": "None",
            "Interpretation": "Agent failure/removal is not implemented; only equity, cash, assets, type and sentiment are logged.",
        },
    ]
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / "article_summary_findings.csv", index=False, na_rep="NA")
    result.to_latex(ROOT / "article_summary_findings.tex", index=False, escape=False, na_rep="NA")
    return result


def figure_quality_report() -> pd.DataFrame:
    requested = [
        "failures_by_agent_type.png",
        "final_failed_fraction_by_beta_R.png",
        "heatmap_benchmark_like.png",
        "heatmap_mean_max_drawdown.png",
        "heatmap_mean_peak_failed_fraction.png",
        "one_percent_metrics_vs_frequency.png",
        "price_volatility_shock_types.png",
        "price_vs_time_selected.png",
        "recovery_time_scenarios.png",
        "spread_depth_before_after.png",
        "critical_frequency_vs_amplitude.png",
        "failed_fraction_vs_time_selected.png",
    ]
    existing = sorted((ROOT / "hypothesis_outputs" / "figures").glob("*.png"))
    rows = []
    source_traits = {
        "h1_depth_recovery.png": ("yes", "yes", "no", "no", "appendix"),
        "h1_spread_recovery.png": ("yes", "yes", "no", "no", "appendix"),
        "h2_depth_boxplot.png": ("yes", "yes", "no", "no", "appendix"),
        "h3_depth_recovery.png": ("yes", "no", "no", "no", "main_or_appendix"),
        "h3_spread_recovery.png": ("yes", "no", "no", "no", "main_or_appendix"),
        "h4_price_recovery.png": ("yes", "no", "no", "no", "appendix"),
        "h4_stressed_share.png": ("yes", "no", "no", "no", "appendix"),
        "h5_clock_vs_event_scatter.png": ("yes", "yes", "no", "no", "appendix"),
        "h5_dispersion_boxplot.png": ("yes", "no", "no", "no", "appendix"),
    }
    for path in existing:
        image = Image.open(path)
        dpi = image.info.get("dpi", (math.nan, math.nan))[0]
        axis, legend, colorbar, errorbars, placement = source_traits.get(path.name, ("unclear", "unclear", "no", "no", "appendix"))
        rows.append(
            {
                "filename": path.name,
                "resolution": f"{image.size[0]}x{image.size[1]}",
                "dpi": dpi,
                "axis_labels_present": axis,
                "legend_present": legend,
                "colorbar_present": colorbar,
                "error_bars_or_ci_present": errorbars,
                "suitable_for_article": "yes_with_improvements",
                "recommended_improvements": "Export at 300 dpi, use article terminology, and add uncertainty bands/error bars from raw repeated simulations where relevant.",
                "recommended_placement": placement,
            }
        )
    for filename in requested:
        if not (ROOT / filename).exists() and not (ROOT / "hypothesis_outputs" / "figures" / filename).exists():
            rows.append(
                {
                    "filename": filename,
                    "resolution": "NA",
                    "dpi": math.nan,
                    "axis_labels_present": "NA",
                    "legend_present": "NA",
                    "colorbar_present": "NA",
                    "error_bars_or_ci_present": "NA",
                    "suitable_for_article": "no_missing",
                    "recommended_improvements": "Requested figure is not present in the repository; generate it from article_raw_results.csv after finalizing scenario definitions.",
                    "recommended_placement": "not_available",
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / "figure_quality_report.csv", index=False, na_rep="NA")
    return result


def write_paper_fragments(desc: pd.DataFrame, tests: pd.DataFrame) -> None:
    single = desc[desc["scenario"] == "single_price_minus20"].iloc[0]
    cascade = desc[desc["scenario"] == "cascade_5x_minus4_dt10"].iloc[0]
    text = f"""# Paper-ready text fragments

## English

### Model description
The model is an order-driven agent-based market with one risky asset and a two-sided limit order book. The `ExchangeAgent` stores bid and ask orders, matches aggressive limit orders and market orders against the opposite side of the book, and defines the market price as the midpoint between the best bid and best ask. Heterogeneous traders include random traders, fundamentalists, chartists, universalists, and market makers. The original code records prices, bid-ask spreads, order-book order counts, dividends, agent equity, cash, assets, type, and sentiment.

### Shock implementation
The original repository implements absolute market price shocks, liquidity shocks, fundamental dividend shocks, information shocks, transaction-cost shocks, and market-maker entry/exit events. Percentage cascade shocks are not implemented in the original model. For the article tables, `article_analysis.py` implements a transparent relative book-price cascade: at the first shock date, it stores the market midpoint and applies K additive shifts equal to `amplitude * first_shock_price`, preserving the total additive amplitude such as 5 x -4% = -20%.

### Experimental design
The article scenarios use 30 seeds per main scenario, a shock onset at t=100, a 40-iteration pre-shock baseline, and recovery windows requiring 3, 5, or 10 consecutive observations inside the baseline band. The main comparison is a single -20% price-book shock versus five -4% shocks with DeltaT=10. Additional scenarios vary DeltaT over 5, 10, 20, and 40 for 5 x -4% and 20 x -1% cascades.

### Statistical analysis
Pairwise comparisons use Welch t-tests, Mann-Whitney U tests, Cohen's d, Cliff's delta, and bootstrap 95% confidence intervals for mean differences. Multi-group DeltaT comparisons use one-way ANOVA and Kruskal-Wallis tests. Tests involving beta, R, theta, and failed fractions are not computed because the repository does not implement a contagion or failure layer.

### Results
For the generated article runs, mean max drawdown is {single["mean_max_drawdown"]:.4f} in the single -20% scenario and {cascade["mean_max_drawdown"]:.4f} in the 5 x -4%, DeltaT=10 scenario. Mean recovery time is {single["mean_recovery_time"]:.4f} and {cascade["mean_recovery_time"]:.4f}, respectively, using the baseline five-consecutive-observation criterion. Exact p-values, confidence intervals, and effect sizes are reported in `article_statistical_tests.csv`.

### Robustness checks
Robustness checks vary the recovery-window requirement over 3, 5, and 10 observations and rerun the 5 x -4%, DeltaT=10 cascade with 0, 1, and 3 market makers. Theta and beta/R robustness checks are reported as not implemented, because the corresponding mechanisms are absent from the repository.

### Limitations
The repository does not contain a grid/network contagion layer, failure thresholds, liquidation/removal of failed agents, or the requested beta/R/theta experiments. Order-book depth is measured as the number of resting orders, not total displayed quantity by price level. Percentage cascade shocks in the article tables are implemented in a new reproducibility script rather than in the original event module.

## Russian

### Описание модели
Модель является order-driven агентной моделью рынка с одним рискованным активом и двусторонней книгой лимитных заявок. `ExchangeAgent` хранит bid- и ask-заявки, исполняет агрессивные лимитные и рыночные заявки против противоположной стороны книги и определяет цену как midpoint между лучшим bid и лучшим ask. В модели есть случайные трейдеры, фундаменталисты, чартисты, универсалисты и маркетмейкеры. Исходный код записывает цены, bid-ask spread, число заявок в книге, дивиденды, equity, cash, assets, типы агентов и настроение чартистов.

### Реализация шоков
В исходном репозитории реализованы абсолютные ценовые шоки, шоки ликвидности, фундаментальные дивидендные шоки, информационные шоки, шоки транзакционных издержек, а также вход и выход маркетмейкера. Процентные каскадные шоки в исходной модели отсутствуют. Для таблиц статьи `article_analysis.py` задаёт воспроизводимую надстройку: в момент первого шока фиксируется midpoint, после чего каждое событие сдвигает книгу на `amplitude * first_shock_price`, поэтому суммарная амплитуда 5 x -4% сохраняется как -20%.

### Дизайн экспериментов
В основных сценариях используется 30 seed-прогонов, момент начала шока t=100, предшоковое окно 40 итераций и критерии восстановления на 3, 5 и 10 последовательных наблюдениях внутри базового диапазона. Основное сравнение: один шок -20% против пяти шоков по -4% с DeltaT=10. Также варьируется DeltaT = 5, 10, 20, 40 для каскадов 5 x -4% и 20 x -1%.

### Статистический анализ
Для парных сравнений используются Welch t-test, Mann-Whitney U test, Cohen's d, Cliff's delta и bootstrap 95% confidence intervals для разности средних. Для многоуровневого сравнения DeltaT используются one-way ANOVA и Kruskal-Wallis. Тесты по beta, R, theta и failed fractions не вычисляются, потому что в репозитории нет слоя contagion/failure.

### Результаты
В сгенерированных прогонах средний max drawdown равен {single["mean_max_drawdown"]:.4f} для одиночного шока -20% и {cascade["mean_max_drawdown"]:.4f} для каскада 5 x -4%, DeltaT=10. Среднее recovery time равно {single["mean_recovery_time"]:.4f} и {cascade["mean_recovery_time"]:.4f} соответственно при базовом критерии из пяти последовательных наблюдений. Точные p-values, confidence intervals и effect sizes находятся в `article_statistical_tests.csv`.

### Robustness checks
Проверки устойчивости варьируют recovery window = 3, 5, 10 и число маркетмейкеров 0, 1, 3 для каскада 5 x -4%, DeltaT=10. Проверки по theta и beta/R зафиксированы как невыполнимые на текущем коде, потому что соответствующие механизмы отсутствуют.

### Ограничения
В репозитории нет сетевого слоя заражения, индивидуальных порогов отказа, ликвидации или удаления failed agents, а также экспериментов beta/R/theta. Глубина книги измеряется как число resting orders, а не как суммарный объём по уровням цены. Процентные каскадные шоки для таблиц статьи реализованы в новом воспроизводимом скрипте, а не в исходном модуле событий.
"""
    (ROOT / "article_paper_text_fragments.md").write_text(text, encoding="utf-8")


def write_readme(desc: pd.DataFrame, tests: pd.DataFrame, robustness: pd.DataFrame, summary: pd.DataFrame) -> None:
    single = desc[desc["scenario"] == "single_price_minus20"].iloc[0]
    cascade = desc[desc["scenario"] == "cascade_5x_minus4_dt10"].iloc[0]
    readme = f"""# README_for_ChatGPT

## 1. Short Model Summary

The repository implements an order-driven agent-based financial market with a limit order book. `ExchangeAgent` stores bid and ask `OrderList` objects, matches limit and market orders, computes the midpoint price, stores dividends, and applies transaction costs. Traders are `Random`, `Fundamentalist`, `Chartist`, `Universalist`, and `MarketMaker` agents.

## 2. Exact Baseline Parameters

| Parameter | Value | Code location |
|---|---:|---|
| Simulation horizon for original hypothesis analysis | 250 | `hypothesis_analysis.py`, `SIM_ITERS` |
| Shock time | 100 | `hypothesis_analysis.py`, `SHOCK_IT`; `article_analysis.py`, `SHOCK_IT` |
| Pre-shock baseline window | 40 | `hypothesis_analysis.py`, `PRE_WINDOW`; `article_analysis.py`, `PRE_WINDOW` |
| Baseline recovery criterion | 5 consecutive observations | `RECOVERY_CONSECUTIVE` / `BASE_RECOVERY_WINDOW` |
| Initial book price | 100 | `ExchangeAgent.__init__`; `article_analysis.py`, `BOOK_PRICE` |
| Initial book std | 25 | `ExchangeAgent.__init__`; `article_analysis.py`, `BOOK_STD` |
| Initial book volume | 1000 orders | `ExchangeAgent.__init__`; `article_analysis.py`, `BOOK_VOLUME` |
| Risk-free rate | 0.0005 | `ExchangeAgent.__init__`; `article_analysis.py`, `RISK_FREE` |
| Transaction cost | 0 | `ExchangeAgent.__init__`; `article_analysis.py`, `TRANSACTION_COST` |
| Initial cash per trader | 1000 | `hypothesis_analysis.py`, `BASE_CASH`; `article_analysis.py`, `BASE_CASH` |
| Baseline agent composition for article runs | 2 Random, 2 Fundamentalist, 2 Chartist, 2 Universalist, 1 MarketMaker | `article_analysis.py`, `BASE_COMPOSITION` |
| Main seeds | 0..29 | `article_analysis.py`, `MAIN_SEEDS` |
| Bootstrap repetitions | {BOOTSTRAP_REPS} | `article_analysis.py`, `BOOTSTRAP_REPS` |

## 3. Exact Shock Scenarios

The original repository has absolute `MarketPriceShock`, `LiquidityShock`, `FundamentalPriceShock`, `InformationShock`, `TransactionCost`, `MarketMakerIn`, and `MarketMakerOut`. Percentage cascades are implemented in `article_analysis.py` as a reproducible extension.

| Scenario | K | DeltaT | Per-shock amplitude | Total additive amplitude |
|---|---:|---:|---:|---:|
| single_price_minus20 | 1 | NA | -20% | -20% |
| cascade_5x_minus4_dt5/10/20/40 | 5 | 5, 10, 20, 40 | -4% | -20% |
| cascade_20x_minus1_dt5/10/20/40 | 20 | 5, 10, 20, 40 | -1% | -20% |
| market-maker robustness cascade | 5 | 10 | -4% | -20% |

## 4. Exact Recovery Criterion

Baseline is the mean and standard deviation over iterations 60..99. The tolerance band is:

```text
tolerance = max(baseline_std, 0.05 * abs(baseline_mean), 1e-9)
```

Recovery occurs at the first post-final-shock index where the price stays inside `[baseline_mean - tolerance, baseline_mean + tolerance]` for the required number of consecutive observations. The reported `recovery_time` is measured from the first shock at t=100; `recovery_time_after_last` is also included in `article_raw_results.csv`.

## 5. Main Numerical Findings

| Scenario | n | mean max drawdown | mean recovery time | mean spread after | mean depth after |
|---|---:|---:|---:|---:|---:|
| single_price_minus20 | {int(single["n_runs"])} | {single["mean_max_drawdown"]:.4f} | {single["mean_recovery_time"]:.4f} | {single["mean_spread_after"]:.4f} | {single["mean_depth_after"]:.2f} |
| cascade_5x_minus4_dt10 | {int(cascade["n_runs"])} | {cascade["mean_max_drawdown"]:.4f} | {cascade["mean_recovery_time"]:.4f} | {cascade["mean_spread_after"]:.4f} | {cascade["mean_depth_after"]:.2f} |

Use `article_statistical_tests.csv` for p-values and confidence intervals. Do not report beta/R/theta or failed-fraction results as empirical findings; those mechanisms are absent.

## 6. Tables and Figures for the Article

Insert these generated tables: `article_descriptive_statistics.tex`, `article_statistical_tests.tex`, `article_robustness_checks.tex`, and `article_summary_findings.tex`.

Existing figures in `hypothesis_outputs/figures` are usable mainly for appendix/supplement after improving export quality and adding uncertainty. The requested failure/beta/R figures are not present; see `figure_quality_report.csv`.

## 7. Caveats and Missing Information

- No grid/network contagion layer is implemented.
- No beta, R, theta, individual failure threshold, liquidation, or failed-agent removal mechanism is implemented.
- Failed-fraction columns are intentionally `NA`.
- Original `MarketPriceShock` is absolute, not percentage-based.
- The article percentage-cascade scenarios are generated by `article_analysis.py`, not by an original event class.
- Order-book depth is logged as number of resting orders, not total quantity by price level.
"""
    (ROOT / "README_for_ChatGPT.md").write_text(readme, encoding="utf-8")


def main() -> None:
    raw = save_raw_results()
    desc = descriptive_statistics(raw)
    tests = statistical_tests(raw)
    robustness = robustness_checks(raw)
    summary = summary_findings(desc, tests)
    figure_quality_report()
    write_paper_fragments(desc, tests)
    write_readme(desc, tests, robustness, summary)


if __name__ == "__main__":
    main()
