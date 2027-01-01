"""Low-turnover, cost-aware statutory backtest across OOF & Holdout (next_day, swing, longterm)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from quant_alpha.backtest.metrics import compute_strategy_metrics
from quant_alpha.config import ARTIFACTS_DIR, HORIZON_CONFIGS, PROJECT_ROOT, EngineSettings
from quant_alpha.paper.costs import DEFAULT_FEE_SCHEDULE, estimate_one_way_cost_rate


def _rebalance_every_k(weights_wide: pd.DataFrame, step: int) -> pd.DataFrame:
    """Only allow target weight updates every `step` trading bars; hold positions in between."""
    if step <= 1 or weights_wide.empty:
        return weights_wide
    w = weights_wide.copy()
    mask = np.zeros(len(w), dtype=bool)
    mask[::step] = True
    w.loc[~mask, :] = np.nan
    return w.ffill().fillna(0.0)


def _rank_hysteresis_weights(
    score_wide: pd.DataFrame,
    rebal_step: int = 21,
    buy_pct: float = 0.25,
    hold_pct: float = 0.50,
    max_weight: float = 0.10,
) -> pd.DataFrame:
    """Classic institutional buffer rule: enter top `buy_pct`, exit only below top `hold_pct`."""
    idx = score_wide.index
    cols = score_wide.columns
    arr = score_wide.to_numpy(dtype=float)
    n_rows, n_cols = arr.shape
    out = np.zeros((n_rows, n_cols), dtype=float)
    held = np.zeros(n_cols, dtype=bool)

    for i in range(n_rows):
        if i % rebal_step == 0:
            row = arr[i]
            valid = np.isfinite(row)
            if valid.sum() >= 3:
                pct = np.full(n_cols, -1.0)
                ranks = pd.Series(row[valid]).rank(pct=True, method="average").to_numpy()
                pct[valid] = ranks
                new_held = (pct >= (1.0 - buy_pct)) | (held & (pct >= (1.0 - hold_pct)))
                held = new_held & valid
            else:
                held = np.zeros(n_cols, dtype=bool)
        if held.any():
            w = np.where(held, 1.0 / float(held.sum()), 0.0)
            out[i] = np.minimum(w, max_weight)
    return pd.DataFrame(out, index=idx, columns=cols)


def _simulate_exact_costs(
    weights_wide: pd.DataFrame,
    rets_wide: pd.DataFrame,
    slippage_bps: float,
    flat_one_way_rate: Optional[float] = None,
) -> tuple[pd.Series, pd.Series, float]:
    w_norm = weights_wide.copy().reindex(index=rets_wide.index, columns=rets_wide.columns).fillna(0.0)
    row_sum = w_norm.sum(axis=1)
    scale = np.where(row_sum > 1.0, 1.0 / np.maximum(row_sum, 1e-12), 1.0)
    w_norm = w_norm.mul(scale, axis=0)
    avg_gross_exp = float(w_norm.sum(axis=1).mean() * 100.0)

    # Shift weights by 1 bar: decision at t-1 close earns return at t
    w_prev = w_norm.shift(1).fillna(0.0)
    gross_ret = (w_prev * rets_wide).sum(axis=1)
    delta_w = w_norm - w_prev
    turnover = delta_w.abs().sum(axis=1)

    slippage_rate = slippage_bps / 10000.0
    if flat_one_way_rate is not None:
        buy_rates = np.full(w_norm.shape[1], flat_one_way_rate, dtype=float)
        sell_rates = np.full(w_norm.shape[1], flat_one_way_rate, dtype=float)
    else:
        buy_rates = np.array(
            [
                estimate_one_way_cost_rate(str(t), side="BUY", schedule=DEFAULT_FEE_SCHEDULE) + slippage_rate
                for t in w_norm.columns
            ],
            dtype=float,
        )
        sell_rates = np.array(
            [
                estimate_one_way_cost_rate(str(t), side="SELL", schedule=DEFAULT_FEE_SCHEDULE) + slippage_rate
                for t in w_norm.columns
            ],
            dtype=float,
        )
    trade_costs = (delta_w.clip(lower=0.0) * buy_rates + (-delta_w).clip(lower=0.0) * sell_rates).sum(axis=1)
    return gross_ret - trade_costs, turnover, round(avg_gross_exp, 1)


def evaluate_split(horizon: str, split_name: str, file_name: str, settings: EngineSettings) -> List[Dict]:
    path = ARTIFACTS_DIR / horizon / file_name
    if not path.exists():
        return []

    hcfg = HORIZON_CONFIGS[horizon]
    df = pd.read_parquet(path)
    if df.empty or "pred_vol_ensemble" not in df.columns:
        return []

    df = df.copy()
    df["bar_ret_1"] = df["bar_ret_1"].fillna(0.0).clip(-0.35, 0.35)
    df = df.sort_values(["ticker", "Timestamp"])

    rets_wide = (
        df.pivot_table(index="Timestamp", columns="ticker", values="bar_ret_1", aggfunc="last")
        .sort_index()
        .fillna(0.0)
    )
    score_wide = (
        df.pivot_table(index="Timestamp", columns="ticker", values="pred_vol_ensemble", aggfunc="last")
        .sort_index()
        .reindex(index=rets_wide.index, columns=rets_wide.columns)
    )
    score_ema21 = score_wide.ewm(span=21, min_periods=5).mean()
    n_assets = max(1, score_wide.shape[1])

    pos_cash_daily = (score_wide > 0.0).astype(float) / float(n_assets)
    pos_ema_cash = (score_ema21 > 0.0).astype(float) / float(n_assets)

    # Top-20% long-only (equal weight, capped at 10%)
    ranks_raw = score_wide.rank(axis=1, pct=True)
    ranks_ema = score_ema21.rank(axis=1, pct=True)
    top20_raw = (ranks_raw >= 0.80).astype(float)
    top20_raw = top20_raw.div(top20_raw.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0).clip(upper=0.10)
    top20_ema = (ranks_ema >= 0.80).astype(float)
    top20_ema = top20_ema.div(top20_ema.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0).clip(upper=0.10)

    hyst_mo_raw = _rank_hysteresis_weights(score_wide, rebal_step=21, buy_pct=0.25, hold_pct=0.50, max_weight=0.10)
    hyst_mo_ema = _rank_hysteresis_weights(score_ema21, rebal_step=21, buy_pct=0.25, hold_pct=0.50, max_weight=0.10)

    bh_ret = rets_wide.mean(axis=1)
    bh_turn = pd.Series(0.0, index=bh_ret.index)

    candidates = [
        ("Buy & Hold (EW)", bh_ret, bh_turn, 100.0, True),
        (
            "All Pred>0 (Weekly 1/N Cash)",
            *_simulate_exact_costs(_rebalance_every_k(pos_cash_daily, 5), rets_wide, hcfg.slippage_bps),
            False,
        ),
        (
            "All Pred>0 (Bi-Weekly 1/N Cash)",
            *_simulate_exact_costs(_rebalance_every_k(pos_cash_daily, 10), rets_wide, hcfg.slippage_bps),
            False,
        ),
        (
            "All Pred>0 (Monthly 1/N Cash)",
            *_simulate_exact_costs(_rebalance_every_k(pos_cash_daily, 21), rets_wide, hcfg.slippage_bps),
            False,
        ),
        (
            "EMA21 Pred>0 (Monthly 1/N Cash)",
            *_simulate_exact_costs(_rebalance_every_k(pos_ema_cash, 21), rets_wide, hcfg.slippage_bps),
            False,
        ),
        (
            "Top-20% Raw (Monthly 10% Cap)",
            *_simulate_exact_costs(_rebalance_every_k(top20_raw, 21), rets_wide, hcfg.slippage_bps),
            False,
        ),
        (
            "Top-20% EMA21 (Monthly 10% Cap)",
            *_simulate_exact_costs(_rebalance_every_k(top20_ema, 21), rets_wide, hcfg.slippage_bps),
            False,
        ),
        (
            "Hysteresis 25/50 Raw (Monthly)",
            *_simulate_exact_costs(hyst_mo_raw, rets_wide, hcfg.slippage_bps),
            False,
        ),
        (
            "Hysteresis 25/50 EMA21 (Monthly)",
            *_simulate_exact_costs(hyst_mo_ema, rets_wide, hcfg.slippage_bps),
            False,
        ),
        (
            "Hysteresis 25/50 EMA21 (5bps Proxy)",
            *_simulate_exact_costs(hyst_mo_ema, rets_wide, hcfg.slippage_bps, flat_one_way_rate=0.0005),
            False,
        ),
    ]

    rows: List[Dict] = []
    for label, net_ret, turn, avg_exp, is_bench in candidates:
        m = compute_strategy_metrics(
            net_ret,
            turn,
            bars_per_year=hcfg.bars_per_year,
            bootstrap_samples=settings.bootstrap_samples,
            bootstrap_block_len=settings.bootstrap_block_len,
            random_state=settings.random_state,
            benchmark_returns=None if is_bench else bh_ret,
            n_trials=len(candidates) - 1,
            is_benchmark=is_bench,
            pass_gate=settings.pass_gate,
        )
        rows.append(
            {
                "horizon": horizon,
                "split": split_name,
                "rows": len(df),
                "strategy": label,
                "avg_exp_pct": avg_exp,
                "total_return_pct": m.get("total_return_pct"),
                "cagr_pct": m.get("cagr_pct"),
                "sharpe": m.get("sharpe"),
                "max_drawdown_pct": m.get("max_drawdown_pct"),
                "ann_turnover": m.get("ann_turnover"),
                "alpha_ann_pct": m.get("alpha_ann_pct"),
                "hac_t_stat": m.get("hac_t_stat"),
                "dsr_prob": m.get("dsr_prob"),
                "gate_passed": m.get("gate_passed"),
            }
        )
    return rows


def main() -> None:
    settings = EngineSettings()
    all_rows: List[Dict] = []
    for horizon in ("next_day", "swing", "longterm"):
        all_rows.extend(evaluate_split(horizon, "OOF", "oof_predictions.parquet", settings))
        all_rows.extend(evaluate_split(horizon, "Holdout", "holdout_predictions.parquet", settings))

    res = pd.DataFrame(all_rows)
    reports_dir = Path(PROJECT_ROOT) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(reports_dir / "low_turnover_statutory_backtest.csv", index=False)

    lines = [
        "# Low-Turnover, Cost-Aware Statutory Backtest",
        "",
        "Compares weekly/bi-weekly/monthly rebalancing, EMA-21 signal smoothing, and institutional 25%/50% rank-hysteresis buffers under exact Indian statutory delivery costs (`DEFAULT_FEE_SCHEDULE` + slippage) vs. a `5 bps` low-cost ETF/futures proxy.",
        "",
        "| Horizon | Split | Strategy | Exp % | Total Ret % | CAGR % | Sharpe | Max DD % | Turn x/yr | Alpha %/yr | HAC t | DSR | Gate |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in all_rows:
        lines.append(
            f"| {r['horizon']} | {r['split']} | {r['strategy']} | {r['avg_exp_pct']:.0f}% | "
            f"{r['total_return_pct']:+.2f}% | {r['cagr_pct']:+.2f}% | {r['sharpe']:.3f} | "
            f"{r['max_drawdown_pct']:.2f}% | {r['ann_turnover']:.1f}x | "
            f"{r['alpha_ann_pct']:+.2f}% | {r['hac_t_stat']:+.2f} | {r['dsr_prob']:.3f} | "
            f"{'PASS' if r['gate_passed'] else 'NO'} |"
        )
    md_path = reports_dir / "low_turnover_statutory_backtest.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
