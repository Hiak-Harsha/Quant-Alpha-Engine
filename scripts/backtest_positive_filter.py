"""Exact statutory-cost backtest of the broad `All Pred > 0` long-only filter across OOF & Holdout."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from quant_alpha.backtest.metrics import compute_strategy_metrics
from quant_alpha.config import ARTIFACTS_DIR, HORIZON_CONFIGS, PROJECT_ROOT, EngineSettings
from quant_alpha.paper.costs import DEFAULT_FEE_SCHEDULE, estimate_one_way_cost_rate


def _simulate_weights(
    df: pd.DataFrame,
    weights_wide: pd.DataFrame,
    rets_wide: pd.DataFrame,
    slippage_bps: float,
    rebalance_band: float = 0.0,
) -> tuple[pd.Series, pd.Series]:
    w_norm = weights_wide.copy().ffill().fillna(0.0)
    # Normalize each row so total long exposure <= 1.0
    row_sum = w_norm.sum(axis=1)
    scale = np.where(row_sum > 1.0, 1.0 / np.maximum(row_sum, 1e-12), 1.0)
    w_norm = w_norm.mul(scale, axis=0)

    if rebalance_band > 0.0:
        w_vals = w_norm.to_numpy(copy=True)
        for i in range(1, len(w_vals)):
            prev_row = w_vals[i - 1]
            curr_row = w_vals[i]
            small_delta = (np.abs(curr_row - prev_row) < rebalance_band) & (curr_row != 0.0)
            w_vals[i] = np.where(small_delta, prev_row, curr_row)
        w_norm = pd.DataFrame(w_vals, index=w_norm.index, columns=w_norm.columns)

    # Shift weights by 1 bar: decision at t-1 close earns return at t
    w_prev = w_norm.shift(1).fillna(0.0)
    gross_ret = (w_prev * rets_wide).sum(axis=1)
    delta_w = w_norm - w_prev
    turnover = delta_w.abs().sum(axis=1)

    slippage_rate = slippage_bps / 10000.0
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
    return gross_ret - trade_costs, turnover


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
    bh_ret = rets_wide.mean(axis=1)
    bh_turn = pd.Series(0.0, index=bh_ret.index)

    # Raw positive prediction signal (1.0 when pred_vol_ensemble > 0 else 0.0)
    df["pos_sig"] = (df["pred_vol_ensemble"].fillna(0.0) > 0.0).astype(float)
    df["pos_tranche"] = (
        df.groupby("ticker")["pos_sig"]
        .transform(lambda s: s.rolling(hcfg.forecast_horizon, min_periods=1).mean())
    )
    inv_vol = 1.0 / df["est_ann_vol"].fillna(0.25).clip(lower=0.05)
    df["pos_invvol_tranche"] = (
        (df["pos_sig"] * inv_vol)
        .groupby(df["ticker"])
        .transform(lambda s: s.rolling(hcfg.forecast_horizon, min_periods=1).mean())
    )

    sig_ew_raw = df.pivot_table(index="Timestamp", columns="ticker", values="pos_tranche", aggfunc="last").sort_index()
    sig_ew_raw = sig_ew_raw.reindex(index=rets_wide.index, columns=rets_wide.columns)
    n_assets = max(1, sig_ew_raw.shape[1])
    sig_cash = sig_ew_raw.fillna(0.0) / float(n_assets)
    sig_ew = sig_ew_raw.div(sig_ew_raw.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
    sig_cap10 = sig_ew.clip(upper=0.10)

    sig_iv_raw = df.pivot_table(index="Timestamp", columns="ticker", values="pos_invvol_tranche", aggfunc="last").sort_index()
    sig_iv_raw = sig_iv_raw.reindex(index=rets_wide.index, columns=rets_wide.columns)
    sig_iv = sig_iv_raw.div(sig_iv_raw.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0).clip(upper=0.10)

    strategies = [
        ("Buy & Hold (EW)", bh_ret, bh_turn, True),
        (
            "All Pred > 0 (1/N Cash-Gated)",
            *_simulate_weights(df, sig_cash, rets_wide, hcfg.slippage_bps, rebalance_band=0.0),
            False,
        ),
        (
            "All Pred > 0 (1/N Cash + 2.5% Band)",
            *_simulate_weights(df, sig_cash, rets_wide, hcfg.slippage_bps, rebalance_band=0.025),
            False,
        ),
        (
            "All Pred > 0 (10% Cap, Statutory)",
            *_simulate_weights(df, sig_cap10, rets_wide, hcfg.slippage_bps, rebalance_band=0.0),
            False,
        ),
        (
            "All Pred > 0 (InvVol 10% Cap)",
            *_simulate_weights(df, sig_iv, rets_wide, hcfg.slippage_bps, rebalance_band=0.0),
            False,
        ),
    ]

    # Also test a stricter positive threshold (pred > +0.05 vol-norm, 10% cap)
    df["pos_hi"] = (df["pred_vol_ensemble"].fillna(0.0) > 0.05).astype(float)
    df["pos_hi_tranche"] = (
        df.groupby("ticker")["pos_hi"]
        .transform(lambda s: s.rolling(hcfg.forecast_horizon, min_periods=1).mean())
    )
    sig_hi_raw = df.pivot_table(index="Timestamp", columns="ticker", values="pos_hi_tranche", aggfunc="last").sort_index()
    sig_hi_raw = sig_hi_raw.reindex(index=rets_wide.index, columns=rets_wide.columns)
    sig_hi = sig_hi_raw.div(sig_hi_raw.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0).clip(upper=0.10)
    strategies.append(
        (
            "Pred > +0.05σ (10% Cap)",
            *_simulate_weights(df, sig_hi, rets_wide, hcfg.slippage_bps, rebalance_band=0.0),
            False,
        )
    )

    out_rows: List[Dict] = []
    for label, net_ret, turn, is_bench in strategies:
        m = compute_strategy_metrics(
            net_ret,
            turn,
            bars_per_year=hcfg.bars_per_year,
            bootstrap_samples=settings.bootstrap_samples,
            bootstrap_block_len=settings.bootstrap_block_len,
            random_state=settings.random_state,
            benchmark_returns=None if is_bench else bh_ret,
            n_trials=5,
            is_benchmark=is_bench,
            pass_gate=settings.pass_gate,
        )
        out_rows.append(
            {
                "horizon": horizon,
                "split": split_name,
                "rows": len(df),
                "bars": len(rets_wide),
                "strategy": label,
                "total_return_pct": m.get("total_return_pct"),
                "cagr_pct": m.get("cagr_pct"),
                "sharpe": m.get("sharpe"),
                "max_drawdown_pct": m.get("max_drawdown_pct"),
                "ann_turnover": m.get("ann_turnover"),
                "alpha_ann_pct": m.get("alpha_ann_pct"),
                "hac_t_stat": m.get("hac_t_stat"),
                "dsr_prob": m.get("dsr_prob"),
                "gate_passed": m.get("gate_passed"),
                "edge_verdict": m.get("edge_verdict"),
            }
        )
    return out_rows


def main() -> None:
    settings = EngineSettings()
    all_rows: List[Dict] = []
    for horizon in ("next_day", "swing"):
        all_rows.extend(evaluate_split(horizon, "OOF", "oof_predictions.parquet", settings))
        all_rows.extend(evaluate_split(horizon, "Holdout", "holdout_predictions.parquet", settings))

    res = pd.DataFrame(all_rows)
    reports_dir = Path(PROJECT_ROOT) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "all_pred_positive_statutory_backtest.csv"
    md_path = reports_dir / "all_pred_positive_statutory_backtest.md"
    res.to_csv(csv_path, index=False)

    lines = [
        "# Statutory-Cost Backtest: `All Pred > 0` Long-Only Filter",
        "",
        "Uses exact `DEFAULT_FEE_SCHEDULE` (STT, stamp duty, NSE txn, SEBI, GST, DP charge) + horizon slippage bps and staggered H-bar tranche holding.",
        "",
        "| Horizon | Split | Rows | Strategy | Total Ret % | CAGR % | Sharpe | Max DD % | Ann Turn x | Alpha %/yr | HAC t | DSR | Gate |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in all_rows:
        lines.append(
            f"| {r['horizon']} | {r['split']} | {r['rows']:,} | {r['strategy']} | "
            f"{r['total_return_pct']:+.2f}% | {r['cagr_pct']:+.2f}% | {r['sharpe']:.3f} | "
            f"{r['max_drawdown_pct']:.2f}% | {r['ann_turnover']:.1f}x | "
            f"{r['alpha_ann_pct']:+.2f}% | {r['hac_t_stat']:+.2f} | {r['dsr_prob']:.3f} | "
            f"{'PASS' if r['gate_passed'] else 'NO'} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
