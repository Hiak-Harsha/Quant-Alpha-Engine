"""Multimodal Capstone Ablation Study runner for Quant Alpha Engine.

Evaluates progressive modality groups on the exact same PurgedWalkForwardSplit
and untouched final chronological holdout:
  - A0: Prices + Technical Indicators Only
  - A1: A0 + Macroeconomic Variables
  - A2: A1 + Financial News Sentiment (lagged)
  - A3: A2 + ESG Factors (publication-lagged)
  - A4: Full Integrated Multimodal Panel

Outputs:
  - reports/capstone_ablation_{horizon}.csv
  - reports/capstone_ablation_{horizon}.md
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

import pandas as pd

from quant_alpha.backtest.engine import run_backtest_comparison
from quant_alpha.config import (
    GLOBAL_DRIVERS,
    HORIZON_CONFIGS,
    REPORTS_DIR,
    UNIVERSES,
    EngineSettings,
    ensure_directories,
)
from quant_alpha.data.esg_feed import ESG_FEATURE_COLS, ESGStore
from quant_alpha.data.historical_news_feed import SENTIMENT_FEATURE_COLS, load_historical_news_df
from quant_alpha.data.macro_feed import load_all_macro_series
from quant_alpha.data.market_feed import fetch_universe_ohlcv
from quant_alpha.features.pipeline import build_universe_dataset
from quant_alpha.models.ensemble import train_and_evaluate_walkforward

MACRO_PREFIXES = ("macro_", "yield_curve", "hy_spread", "dgs10", "vix_", "dxy_", "drv_", "india_vix", "india_fii")


def classify_feature_group(col: str) -> str:
    if col in ESG_FEATURE_COLS or col.startswith(("esg_", "cs_rank_esg_")):
        return "esg"
    if col in SENTIMENT_FEATURE_COLS or col.startswith(("sent_", "news_", "geo_event_", "reg_event_")):
        return "sentiment"
    if any(col.startswith(p) for p in MACRO_PREFIXES):
        return "macro"
    return "price_tech"


def select_columns_for_stage(feature_cols: List[str], allowed_groups: set[str]) -> List[str]:
    selected = [c for c in feature_cols if classify_feature_group(c) in allowed_groups]
    return selected if selected else list(feature_cols)


def run_ablation(horizon: str = "next_day", universe: str = "india_it_leaders", tune: bool = False) -> pd.DataFrame:
    ensure_directories()
    hcfg = HORIZON_CONFIGS[horizon]
    settings = EngineSettings()
    tickers = list(UNIVERSES.get(universe, UNIVERSES["india_it_leaders"]))
    all_tickers = list(dict.fromkeys(tickers + list(GLOBAL_DRIVERS)))

    ohlcv_map, _ = fetch_universe_ohlcv(all_tickers, period=hcfg.period, interval=hcfg.interval, use_cache=True, settings=settings)
    macro_df = load_all_macro_series(use_cache=True, settings=settings)
    news_df = load_historical_news_df()
    esg_df = ESGStore().load_dataframe(tickers)

    full_ds = build_universe_dataset(
        tickers,
        ohlcv_map,
        macro_df,
        hcfg,
        news_history_df=news_df,
        esg_df=esg_df,
    )

    stages: List[tuple[str, set[str]]] = [
        ("A0_Prices_Tech", {"price_tech"}),
        ("A1_Plus_Macro", {"price_tech", "macro"}),
        ("A2_Plus_Sentiment", {"price_tech", "macro", "sentiment"}),
        ("A3_Plus_ESG", {"price_tech", "macro", "sentiment", "esg"}),
        ("A4_Full_Multimodal", {"price_tech", "macro", "sentiment", "esg"}),
    ]

    rows: List[Dict[str, object]] = []
    for stage_name, groups in stages:
        cols = select_columns_for_stage(full_ds.feature_cols, groups)
        ds_stage = replace(full_ds, feature_cols=cols)
        ens_res = train_and_evaluate_walkforward(
            dataset=ds_stage,
            horizon_cfg=hcfg,
            tune=tune,
            random_state=settings.random_state,
            save_artifacts=False,
        )
        bt = run_backtest_comparison(ens_res.oof_predictions, ens_res.model_names, hcfg, settings)
        lb = bt.leaderboard
        ens_row = lb[lb["strategy"].str.contains("Meta-Ensemble", na=False)]
        if ens_row.empty:
            continue
        r = ens_row.iloc[0]
        rows.append(
            {
                "stage": stage_name,
                "n_features": len(cols),
                "spearman_ic": round(float(r.get("spearman_ic", 0.0)), 4),
                "hit_rate_pct": round(float(r.get("hit_rate_pct", 0.0)), 2),
                "hit_edge_pct": round(float(r.get("hit_edge_pct", 0.0)), 2),
                "total_return_pct": round(float(r.get("total_return_pct", 0.0)), 2),
                "sharpe": round(float(r.get("sharpe", 0.0)), 3),
                "alpha_ann_pct": round(float(r.get("alpha_ann_pct", 0.0)), 2),
                "hac_t_stat": round(float(r.get("hac_t_stat", 0.0)), 3),
                "dsr_prob": round(float(r.get("dsr_prob", 0.0)), 4),
                "max_drawdown_pct": round(float(r.get("max_drawdown_pct", 0.0)), 2),
                "verdict": str(r.get("edge_verdict", "")),
            }
        )

    out_df = pd.DataFrame(rows)
    csv_path = REPORTS_DIR / f"capstone_ablation_{horizon}.csv"
    md_path = REPORTS_DIR / f"capstone_ablation_{horizon}.md"
    out_df.to_csv(csv_path, index=False)

    md_lines = [
        f"# Multimodal Ablation Study (`{horizon}`, `{universe}`)",
        "",
        "| Stage | Features | Rank IC | Hit % | Hit Edge % | Return % | Sharpe | Alpha %/yr | HAC t | DSR | Max DD % | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, row in out_df.iterrows():
        md_lines.append(
            f"| {row['stage']} | {row['n_features']} | {row['spearman_ic']} | {row['hit_rate_pct']}% | "
            f"{row['hit_edge_pct']:+}% | {row['total_return_pct']:+}% | {row['sharpe']} | {row['alpha_ann_pct']:+}% | "
            f"{row['hac_t_stat']} | {row['dsr_prob']} | {row['max_drawdown_pct']}% | {row['verdict']} |"
        )
    Path(md_path).write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return out_df


def main() -> int:
    parser = argparse.ArgumentParser(description="Run multimodal capstone ablation study.")
    parser.add_argument("--horizon", default="next_day", choices=list(HORIZON_CONFIGS.keys()))
    parser.add_argument("--universe", default="india_it_leaders", choices=list(UNIVERSES.keys()))
    parser.add_argument("--tune", action="store_true")
    args = parser.parse_args()
    df = run_ablation(horizon=args.horizon, universe=args.universe, tune=args.tune)
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
