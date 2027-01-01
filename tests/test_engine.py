"""Unit and anti-leakage verification tests for Quant Alpha Engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_alpha.backtest.engine import run_backtest_comparison
from quant_alpha.config import HORIZON_CONFIGS, EngineSettings
from quant_alpha.data.validator import validate_ohlcv_df
from quant_alpha.features.pipeline import build_universe_dataset
from quant_alpha.features.sentiment import score_headline
from quant_alpha.features.technical import compute_technical_features
from quant_alpha.features.volatility import compute_volatility_features
from quant_alpha.models.ensemble import train_and_evaluate_walkforward
from quant_alpha.models.validation import PurgedWalkForwardSplit
from quant_alpha.paper.ledger import PaperLedger, filter_closed_bars
from quant_alpha.predictor import LivePredictionReport


def _synthetic_ohlcv(n: int = 420, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n, freq="B")
    rets = rng.normal(0.0004, 0.012, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_p = close * (1.0 + rng.normal(0.0, 0.003, size=n))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.004, 0.003, size=n)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.004, 0.003, size=n)))
    vol = rng.integers(500_000, 3_000_000, size=n).astype(float)
    return pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=dates,
    )


def test_technical_features_strictly_causal() -> None:
    df = _synthetic_ohlcv(250, seed=11)
    f1 = compute_technical_features(df)

    # Perturb the final 5 bars massively; earlier features up to index -6 must stay bit-for-bit identical
    df_perturbed = df.copy()
    df_perturbed.iloc[-5:, df_perturbed.columns.get_loc("Close")] *= 1.8
    df_perturbed.iloc[-5:, df_perturbed.columns.get_loc("High")] *= 1.9
    f2 = compute_technical_features(df_perturbed)

    cutoff = len(df) - 6
    pd.testing.assert_frame_equal(f1.iloc[:cutoff], f2.iloc[:cutoff])


def test_volatility_features_and_garch_causal() -> None:
    df = _synthetic_ohlcv(260, seed=21)
    v1 = compute_volatility_features(df, bars_per_year=252)
    assert "garch_vol_forecast" in v1.columns
    assert "parkinson_vol_21" in v1.columns
    assert "gk_vol_21" in v1.columns
    assert (v1["rv_21"].dropna() > 0).all()

    df_mod = df.copy()
    df_mod.iloc[-3:, df_mod.columns.get_loc("Close")] *= 0.5
    v2 = compute_volatility_features(df_mod, bars_per_year=252)
    # Earlier rows before perturbation must not change
    pd.testing.assert_frame_equal(v1.iloc[:-4], v2.iloc[:-4])


def test_purged_walkforward_has_zero_overlap_and_gap() -> None:
    dates = pd.Series(np.repeat(pd.date_range("2022-01-03", periods=150, freq="B"), 2))
    splitter = PurgedWalkForwardSplit(n_splits=4, purge_bars=10, embargo_bars=5, min_train_frac=0.4)
    folds = list(splitter.split(dates))
    assert len(folds) >= 3
    for tr_idx, te_idx in folds:
        max_tr = dates.iloc[tr_idx].max()
        min_te = dates.iloc[te_idx].min()
        assert max_tr < min_te
        unique_all = np.sort(dates.unique())
        pos_tr = int(np.searchsorted(unique_all, np.datetime64(max_tr)))
        pos_te = int(np.searchsorted(unique_all, np.datetime64(min_te)))
        assert (pos_te - pos_tr) >= 10


def test_financial_sentiment_scoring() -> None:
    bull = score_headline("Nvidia beats estimates and raises guidance on strong AI rally")
    bear = score_headline("Company slashes guidance amid recession warning and layoffs")
    assert bull > 0.25
    assert bear < -0.25


def test_validator_catches_healthy_and_empty() -> None:
    healthy = validate_ohlcv_df("SPY", _synthetic_ohlcv(200))
    empty = validate_ohlcv_df("BAD", pd.DataFrame())
    assert healthy.status == "OK"
    assert empty.status == "FAIL"


def test_end_to_end_pipeline_and_backtest_no_save() -> None:
    ohlcv_map = {
        "SPY": _synthetic_ohlcv(340, seed=1),
        "QQQ": _synthetic_ohlcv(340, seed=2),
        "GLD": _synthetic_ohlcv(340, seed=3),
        "^VIX": _synthetic_ohlcv(340, seed=4) * 0.2,
    }
    hcfg = HORIZON_CONFIGS["swing"]
    dataset = build_universe_dataset(["SPY", "QQQ", "GLD"], ohlcv_map, macro_df=None, horizon_cfg=hcfg)
    assert not dataset.panel_df.empty
    assert not dataset.latest_df.empty

    res = train_and_evaluate_walkforward(
        dataset=dataset,
        horizon_cfg=hcfg,
        model_names=["linear_ridge", "lightgbm", "classical_quant"],
        tune=False,
        save_artifacts=False,
    )
    assert "pred_vol_ensemble" in res.oof_predictions.columns
    assert np.isclose(sum(res.ensemble_weights.values()), 1.0, atol=0.02)

    bt = run_backtest_comparison(res.oof_predictions, res.model_names, hcfg, EngineSettings(bootstrap_samples=50))
    assert not bt.leaderboard.empty
    assert "Meta-Ensemble (Blended)" in bt.leaderboard["strategy"].values
    assert "Buy & Hold (Equal Weight)" in bt.leaderboard["strategy"].values


def _make_dummy_report(
    ticker: str,
    horizon_name: str,
    as_of: str,
    close: float,
    verdict: str,
    alloc_pct: float,
    sl: float,
    tp: float,
    pred_dir_sign: float,
) -> LivePredictionReport:
    return LivePredictionReport(
        ticker=ticker,
        horizon_name=horizon_name,
        horizon_display=HORIZON_CONFIGS[horizon_name].display_name,
        as_of_timestamp=as_of,
        last_close=close,
        verdict=verdict,
        quant_expected_ret_pct=1.2 * pred_dir_sign,
        composite_expected_ret_pct=1.2 * pred_dir_sign,
        expected_range_low_pct=-2.0,
        expected_range_high_pct=3.0,
        prob_up_pct=62.0 if pred_dir_sign > 0 else 38.0,
        model_agreement_pct=83.3,
        model_disagreement_std=0.15,
        cost_hurdle_pct=0.10,
        suggested_allocation_pct=alloc_pct,
        stop_loss_price=sl,
        take_profit_price=tp,
        garch_ann_vol_pct=18.0,
        realized_vol21_pct=17.5,
        vix_level=20.0,
        regime_label="Normal / Transition",
        regime_probs={"Low-Vol Bull": 20.0, "Normal / Chop": 70.0, "High-Vol Crisis": 10.0},
        news_summary={"composite_sentiment": 0.1},
        model_breakdown=[
            {
                "model": "LightGBM (Leaf-wise GBDT)",
                "model_key": "lightgbm",
                "ensemble_weight": 50.0,
                "pred_vol_norm": 0.35 * pred_dir_sign,
                "expected_ret_pct": 1.2 * pred_dir_sign,
                "prob_up_pct": 62.0 if pred_dir_sign > 0 else 38.0,
                "signal": "BULLISH" if pred_dir_sign > 0 else "BEARISH",
            }
        ],
        top_drivers=[],
        cross_asset_snapshot={},
    )


def test_filter_closed_bars_prevents_mid_candle_leakage() -> None:
    # Intraday 1H bars: at 18:35 UTC, 17:30 bar is closed (17:30+1h=18:30 <= 18:35), 18:30 bar is NOT closed
    now_utc = pd.Timestamp("2026-11-25 18:35:00")
    hr_idx = pd.to_datetime(["2026-11-25 16:30:00", "2026-11-25 17:30:00", "2026-11-25 18:30:00"])
    hr_df = pd.DataFrame({"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.5, "Volume": 1000.0}, index=hr_idx)
    closed_hr = filter_closed_bars(hr_df, "1h", "SPY", now_utc=now_utc)
    assert list(closed_hr.index) == list(hr_idx[:2])

    # Daily bars at 18:35 UTC on 2026-11-25: India (^NSEI) today is closed, US (SPY) and Crypto (BTC-USD) today are NOT closed
    d_idx = pd.to_datetime(["2026-11-24 00:00:00", "2026-11-25 00:00:00"])
    d_df = pd.DataFrame({"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.5, "Volume": 1000.0}, index=d_idx)
    assert len(filter_closed_bars(d_df, "1d", "^NSEI", now_utc=now_utc)) == 2
    assert len(filter_closed_bars(d_df, "1d", "SPY", now_utc=now_utc)) == 1
    assert len(filter_closed_bars(d_df, "1d", "BTC-USD", now_utc=now_utc)) == 1


def test_paper_ledger_idempotency_bar_maturity_and_conservative_barriers(tmp_path) -> None:
    ledger = PaperLedger(db_path=tmp_path / "paper_test.db")
    rep_long = _make_dummy_report("SPY", "swing", "2026-11-25 00:00:00", 100.0, "LEAN BULLISH", 20.0, 97.0, 105.0, 1.0)
    logged1, _ = ledger.log_prediction(rep_long)
    logged2, _ = ledger.log_prediction(rep_long)
    assert logged1 is True
    assert logged2 is False

    # Only 4 future closed bars -> must remain OPEN (no premature settlement)
    bars_4 = pd.DataFrame(
        {
            "Open": [100, 101, 102, 103],
            "High": [102, 103, 104, 104],
            "Low": [99, 100, 101, 102],
            "Close": [101, 102, 103, 103.5],
            "Volume": [1e6] * 4,
        },
        index=pd.to_datetime(["2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02"]),
    )
    res4 = ledger.evaluate_open_predictions(
        ohlcv_fetcher=lambda t, p, i: bars_4,
        now_utc=pd.Timestamp("2026-12-03 22:00:00"),
    )
    assert res4.newly_matured == 0
    assert res4.still_open == 1

    # 5th future closed bar completes horizon; bar 2 touches BOTH SL (<=97) and TP (>=105) -> conservative STOP_LOSS priority!
    bars_5 = pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0, 103.0, 103.5],
            "High": [102.0, 106.0, 104.0, 104.5, 104.5],
            "Low": [99.0, 96.5, 101.0, 102.0, 103.0],
            "Close": [101.0, 102.0, 103.0, 103.5, 104.0],
            "Volume": [1e6] * 5,
        },
        index=pd.to_datetime(["2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03"]),
    )
    res5 = ledger.evaluate_open_predictions(
        ohlcv_fetcher=lambda t, p, i: bars_5,
        now_utc=pd.Timestamp("2026-12-04 22:00:00"),
    )
    assert res5.newly_matured == 1
    assert res5.still_open == 0

    df_all = ledger.load_all_predictions()
    row = df_all.iloc[0]
    assert row["status"] == "MATURED"
    assert row["barrier_outcome"] == "STOP_LOSS"
    assert row["direction_correct"] == 1
    assert np.isclose(row["actual_asset_ret_pct"], 4.0)
    assert np.isclose(row["net_strategy_ret_pct"], 3.90)
    assert np.isclose(row["risk_managed_ret_pct"], -3.10)
    assert np.isclose(row["allocated_hold_pnl_pct"], 0.78)
    assert np.isclose(row["allocated_risk_pnl_pct"], -0.62)


def test_paper_ledger_short_take_profit_and_flat(tmp_path) -> None:
    ledger = PaperLedger(db_path=tmp_path / "paper_short.db")
    rep_short = _make_dummy_report("QQQ", "swing", "2026-11-25 00:00:00", 100.0, "STRONG BEARISH", -25.0, 103.0, 94.0, -1.0)
    rep_flat = _make_dummy_report("GLD", "swing", "2026-11-25 00:00:00", 200.0, "NEUTRAL / HOLD", 0.0, 195.0, 208.0, 0.0)
    ledger.log_prediction(rep_short)
    ledger.log_prediction(rep_flat)

    bars_short = pd.DataFrame(
        {
            "Open": [99.0, 97.0, 95.0, 94.0, 96.0],
            "High": [100.0, 98.0, 96.0, 96.0, 97.0],
            "Low": [97.5, 93.5, 94.0, 93.0, 95.0],
            "Close": [98.0, 95.0, 95.0, 95.5, 96.0],
            "Volume": [1e6] * 5,
        },
        index=pd.to_datetime(["2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03"]),
    )
    res = ledger.evaluate_open_predictions(
        ohlcv_fetcher=lambda t, p, i: bars_short,
        now_utc=pd.Timestamp("2026-12-04 22:00:00"),
    )
    assert res.newly_matured == 2
    df = ledger.load_all_predictions().set_index("ticker")

    # Short QQQ: dropped 4% at maturity, hit TP 94.0 on bar 2 (+6.0% gross - 0.10% cost = +5.90%)
    q = df.loc["QQQ"]
    assert q["barrier_outcome"] == "TAKE_PROFIT"
    assert q["direction_correct"] == 1
    assert np.isclose(q["risk_managed_ret_pct"], 5.90)
    assert np.isclose(q["allocated_risk_pnl_pct"], 0.25 * 5.90)

    # Flat GLD: exact zero strategy P&L
    g = df.loc["GLD"]
    assert g["barrier_outcome"] == "FLAT"
    assert np.isclose(g["allocated_hold_pnl_pct"], 0.0)
    assert np.isclose(g["allocated_risk_pnl_pct"], 0.0)

    summary = ledger.get_summary()
    assert summary["matured_count"] == 2
    assert summary["active_matured_count"] == 1
    assert summary["hit_rate_pct"] == 100.0
    assert summary["tp_count"] == 1
    assert not ledger.get_model_accuracy_leaderboard().empty


def test_trending_symbol_filter_and_universes() -> None:
    from quant_alpha.config import UNIVERSES
    from quant_alpha.data.trending_feed import _is_tradable_symbol
    from quant_alpha.features.cross_asset import build_cross_asset_features

    assert len(UNIVERSES["india_market_gold_silver"]) >= 45
    assert "GOLDBEES.NS" in UNIVERSES["india_gold_silver"]
    assert "SILVERBEES.NS" in UNIVERSES["india_gold_silver"]
    assert len(UNIVERSES["top_talked_leaders"]) >= 40
    assert _is_tradable_symbol("NVDA") is True
    assert _is_tradable_symbol("RELIANCE.NS") is True
    assert _is_tradable_symbol("^NSEI") is True
    assert _is_tradable_symbol("USDINR=X") is True
    assert _is_tradable_symbol("GC=F") is True
    assert _is_tradable_symbol("BTC-USD") is True
    assert _is_tradable_symbol("ES=F") is False
    assert _is_tradable_symbol("^GSPC") is False

    # Verify Indian Gold ETF receives lagged global Gold/Silver & USDINR drivers with zero look-ahead
    gold_df = _synthetic_ohlcv(160, seed=31)
    ohlcv_map = {
        "GOLDBEES.NS": gold_df,
        "GC=F": _synthetic_ohlcv(160, seed=32),
        "SI=F": _synthetic_ohlcv(160, seed=33),
        "USDINR=X": _synthetic_ohlcv(160, seed=34),
        "^NSEI": _synthetic_ohlcv(160, seed=35),
    }
    cf1 = build_cross_asset_features("GOLDBEES.NS", gold_df, ohlcv_map)
    assert "drv_usdinr_ret5" in cf1.columns
    assert "corr21_gold_fut" in cf1.columns

    # Perturb final bar of USDINR=X; today's GOLDBEES.NS features must remain identical because USDINR=X is lagged by 1 day
    ohlcv_mod = dict(ohlcv_map)
    u_mod = ohlcv_map["USDINR=X"].copy()
    u_mod.iloc[-1, u_mod.columns.get_loc("Close")] *= 1.5
    ohlcv_mod["USDINR=X"] = u_mod
    cf2 = build_cross_asset_features("GOLDBEES.NS", gold_df, ohlcv_mod)
    pd.testing.assert_frame_equal(cf1, cf2)


def test_planted_feature_leak_and_daily_feature_hygiene() -> None:
    from quant_alpha.config import HORIZON_CONFIGS
    from quant_alpha.features.pipeline import (
        assert_causal_features,
        build_asset_feature_frame,
        build_universe_dataset,
    )
    from quant_alpha.features.technical import compute_technical_features

    df = _synthetic_ohlcv(180, seed=55)
    daily_tech = compute_technical_features(df, is_intraday=False)
    assert "hour_sin" not in daily_tech.columns
    assert "hour_cos" not in daily_tech.columns

    ohlcv_map = {"RELIANCE.NS": df, "TCS.NS": _synthetic_ohlcv(180, seed=56), "SPY": _synthetic_ohlcv(180, seed=57)}
    hcfg = HORIZON_CONFIGS["swing"]
    ds = build_universe_dataset(["RELIANCE.NS", "TCS.NS"], ohlcv_map, macro_df=None, horizon_cfg=hcfg)
    assert "asset_id" not in ds.feature_cols

    # Causal pipeline must pass assert_causal_features cleanly
    assert_causal_features(
        lambda d: build_asset_feature_frame("RELIANCE.NS", d, {"RELIANCE.NS": d}, None, hcfg),
        df,
        cutoff_idx=-10,
    )

    # Planted look-ahead leak (peeking at t+1 close) must be caught and raise AssertionError
    def leaky_builder(d: pd.DataFrame) -> pd.DataFrame:
        out = compute_technical_features(d, is_intraday=False)
        out["planted_future_ret"] = d["Close"].shift(-1) / d["Close"] - 1.0
        return out

    with pytest.raises(AssertionError, match="planted_future_ret"):
        assert_causal_features(leaky_builder, df, cutoff_idx=-10)


def test_portfolio_construction_constraints_and_cash_long_only() -> None:
    from quant_alpha.config import PortfolioConfig
    from quant_alpha.portfolio.construct import apply_portfolio_constraints, construct_portfolio_weights_df

    cfg = PortfolioConfig(
        max_gross_exposure=1.0,
        max_net_exposure=1.0,
        max_single_asset_weight=0.15,
        max_cluster_weight=0.25,
        max_sector_weight=0.35,
        long_only_cash_india=True,
    )
    raw = pd.Series(
        {
            "RELIANCE.NS": -0.60,     # Indian cash short attempt -> must clamp to 0.0
            "GOLDBEES.NS": 0.40,
            "HDFCGOLD.NS": 0.40,
            "GOLDCASE.NS": 0.40,
            "GLD": -0.30,             # Non-Indian ETF may short
            "HDFCBANK.NS": 0.50,
            "ICICIBANK.NS": 0.50,
            "SBIN.NS": 0.50,
            "TCS.NS": 0.50,
            "INFY.NS": 0.50,
            "SPY": 0.40,
        }
    )
    w = apply_portfolio_constraints(raw, cfg)
    assert w["RELIANCE.NS"] == 0.0
    assert w["GLD"] <= 0.0
    assert float(w.abs().max()) <= cfg.max_single_asset_weight + 1e-9
    gold_cluster_gross = float(w[["GOLDBEES.NS", "HDFCGOLD.NS", "GOLDCASE.NS", "GLD"]].abs().sum())
    assert gold_cluster_gross <= cfg.max_cluster_weight + 1e-9
    banks_sector_gross = float(w[["HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS"]].abs().sum())
    assert banks_sector_gross <= cfg.max_sector_weight + 1e-9
    assert float(w.abs().sum()) <= cfg.max_gross_exposure + 1e-9
    assert float(abs(w.sum())) <= cfg.max_net_exposure + 1e-9

    wide_df = pd.DataFrame([raw, raw * 0.5], index=pd.date_range("2026-01-01", periods=2, freq="B"))
    w_wide = construct_portfolio_weights_df(wide_df, cfg)
    assert (w_wide["RELIANCE.NS"] >= 0.0).all()
    assert (w_wide.abs().sum(axis=1) <= cfg.max_gross_exposure + 1e-9).all()


def test_backtester_accounting_benchmark_metrics_and_gating() -> None:
    from quant_alpha.backtest.engine import _simulate_model_portfolio, run_backtest_comparison
    from quant_alpha.backtest.metrics import evaluate_asset_pass_gate, evaluate_pass_gate_from_metrics
    from quant_alpha.config import HORIZON_CONFIGS, EngineSettings, PassGateConfig, PortfolioConfig

    dates = pd.bdate_range("2026-01-01", periods=4)
    # Deterministic 1-asset test where weight at t=0..2 earns exact known returns at t=1..3
    toy_oof = pd.DataFrame(
        {
            "Timestamp": dates,
            "ticker": ["SPY"] * 4,
            "bar_ret_1": [0.00, 0.02, -0.01, 0.03],
            "est_ann_vol": [0.15] * 4,
            "horizon_vol": [0.02] * 4,
            "prob_regime_crisis": [0.0] * 4,
            "target_fwd_ret": [0.02, -0.01, 0.03, 0.01],
            "target_up": [1.0, 0.0, 1.0, 1.0],
            "pred_vol_ridge": [0.5, 0.5, 0.5, 0.0],
            "prob_up_ridge": [0.8, 0.8, 0.8, 0.5],
            "pred_vol_ensemble": [0.5, 0.5, 0.5, 0.0],
            "prob_up_ensemble": [0.8, 0.8, 0.8, 0.5],
        }
    )
    hcfg = HORIZON_CONFIGS["swing"]
    settings = EngineSettings(
        bootstrap_samples=20,
        portfolio=PortfolioConfig(max_single_asset_weight=1.0, max_cluster_weight=1.0, max_sector_weight=1.0, max_gross_exposure=1.0),
    )
    net_ret, turnover = _simulate_model_portfolio(toy_oof, "pred_vol_ensemble", "prob_up_ensemble", hcfg, settings, settings.portfolio)
    from quant_alpha.paper.costs import estimate_one_way_cost_rate

    # At t=0: weight > 0 decided; at t=1 earns +0.02 * w0 - cost(dw)
    assert turnover.iloc[0] > 0.0
    expected_rate = estimate_one_way_cost_rate("SPY", side="BUY") + (hcfg.slippage_bps / 10000.0)
    assert np.isclose(net_ret.iloc[0], -turnover.iloc[0] * expected_rate)

    # Full run_backtest_comparison check on synthetic 30-bar OOF data
    rng = np.random.default_rng(7)
    n_bars = 35
    d_idx = pd.bdate_range("2025-06-01", periods=n_bars)
    rows = []
    for t in ("SPY", "RELIANCE.NS"):
        rets = rng.normal(0.001, 0.01, size=n_bars)
        for i in range(n_bars):
            rows.append(
                {
                    "Timestamp": d_idx[i],
                    "ticker": t,
                    "bar_ret_1": rets[i],
                    "est_ann_vol": 0.15,
                    "horizon_vol": 0.02,
                    "prob_regime_crisis": 0.1,
                    "target_fwd_ret": rets[i],
                    "target_up": float(rets[i] > 0),
                    "pred_vol_ridge": 0.25 if i % 2 == 0 else -0.25,
                    "prob_up_ridge": 0.6 if i % 2 == 0 else 0.4,
                    "pred_vol_ensemble": 0.25 if i % 2 == 0 else -0.25,
                    "prob_up_ensemble": 0.6 if i % 2 == 0 else 0.4,
                }
            )
    bt = run_backtest_comparison(pd.DataFrame(rows), ["ridge"], hcfg, settings)
    lb = bt.leaderboard.set_index("strategy")
    assert lb.loc["Buy & Hold (Equal Weight)", "edge_verdict"] == "Benchmark (Not Rated)"
    assert "Buy & Hold (Vol-Matched)" in lb.index
    assert {"alpha_ann_pct", "beta_to_bh", "hac_t_stat", "dsr_prob", "always_long_hit_pct", "hit_edge_pct", "gate_passed"}.issubset(lb.columns)

    # PassGate tests
    gate_cfg = PassGateConfig(enable_pass_gate=True, min_alpha_ann_pct=0.0, min_hac_tstat=2.0, min_dsr_prob=0.95)
    ok_fail, _ = evaluate_pass_gate_from_metrics({"alpha_ann_pct": -1.5, "hac_t_stat": 0.5, "dsr_prob": 0.40}, gate_cfg)
    assert ok_fail is False
    ok_pass, _ = evaluate_pass_gate_from_metrics({"alpha_ann_pct": 4.5, "hac_t_stat": 2.4, "dsr_prob": 0.97}, gate_cfg)
    assert ok_pass is True
    asset_ok, _ = evaluate_asset_pass_gate({"sharpe": 1.2, "hit_edge_pct": 2.0}, horizon_passed=False, horizon_reason="failed", pass_gate=gate_cfg)
    assert asset_ok is False


def test_live_functions_default_closed_bars_only() -> None:
    import inspect

    from quant_alpha.predictor import predict_asset, scan_market_predictions

    assert inspect.signature(predict_asset).parameters["closed_bars_only"].default is True
    assert inspect.signature(scan_market_predictions).parameters["closed_bars_only"].default is True


def test_next_day_horizon_and_modular_ui_watchlists() -> None:
    from quant_alpha.config import HORIZON_CONFIGS
    from quant_alpha.ui.components import (
        build_metals_spotlight_df,
        build_upside_downside_watchlists,
        compute_capital_scenario,
        format_pulse_value,
        summarize_gate_status,
    )

    assert "next_day" in HORIZON_CONFIGS
    assert HORIZON_CONFIGS["next_day"].forecast_horizon == 1

    assert format_pulse_value("^NSEI", 25884.9) == "25,885"
    assert format_pulse_value("GOLDBEES.NS", 100.96) == "Rs 100.96"

    gate_fail = summarize_gate_status({"gate_passed": False, "alpha_ann_pct": 1.2, "hac_t_stat": 0.9, "dsr_prob": 0.5, "sharpe": 1.1})
    assert gate_fail["passed"] is False
    assert "0.0%" in gate_fail["headline"]

    sample_scan = pd.DataFrame(
        [
            {
                "ticker": "RELIANCE.NS",
                "market": "India Stock (.NS)",
                "as_of": "2026-11-26",
                "close": 1380.0,
                "chg_1_pct": 0.5,
                "verdict": "NO EDGE / GATED",
                "raw_verdict": "STRONG BULLISH",
                "cash_long_only": True,
                "composite_ret_pct": 1.4,
                "range_low_pct": -0.5,
                "range_high_pct": 3.3,
                "prob_up_pct": 66.0,
                "consensus_pct": 83.3,
                "garch_vol_pct": 22.0,
                "stop_loss": 1340.0,
                "take_profit": 1440.0,
                "alloc_pct": 0.0,
            },
            {
                "ticker": "TCS.NS",
                "market": "India Stock (.NS)",
                "as_of": "2026-11-26",
                "close": 2500.0,
                "chg_1_pct": -0.8,
                "verdict": "NO EDGE / GATED",
                "raw_verdict": "LEAN BEARISH",
                "cash_long_only": True,
                "composite_ret_pct": -1.1,
                "range_low_pct": -2.8,
                "range_high_pct": 0.6,
                "prob_up_pct": 38.0,
                "consensus_pct": 66.7,
                "garch_vol_pct": 24.0,
                "stop_loss": 2550.0,
                "take_profit": 2420.0,
                "alloc_pct": 0.0,
            },
            {
                "ticker": "GOLDBEES.NS",
                "market": "Gold / Silver ETF",
                "as_of": "2026-11-26",
                "close": 100.96,
                "chg_1_pct": 0.85,
                "verdict": "NO EDGE / GATED",
                "raw_verdict": "NEUTRAL / HOLD",
                "cash_long_only": True,
                "composite_ret_pct": -0.4,
                "range_low_pct": -2.1,
                "range_high_pct": 1.3,
                "prob_up_pct": 49.0,
                "consensus_pct": 33.3,
                "garch_vol_pct": 31.0,
                "stop_loss": 97.5,
                "take_profit": 105.0,
                "alloc_pct": 0.0,
            },
        ]
    )
    gainers, decliners = build_upside_downside_watchlists(sample_scan, top_n=5)
    assert gainers["Ticker"].tolist() == ["RELIANCE.NS"]
    assert decliners["Ticker"].tolist() == ["TCS.NS", "GOLDBEES.NS"]
    assert "Cash Long-Only" in decliners.loc[0, "Execution Note"]
    metals = build_metals_spotlight_df(sample_scan)
    assert metals["Ticker"].tolist() == ["GOLDBEES.NS"]

    rep = LivePredictionReport(
        ticker="RELIANCE.NS",
        horizon_name="next_day",
        horizon_display="Next Day",
        as_of_timestamp="2026-11-26",
        last_close=1000.0,
        verdict="NO EDGE / GATED",
        quant_expected_ret_pct=1.5,
        composite_expected_ret_pct=1.5,
        expected_range_low_pct=-1.0,
        expected_range_high_pct=4.0,
        prob_up_pct=65.0,
        model_agreement_pct=83.3,
        model_disagreement_std=0.1,
        cost_hurdle_pct=0.1,
        suggested_allocation_pct=0.0,
        stop_loss_price=980.0,
        take_profit_price=1040.0,
        garch_ann_vol_pct=20.0,
        realized_vol21_pct=19.0,
        vix_level=16.8,
        regime_label="Low-Vol Bull",
        regime_probs={},
        news_summary={},
        model_breakdown=[],
        top_drivers=[],
        cross_asset_snapshot={},
    )
    scen = compute_capital_scenario(rep, 100000.0)
    assert scen["expected_pnl"] == 1500.0
    assert scen["stop_loss_risk"] == -2000.0
    assert scen["take_profit_gain"] == 4000.0
    assert scen["gated_capital"] == 0.0


def test_ist_date_normalization_indian_costs_and_paper_simulator(tmp_path) -> None:
    from quant_alpha.data.market_feed import _normalize_ohlcv_df
    from quant_alpha.paper.costs import compute_order_fees, estimate_round_trip_breakeven_pct
    from quant_alpha.paper.simulator import PaperBrokerSimulator, compute_prediction_market_correlation

    # Verify IST 2026-11-26 midnight bar preserves 2026-11-26 (not UTC-shifted to 2026-11-25)
    ist_idx = pd.DatetimeIndex(["2026-11-25 00:00:00", "2026-11-26 00:00:00"]).tz_localize("Asia/Kolkata")
    raw = pd.DataFrame(
        {"Open": [100.0, 101.0], "High": [102.0, 103.0], "Low": [99.0, 100.0], "Close": [101.0, 102.0], "Volume": [1000, 1200]},
        index=ist_idx,
    )
    norm = _normalize_ohlcv_df(raw, interval="1d")
    assert list(norm.index.strftime("%Y-%m-%d")) == ["2026-11-25", "2026-11-26"]

    # Verify Indian equity & ETF delivery costs
    buy_fees = compute_order_fees("RELIANCE.NS", "BUY", 10000.0)
    sell_fees = compute_order_fees("RELIANCE.NS", "SELL", 10000.0)
    assert buy_fees["stt"] == 10.0
    assert buy_fees["stamp_duty"] == 1.5
    assert buy_fees["dp_charge"] == 0.0
    assert sell_fees["dp_charge"] == 15.34
    assert estimate_round_trip_breakeven_pct("GOLDBEES.NS", 10000.0) > 0.15

    # Verify PaperBrokerSimulator cash delivery enforcement & realized P&L
    db_file = tmp_path / "sim_test.db"
    sim = PaperBrokerSimulator(db_path=db_file)
    bad_frac = sim.preview_order("default_student", "RELIANCE.NS", "BUY", 1.5, 1000.0)
    assert bad_frac.valid is False
    ok_buy, _ = sim.execute_order("default_student", "RELIANCE.NS", "BUY", 10, 1000.0, signal_verdict="STRONG BULLISH")
    assert ok_buy is True
    bad_short = sim.preview_order("default_student", "RELIANCE.NS", "SELL", 15, 1050.0)
    assert bad_short.valid is False

    ok_sell, _ = sim.execute_order("default_student", "RELIANCE.NS", "SELL", 10, 1100.0)
    assert ok_sell is True
    snap = sim.get_portfolio_snapshot("default_student", {"RELIANCE.NS": 1100.0})
    assert snap["realized_pnl"] > 900.0  # +1000 gross minus real Indian buy+sell fees
    assert snap["total_fees_paid"] > 30.0
    assert abs(snap["total_equity"] - (100000.0 + snap["realized_pnl"])) < 0.5

    # Fractional crypto order allowed
    ok_btc, _ = sim.execute_order("default_student", "BTC-USD", "BUY", 0.05, 90000.0)
    assert ok_btc is True

    # Prediction vs Market Correlation helper runs cleanly
    ledger = PaperLedger(db_path=db_file)
    corr = compute_prediction_market_correlation(ledger)
    assert corr["n_matured"] == 0


def test_causal_market_hmm_cross_sectional_dedup_and_justification() -> None:
    from quant_alpha.config import HORIZON_CONFIGS
    from quant_alpha.features.cross_sectional import add_cross_sectional_features, select_canonical_tickers
    from quant_alpha.features.pipeline import build_universe_dataset
    from quant_alpha.features.regime import MarketRegimeDetector
    from quant_alpha.ui.components import build_signal_justification

    # Deduplication keeps 1 Gold, 1 Silver, 1 Nifty, plus individual equities
    canonical = select_canonical_tickers(
        ["GOLDBEES.NS", "HDFCGOLD.NS", "GC=F", "GLD", "SILVERBEES.NS", "SLV", "^NSEI", "NIFTYBEES.NS", "RELIANCE.NS"]
    )
    assert set(canonical) == {"GOLDBEES.NS", "SILVERBEES.NS", "^NSEI", "RELIANCE.NS"}

    # Chronological HMM forward filter has zero look-ahead when future bars change
    df1 = _synthetic_ohlcv(220, seed=71)
    feat1 = compute_volatility_features(df1)
    feat1["ret_5"] = df1["Close"].pct_change(5).fillna(0.0)
    feat2 = feat1.copy()
    feat2.iloc[-5:] *= 4.0

    det = MarketRegimeDetector(random_state=42).fit(feat1.iloc[:150], timestamps=pd.Series(df1.index[:150]))
    p1 = det.predict_proba(feat1, timestamps=pd.Series(df1.index))
    p2 = det.predict_proba(feat2, timestamps=pd.Series(df1.index))
    pd.testing.assert_frame_equal(p1.iloc[:-5], p2.iloc[:-5], atol=1e-10)

    # Cross-sectional features populate cleanly
    d_a = _synthetic_ohlcv(160, seed=81)
    d_b = _synthetic_ohlcv(160, seed=82)
    ds = build_universe_dataset(
        ["RELIANCE.NS", "TCS.NS", "GOLDBEES.NS", "HDFCGOLD.NS"],
        {"RELIANCE.NS": d_a, "TCS.NS": d_b, "GOLDBEES.NS": d_a, "HDFCGOLD.NS": d_a, "SPY": d_b},
        macro_df=None,
        horizon_cfg=HORIZON_CONFIGS["next_day"],
    )
    assert "cs_rank_ret21" in ds.feature_cols
    assert "HDFCGOLD.NS" not in set(ds.panel_df["ticker"].unique())

    cs_only = add_cross_sectional_features(
        pd.DataFrame({"Timestamp": [pd.Timestamp("2026-11-26")] * 2, "ticker": ["A", "B"], "ret_1": [0.02, -0.01], "ret_5": [0.05, 0.01], "ret_21": [0.1, -0.02], "rv_21": [0.2, 0.3], "rsi_14": [65.0, 40.0], "amihud_21": [1e-6, 2e-6], "idio_ret_21": [0.04, -0.02]})
    )
    assert float(cs_only.loc[0, "cs_rank_ret1"]) > float(cs_only.loc[1, "cs_rank_ret1"])

    rep = LivePredictionReport(
        ticker="RELIANCE.NS",
        horizon_name="next_day",
        horizon_display="Next Day",
        as_of_timestamp="2026-11-26",
        last_close=1396.2,
        verdict="NO EDGE / GATED",
        quant_expected_ret_pct=0.25,
        composite_expected_ret_pct=0.22,
        expected_range_low_pct=-1.1,
        expected_range_high_pct=1.54,
        prob_up_pct=56.0,
        model_agreement_pct=83.3,
        model_disagreement_std=0.1,
        cost_hurdle_pct=0.1,
        suggested_allocation_pct=0.0,
        stop_loss_price=1350.0,
        take_profit_price=1450.0,
        garch_ann_vol_pct=24.0,
        realized_vol21_pct=22.0,
        vix_level=16.8,
        regime_label="Low-Vol Bull / Calm",
        regime_probs={"Low-Vol Bull": 72.0},
        news_summary={"asset_article_count": 3, "macro_article_count": 2, "composite_sentiment": 0.2},
        model_breakdown=[],
        top_drivers=[{"feature": "cs_rank_ret21", "value": 0.85, "shap_impact": 0.12, "direction": "Bullish"}],
        cross_asset_snapshot={"beta_market_63": 1.05},
        gate_passed=False,
        gate_reason="Horizon gated",
        raw_verdict="LEAN BULLISH",
    )
    cards = build_signal_justification(rep, position_capital=100000.0)
    assert len(cards) == 5
    assert "21D Peer Momentum Rank" in cards[0]["body"]


def test_fastapi_endpoints_and_paper_flow() -> None:
    from fastapi.testclient import TestClient

    from quant_alpha.api.app import create_app

    client = TestClient(create_app())
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.headers.get("x-content-type-options") == "nosniff"
    assert r_health.headers.get("x-frame-options") == "DENY"
    assert r_health.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
    assert r_health.json()["status"] == "ok"

    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    cfg = r_cfg.json()
    assert "next_day" in cfg["horizons"]
    assert "india_market_gold_silver" in cfg["universes"]

    r_prev = client.post(
        "/api/paper/preview",
        json={"account_id": "default_student", "ticker": "GOLDBEES.NS", "side": "BUY", "qty": 10, "price": 100.0},
    )
    assert r_prev.status_code == 200
    prev = r_prev.json()
    assert prev["valid"] is True
    assert prev["breakeven_move_pct"] > 0.0

    r_corr = client.get("/api/paper/correlation")
    assert r_corr.status_code == 200
    assert "n_matured" in r_corr.json()


def test_daily_nan_backfill_from_intraday_and_fast_info() -> None:
    from quant_alpha.data.market_feed import _normalize_ohlcv_df, _repair_trailing_daily_nan

    ist_daily = pd.DatetimeIndex(["2026-11-25 00:00:00", "2026-11-26 00:00:00"]).tz_localize("Asia/Kolkata")
    raw_daily = pd.DataFrame(
        {
            "Open": [140.0, float("nan")],
            "High": [142.0, float("nan")],
            "Low": [138.0, float("nan")],
            "Close": [138.40, float("nan")],
            "Volume": [100000.0, 0.0],
        },
        index=ist_daily,
    )
    norm = _normalize_ohlcv_df(raw_daily, interval="1d")
    assert len(norm) == 1

    ist_h1 = pd.DatetimeIndex(["2026-11-26 09:15:00", "2026-11-26 15:15:00"]).tz_localize("Asia/Kolkata")
    h1_df = pd.DataFrame(
        {
            "Open": [139.5, 141.6],
            "High": [141.0, 142.0],
            "Low": [139.0, 141.0],
            "Close": [140.8, 141.27],
            "Volume": [50000.0, 60000.0],
        },
        index=ist_h1,
    )

    class _FakeTicker:
        class _FastInfo:
            last_price = 141.48

        fast_info = _FastInfo()

        def history(self, **_kwargs: object) -> pd.DataFrame:
            return h1_df

    repaired = _repair_trailing_daily_nan(_FakeTicker(), raw_daily, norm)
    assert len(repaired) == 2
    assert repaired.index[-1].strftime("%Y-%m-%d") == "2026-11-26"
    assert np.isclose(float(repaired["Close"].iloc[-1]), 141.48)
    assert np.isclose(float(repaired["Open"].iloc[-1]), 139.5)
    assert np.isclose(float(repaired["Volume"].iloc[-1]), 110000.0)

    # Also handle internal skipped date once next day's live bar (2026-11-27) opens
    ist_daily_gap = pd.DatetimeIndex(["2026-11-25 00:00:00", "2026-11-27 00:00:00"]).tz_localize("Asia/Kolkata")
    raw_gap = pd.DataFrame(
        {
            "Open": [140.0, 145.95],
            "High": [142.0, 146.04],
            "Low": [138.0, 144.61],
            "Close": [138.40, 144.68],
            "Volume": [100000.0, 3500000.0],
        },
        index=ist_daily_gap,
    )
    norm_gap = _normalize_ohlcv_df(raw_gap, interval="1d")

    class _FakeOpenTicker(_FakeTicker):
        class _FastInfo:
            last_price = 144.68

        fast_info = _FastInfo()

    repaired_gap = _repair_trailing_daily_nan(_FakeOpenTicker(), raw_gap, norm_gap)
    assert [d.strftime("%Y-%m-%d") for d in repaired_gap.index] == ["2026-11-25", "2026-11-26", "2026-11-27"]
    # Internal missing bar must use settled 1h close (141.27), NOT today's live last_price (144.68)
    assert np.isclose(float(repaired_gap.loc[pd.Timestamp("2026-11-26"), "Close"]), 141.27)
    assert np.isclose(float(repaired_gap.loc[pd.Timestamp("2026-11-27"), "Close"]), 144.68)


def test_purged_kfold_applies_purge_and_embargo() -> None:
    from quant_alpha.models.validation import PurgedKFoldSplit

    dates = pd.Series(np.repeat(pd.date_range("2022-01-03", periods=100, freq="B"), 2))
    unique_all = np.sort(dates.unique())
    splitter = PurgedKFoldSplit(n_splits=4, purge_bars=6, embargo_bars=4)
    folds = list(splitter.split(dates))
    assert len(folds) == 4
    for tr_idx, te_idx in folds:
        tr_dates = set(dates.iloc[tr_idx])
        te_min_pos = int(np.searchsorted(unique_all, np.datetime64(dates.iloc[te_idx].min())))
        te_max_pos = int(np.searchsorted(unique_all, np.datetime64(dates.iloc[te_idx].max())))
        # Purge before test start
        for p in range(max(0, te_min_pos - 6), te_min_pos):
            assert unique_all[p] not in tr_dates
        # Embargo after test end
        for p in range(te_max_pos + 1, min(len(unique_all), te_max_pos + 5)):
            assert unique_all[p] not in tr_dates


def test_chronological_holdout_isolation() -> None:
    from quant_alpha.models.validation import split_chronological_holdout

    dates = pd.Series(np.repeat(pd.date_range("2022-01-03", periods=120, freq="B"), 2))
    dev_idx, ho_idx = split_chronological_holdout(dates, holdout_frac=0.15, purge_bars=8)
    assert len(dev_idx) > 0 and len(ho_idx) > 0
    unique_all = np.sort(dates.unique())
    dev_max_pos = int(np.searchsorted(unique_all, np.datetime64(dates.iloc[dev_idx].max())))
    ho_min_pos = int(np.searchsorted(unique_all, np.datetime64(dates.iloc[ho_idx].min())))
    assert (ho_min_pos - dev_max_pos) >= 8


def test_untouched_holdout_in_walkforward() -> None:
    ohlcv_map = {
        "SPY": _synthetic_ohlcv(340, seed=10),
        "QQQ": _synthetic_ohlcv(340, seed=11),
        "^VIX": _synthetic_ohlcv(340, seed=12) * 0.2,
    }
    hcfg = HORIZON_CONFIGS["swing"]
    dataset = build_universe_dataset(["SPY", "QQQ"], ohlcv_map, macro_df=None, horizon_cfg=hcfg)
    res = train_and_evaluate_walkforward(
        dataset=dataset,
        horizon_cfg=hcfg,
        model_names=["linear_ridge", "classical_quant"],
        tune=False,
        save_artifacts=False,
        holdout_frac=0.15,
    )
    assert not res.holdout_predictions.empty
    assert res.oof_predictions["Timestamp"].max() < res.holdout_predictions["Timestamp"].min()
    assert "pred_vol_ensemble" in res.holdout_predictions.columns


def test_backtest_uses_instrument_specific_costs() -> None:
    from quant_alpha.backtest.engine import _simulate_model_portfolio
    from quant_alpha.paper.costs import estimate_one_way_cost_rate

    assert estimate_one_way_cost_rate("RELIANCE.NS") > estimate_one_way_cost_rate("SPY")

    dates = pd.date_range("2023-01-02", periods=30, freq="B")
    hcfg = HORIZON_CONFIGS["next_day"]
    settings = EngineSettings()

    def _make_oof(ticker: str) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "Timestamp": dates,
                "ticker": ticker,
                "bar_ret_1": np.zeros(len(dates)),
                "est_ann_vol": np.full(len(dates), 0.15),
                "prob_regime_crisis": np.zeros(len(dates)),
                "pred_vol_m": np.where(np.arange(len(dates)) % 2 == 0, 0.8, 0.0),
                "prob_up_m": np.where(np.arange(len(dates)) % 2 == 0, 0.75, 0.5),
            }
        )

    net_in, _ = _simulate_model_portfolio(_make_oof("RELIANCE.NS"), "pred_vol_m", "prob_up_m", hcfg, settings)
    net_us, _ = _simulate_model_portfolio(_make_oof("SPY"), "pred_vol_m", "prob_up_m", hcfg, settings)
    # Zero gross return -> net return equals negative cost drag; India cash equity has higher STT/stamp drag than US ETF
    assert float(net_in.sum()) < float(net_us.sum()) < 0.0


def test_market_adapters_and_ece_metric() -> None:
    from quant_alpha.backtest.metrics import compute_expected_calibration_error
    from quant_alpha.markets import INDIA_MARKET, US_MARKET, classify_instrument

    in_spec = classify_instrument("RELIANCE.NS")
    us_spec = classify_instrument("AAPL")
    assert in_spec.market == "INDIA" and in_spec.currency == "INR" and in_spec.long_only_cash is True
    assert us_spec.market == "US" and us_spec.currency == "USD" and us_spec.long_only_cash is False

    in_sess = INDIA_MARKET.session_status(pd.Timestamp("2026-12-16 06:00:00", tz="UTC"))
    us_sess = US_MARKET.session_status(pd.Timestamp("2026-12-16 15:00:00", tz="UTC"))
    assert in_sess["is_open"] is True
    assert us_sess["is_open"] is True

    y = np.array([0, 0, 1, 1, 0, 1, 1, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9, 0.2, 0.7, 0.85, 0.15, 0.8, 0.9])
    ece = compute_expected_calibration_error(y, p, n_bins=5)
    assert 0.0 <= ece < 0.25


def test_feature_registry_and_model_registry(tmp_path) -> None:
    from quant_alpha.features.registry import evaluate_feature_registry
    from quant_alpha.models.registry import ModelRegistry

    rng = np.random.default_rng(99)
    dates = np.repeat(pd.date_range("2023-01-02", periods=20, freq="B"), 6)
    tickers = np.tile(["A", "B", "C", "D", "E", "F"], 20)
    target = rng.normal(0.0, 1.0, size=len(dates))
    panel = pd.DataFrame(
        {
            "Timestamp": dates,
            "ticker": tickers,
            "ret_5": target + rng.normal(0.0, 0.2, size=len(dates)),
            "noise_feat": rng.normal(0.0, 1.0, size=len(dates)),
            "target_vol_norm_ret": target,
        }
    )
    recs = evaluate_feature_registry(panel, ["ret_5", "noise_feat"], min_cross_section=4)
    assert len(recs) == 2
    by_name = {r["feature"]: r for r in recs}
    assert by_name["ret_5"]["status"] == "STRONG_EVIDENCE"
    assert abs(by_name["ret_5"]["mean_ic"]) > 0.5

    reg = ModelRegistry(tmp_path / "registry.json")
    reg.register("ens", "v1", "next_day", "INDIA", 500, 100, 50, {"sharpe": 1.2}, "artifacts/next_day")
    reg.transition("ens", "v1", "APPROVED")
    deployed = reg.transition("ens", "v1", "DEPLOYED")
    assert deployed["status"] == "DEPLOYED"
    assert len(reg.list_entries("next_day")) == 1


def test_api_v1_endpoints() -> None:
    from fastapi.testclient import TestClient

    from quant_alpha.api.app import app

    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.headers.get("x-content-type-options") == "nosniff"
    assert r_health.headers.get("x-frame-options") == "DENY"
    assert r_health.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
    r_mkts = client.get("/api/v1/markets/status")
    assert r_mkts.status_code == 200
    body = r_mkts.json()
    assert "india" in body and "us" in body
    assert body["india"]["currency_symbol"] == "₹"
    assert body["us"]["currency_symbol"] == "$"
    r_reg = client.get("/api/v1/models/registry")
    assert r_reg.status_code == 200
    r_lib = client.get("/api/v1/research/library")
    assert r_lib.status_code == 200
    assert len(r_lib.json()["papers"]) >= 5


def test_cross_sectional_factor_alpha_model() -> None:
    from quant_alpha.models.zoo import build_model_pair

    rng = np.random.default_rng(123)
    n = 150
    X = pd.DataFrame(
        {
            "cs_rank_idio21": rng.uniform(0.0, 1.0, size=n),
            "cs_rank_ret21": rng.uniform(0.0, 1.0, size=n),
            "cs_rank_ret1": rng.uniform(0.0, 1.0, size=n),
            "cs_rank_rv21": rng.uniform(0.0, 1.0, size=n),
            "prob_regime_bull": np.full(n, 0.5),
            "prob_regime_crisis": np.full(n, 0.1),
        }
    )
    y = (X["cs_rank_idio21"] > 0.5).astype(int).to_numpy()
    reg, clf = build_model_pair("cs_alpha")
    reg.fit(X, y)
    clf.fit(X, y)
    preds = reg.predict(X)
    probs = clf.predict_proba(X)[:, 1]
    assert len(preds) == n
    assert np.all((probs >= 0.05) & (probs <= 0.95))


def test_in_fold_causal_feature_pruning() -> None:
    from quant_alpha.models.ensemble import _select_causal_features

    rng = np.random.default_rng(55)
    n = 300
    y = rng.normal(0.0, 1.0, size=n)
    X = pd.DataFrame(
        {
            "strong_signal": y + rng.normal(0.0, 0.2, size=n),
            "pure_noise": rng.normal(0.0, 1.0, size=n),
            "cs_rank_idio21": rng.uniform(0.0, 1.0, size=n),
            "prob_regime_bull": np.full(n, 0.5),
        }
    )
    selected = _select_causal_features(X, y, min_abs_ic=0.05, min_keep=1)
    assert "strong_signal" in selected
    assert "cs_rank_idio21" in selected
    assert "prob_regime_bull" in selected
    assert "pure_noise" not in selected


def test_paper_simulator_inr_usd_isolation_and_limit_stop_orders(tmp_path) -> None:
    from quant_alpha.paper.simulator import PaperBrokerSimulator

    sim = PaperBrokerSimulator(tmp_path / "sim.db")
    accts = {a["account_id"]: a for a in sim.list_accounts()}
    assert "india_inr_desk" in accts and accts["india_inr_desk"]["currency"] == "INR"
    assert "us_usd_desk" in accts and accts["us_usd_desk"]["currency"] == "USD"

    # Cross-market isolation on dedicated desks
    bad_us = sim.preview_order("india_inr_desk", "AAPL", "BUY", 1, 200.0)
    assert not bad_us.valid and "INR" in bad_us.reason
    bad_in = sim.preview_order("us_usd_desk", "RELIANCE.NS", "BUY", 1, 1300.0)
    assert not bad_in.valid and "USD" in bad_in.reason

    # LIMIT order validation
    lim_fail = sim.preview_order("us_usd_desk", "AAPL", "BUY", 2, 205.0, order_type="LIMIT", limit_price=200.0)
    assert not lim_fail.valid
    lim_ok = sim.preview_order("us_usd_desk", "AAPL", "BUY", 2, 198.0, order_type="LIMIT", limit_price=200.0)
    assert lim_ok.valid and lim_ok.price == 198.0

    # Slippage on MARKET BUY increases fill price
    mkt_slip = sim.preview_order("us_usd_desk", "AAPL", "BUY", 2, 200.0, apply_slippage=True, spread_bps=4.0, slippage_bps=3.0)
    assert mkt_slip.valid and mkt_slip.price > 200.0

    # STOP SELL triggers only when price <= stop_price
    ok, _ = sim.execute_order("us_usd_desk", "AAPL", "BUY", 2, 200.0)
    assert ok
    stop_no = sim.preview_order("us_usd_desk", "AAPL", "SELL", 2, 195.0, order_type="STOP", stop_price=190.0)
    assert not stop_no.valid
    stop_yes = sim.preview_order("us_usd_desk", "AAPL", "SELL", 2, 189.0, order_type="STOP", stop_price=190.0)
    assert stop_yes.valid


def test_api_security_api_key_guard(monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from quant_alpha.api.app import app

    monkeypatch.setenv("QUANT_ALPHA_API_KEY", "secret-quant-key")
    client = TestClient(app)
    r_unauth = client.post("/api/paper/accounts", json={"owner_name": "Tester", "starting_cash": 10000})
    assert r_unauth.status_code == 401
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.headers.get("x-content-type-options") == "nosniff"
    assert r_health.headers.get("x-frame-options") == "DENY"
    assert r_health.headers.get("referrer-policy") == "strict-origin-when-cross-origin"


def test_brokers_profiles_mis_cnc_and_auto_sl_tp_triggers(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from quant_alpha.api.app import app
    from quant_alpha.paper.brokers import compute_broker_order_fees, list_brokers_status
    from quant_alpha.paper.simulator import PaperBrokerSimulator

    brokers = list_brokers_status()
    ids = {b["broker_id"] for b in brokers}
    assert {"groww", "zerodha", "upstox", "angelone", "alpaca", "ibkr", "simulated"}.issubset(ids)

    cnc_fee = compute_broker_order_fees("RELIANCE.NS", "SELL", 10, 25000.0, broker_id="zerodha", product_type="CNC")
    mis_fee = compute_broker_order_fees("RELIANCE.NS", "SELL", 10, 25000.0, broker_id="zerodha", product_type="MIS")
    assert cnc_fee["dp_charge"] > 0.0 and mis_fee["dp_charge"] == 0.0
    assert mis_fee["brokerage"] <= 20.0

    sim = PaperBrokerSimulator(db_path=tmp_path / "sim_triggers.db")
    ok, _ = sim.execute_order(
        "india_inr_desk",
        "RELIANCE.NS",
        "BUY",
        10,
        1000.0,
        stop_loss=950.0,
        take_profit=1100.0,
        order_type="BRACKET",
        broker_id="zerodha",
        product_type="CNC",
    )
    assert ok
    # Price hits take_profit -> auto-closes position
    snap = sim.get_portfolio_snapshot("india_inr_desk", price_map={"RELIANCE.NS": 1105.0})
    assert snap["positions_df"].empty
    assert snap["realized_pnl"] > 0.0

    client = TestClient(app)
    r_brok = client.get("/api/v1/paper/brokers")
    assert r_brok.status_code == 200
    assert len(r_brok.json()["brokers"]) >= 6


def test_hft_microstructure_features_and_hist_gbdt() -> None:
    from quant_alpha.features.technical import compute_technical_features
    from quant_alpha.models.zoo import build_model_pair

    dates = pd.date_range("2025-01-01", periods=120, freq="B")
    rng = np.random.default_rng(7)
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.015, size=120))
    df = pd.DataFrame(
        {
            "Open": close * (1.0 + rng.normal(0, 0.003, size=120)),
            "High": close * (1.0 + np.abs(rng.normal(0.005, 0.005, size=120))),
            "Low": close * (1.0 - np.abs(rng.normal(0.005, 0.005, size=120))),
            "Close": close,
            "Volume": rng.integers(100_000, 1_000_000, size=120).astype(float),
        },
        index=dates,
    )
    feats = compute_technical_features(df)
    for col in (
        "ofi_clv_vol_5",
        "ofi_clv_vol_20",
        "kyle_lambda_20",
        "corwin_schultz_spread_10",
        "vwap_dev_20",
        "hurst_proxy_63",
        "jump_bipower_ratio",
    ):
        assert col in feats.columns
        assert np.isfinite(feats[col].iloc[-1])

    reg, clf = build_model_pair("hist_gbdt")
    X = feats.fillna(0.0).iloc[30:]
    y_reg = rng.normal(0, 1, size=len(X))
    y_clf = (y_reg > 0).astype(int)
    reg.fit(X, y_reg)
    clf.fit(X, y_clf)
    assert len(reg.predict(X)) == len(X)
    assert clf.predict_proba(X).shape == (len(X), 2)


def test_brokers_groww_totp_exchange_and_api_endpoint(monkeypatch) -> None:
    import os
    import sys
    import types

    from fastapi.testclient import TestClient

    from quant_alpha.api.app import app
    from quant_alpha.paper import brokers

    fake_groww_cls = types.SimpleNamespace(
        get_access_token=staticmethod(lambda api_key, totp=None, secret=None: "session_tok_123")
    )
    fake_groww_mod = types.ModuleType("growwapi")
    fake_groww_mod.GrowwAPI = fake_groww_cls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "growwapi", fake_groww_mod)

    # Reject malformed TOTP cleanly
    ok_bad, msg_bad = brokers.exchange_groww_totp_token("12ab")
    assert not ok_bad
    assert "6-digit" in msg_bad

    monkeypatch.setenv("GROWW_ACCESS_TOKEN", "auth_totp_dummy_key")
    monkeypatch.delenv("GROWW_API_KEY", raising=False)
    monkeypatch.setattr(brokers, "_upsert_env_vars", lambda updates: None)

    ok, msg = brokers.exchange_groww_totp_token("123456")
    assert ok, msg
    assert os.environ["GROWW_API_KEY"] == "auth_totp_dummy_key"
    assert os.environ["GROWW_ACCESS_TOKEN"] == "session_tok_123"

    client = TestClient(app)
    app_mod = sys.modules["quant_alpha.api.app"]
    monkeypatch.setattr(
        app_mod,
        "fetch_groww_account_snapshot",
        lambda: {"connected": True, "error": None, "margins": {"cash": 50000}, "holdings": [], "positions": []},
    )
    resp = client.post("/api/v1/paper/groww/exchange-totp", json={"totp": "123456"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["connected"] is True
    assert body["margins"] == {"cash": 50000}


def test_hft_upgrades_split_sanitizer_l2_book_and_reconcile(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from quant_alpha.api.app import app
    from quant_alpha.data.broker_feed import compute_l2_book_metrics
    from quant_alpha.features.india_institutional import (
        compute_india_institutional_features,
        sanitize_unadjusted_splits,
    )
    from quant_alpha.paper.execution_daemon import reconcile_account_execution
    from quant_alpha.paper.simulator import PaperBrokerSimulator

    # 1. Split sanitizer eliminates 100:1 unadjusted jump while preserving latest Close
    dates = pd.date_range("2025-01-01", periods=10, freq="B")
    close = np.array([0.33, 0.34, 0.335, 0.3355, 33.65, 33.70, 33.80, 33.90, 34.00, 34.10])
    df_split = pd.DataFrame(
        {"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": np.full(10, 1000.0)},
        index=dates,
    )
    clean_df = sanitize_unadjusted_splits(df_split)
    assert np.isclose(clean_df["Close"].iloc[-1], 34.10)
    assert clean_df["Close"].pct_change().abs().max() < 0.10

    # 2. India institutional features
    inst = compute_india_institutional_features(clean_df, ohlcv_map={"^NSEI": clean_df, "USDINR=X": clean_df})
    for col in ("india_vix_z21", "india_fii_flow_proxy_5", "india_breadth_momentum_10", "india_risk_appetite_21"):
        assert col in inst.columns

    # 3. L2 Order Book metrics
    book = compute_l2_book_metrics(
        bids=[{"price": 100.0, "quantity": 300}, {"price": 99.9, "quantity": 200}],
        asks=[{"price": 100.1, "quantity": 100}, {"price": 100.2, "quantity": 100}],
        ltp=100.05,
    )
    assert book["obi_l1"] > 0.0
    assert book["obi_l5"] > 0.0
    assert book["micro_price"] > book["mid_price"]
    assert book["spread_bps"] > 0.0

    # 4. Execution reconciliation & API endpoints
    sim = PaperBrokerSimulator(db_path=tmp_path / "recon.db")
    rec = reconcile_account_execution(sim, "india_inr_desk", use_groww_l2=False)
    assert rec["account_id"] == "india_inr_desk"
    client = TestClient(app)
    assert client.get("/api/v1/market/l2/GOLDBEES.NS").status_code == 200
    assert client.post("/api/v1/paper/reconcile?account_id=india_inr_desk").status_code == 200

    # 5. Intraday MIS fee path in _simulate_model_portfolio
    from quant_alpha.backtest.engine import _simulate_model_portfolio
    from quant_alpha.config import HORIZON_CONFIGS, EngineSettings

    oof_mini = pd.DataFrame(
        {
            "Timestamp": pd.date_range("2025-01-01", periods=10, freq="1h"),
            "ticker": ["RELIANCE.NS"] * 10,
            "bar_ret_1": np.full(10, 0.002),
            "est_ann_vol": np.full(10, 0.20),
            "prob_regime_crisis": np.full(10, 0.1),
            "pred_vol_ensemble": np.full(10, 0.8),
            "prob_up_ensemble": np.full(10, 0.65),
        }
    )
    net_r, turn = _simulate_model_portfolio(
        oof_mini, "pred_vol_ensemble", "prob_up_ensemble", HORIZON_CONFIGS["intraday"], EngineSettings()
    )
    assert len(net_r) == 10
    assert np.isfinite(net_r.sum())


def test_l2_history_option_chain_metrics_and_monitor(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from quant_alpha.api.app import app
    from quant_alpha.data.broker_feed import get_recent_l2_snapshots, record_l2_snapshot
    from quant_alpha.features.india_institutional import _compute_option_chain_metrics
    from quant_alpha.paper.execution_daemon import EXECUTION_MONITOR

    # 1. L2 SQLite persistence round-trip
    db_file = tmp_path / "l2_test.db"
    ok = record_l2_snapshot(
        {
            "connected": True,
            "ticker": "GOLDBEES.NS",
            "last_price": 103.5,
            "best_bid": 103.4,
            "best_ask": 103.6,
            "mid_price": 103.5,
            "micro_price": 103.52,
            "spread_bps": 19.3,
            "micro_price_dev_bps": 1.93,
            "obi_l1": 0.2,
            "obi_l5": 0.15,
            "bid_depth_5_qty": 1200,
            "ask_depth_5_qty": 880,
            "volume": 50000,
        },
        db_path=db_file,
    )
    assert ok is True
    rows = get_recent_l2_snapshots("GOLDBEES.NS", limit=10, db_path=db_file)
    assert len(rows) == 1
    assert rows[0]["obi_l5"] == 0.15

    # 2. NSE Option Chain metrics computation (PCR, Max Pain, ATM IV skew)
    oc = _compute_option_chain_metrics(
        {
            "underlyingValue": 24000.0,
            "data": [
                {
                    "strikePrice": 23900,
                    "CE": {"openInterest": 1000, "totalTradedVolume": 200, "impliedVolatility": 12.0},
                    "PE": {"openInterest": 2500, "totalTradedVolume": 400, "impliedVolatility": 14.0},
                },
                {
                    "strikePrice": 24000,
                    "CE": {"openInterest": 2000, "totalTradedVolume": 500, "impliedVolatility": 11.5},
                    "PE": {"openInterest": 2000, "totalTradedVolume": 500, "impliedVolatility": 13.0},
                },
                {
                    "strikePrice": 24100,
                    "CE": {"openInterest": 3000, "totalTradedVolume": 600, "impliedVolatility": 11.0},
                    "PE": {"openInterest": 1500, "totalTradedVolume": 300, "impliedVolatility": 12.5},
                },
            ],
        }
    )
    assert oc["available"] is True
    assert oc["pcr_oi"] == 1.0
    assert oc["atm_iv_skew"] == 1.5
    assert oc["max_pain_strike"] == 24000

    # 3. Monitor & new API endpoints
    client = TestClient(app)
    assert client.get("/api/v1/market/l2/GOLDBEES.NS/history").status_code == 200
    assert client.get("/api/v1/paper/monitor/status").status_code == 200
    EXECUTION_MONITOR.stop()


def test_meta_labeling_risk_guard_tca_and_derivatives_history(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from quant_alpha.api.app import app
    from quant_alpha.features.india_institutional import (
        get_india_derivatives_history,
        record_india_derivatives_snapshot,
    )
    from quant_alpha.models.meta_labeling import (
        compute_cost_cleared_meta_scores,
        compute_triple_barrier_labels,
    )
    from quant_alpha.paper.risk_guard import compute_execution_tca, evaluate_daily_kill_switch

    # 1. Triple-barrier labels
    close = pd.Series([100.0, 102.0, 104.0, 101.0, 97.0, 96.0, 98.0, 100.0])
    vol = pd.Series([0.015] * len(close))
    tb = compute_triple_barrier_labels(close, vol, horizon_bars=3, pt_mult=1.5, sl_mult=1.0)
    assert tb["tb_label"].iloc[0] == 1.0  # hits upper barrier 102.25 on bar +2 (104.0)

    # 2. Cost-cleared meta-labeling scores
    scores = compute_cost_cleared_meta_scores(np.array([0.05, 0.50]), np.array([0.50, 0.70]), round_trip_cost_pct=0.08)
    assert scores[1] > scores[0]
    assert 0.0 <= scores[0] <= 1.0 and 0.0 <= scores[1] <= 1.0

    # 3. Daily kill-switch
    ks_ok = evaluate_daily_kill_switch(100000.0, 99000.0, max_daily_drawdown_pct=2.0)
    ks_hit = evaluate_daily_kill_switch(100000.0, 97500.0, max_daily_drawdown_pct=2.0)
    assert ks_ok["triggered"] is False
    assert ks_hit["triggered"] is True and ks_hit["action"] == "PAUSE_TRADING"

    # 4. TCA calculation
    orders = pd.DataFrame(
        [{"ticker": "RELIANCE.NS", "side": "BUY", "qty": 10, "fill_price": 1000.0, "fee": 12.0, "status": "FILLED"}]
    )
    tca = compute_execution_tca(orders)
    assert tca["order_count"] == 1
    assert np.isclose(tca["avg_fee_bps"], 12.0)

    # 5. Derivatives SQLite history persistence
    db = tmp_path / "deriv.db"
    assert record_india_derivatives_snapshot("NIFTY", {"available": True, "underlying_value": 24000, "pcr_oi": 1.12}, db_path=db)
    hist = get_india_derivatives_history("NIFTY", db_path=db)
    assert len(hist) == 1 and hist[0]["pcr_oi"] == 1.12

    # 6. API endpoints smoke test
    client = TestClient(app)
    assert client.get("/api/v1/india/derivatives/history?symbol=NIFTY").status_code == 200
    assert client.get("/api/v1/paper/risk-guard?account_id=india_inr_desk").status_code == 200
    assert client.get("/api/v1/paper/tca?account_id=india_inr_desk").status_code == 200


def test_opening_gap_geo_shocks_news_db_and_multi_quote(tmp_path, monkeypatch) -> None:
    from quant_alpha.data import multi_quote
    from quant_alpha.features.shock_events import (
        classify_event_tags,
        compute_geopolitical_shock_features,
        get_news_event_history,
        record_news_events,
    )
    from quant_alpha.models.opening_gap import predict_next_opening_gap

    # 1. Overnight opening-gap predictor
    dates = pd.date_range("2025-01-01", periods=100, freq="B")
    rng = np.random.default_rng(11)
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.012, size=100))
    open_p = close * (1.0 + rng.normal(0.001, 0.004, size=100))
    df = pd.DataFrame(
        {
            "Open": open_p,
            "High": np.maximum(open_p, close) * 1.006,
            "Low": np.minimum(open_p, close) * 0.994,
            "Close": close,
            "Volume": rng.integers(100_000, 900_000, size=100).astype(float),
        },
        index=dates,
    )
    gap = predict_next_opening_gap(df, ticker="RELIANCE.NS")
    assert gap["available"] is True
    assert gap["direction"] in {"GAP UP", "GAP DOWN", "FLAT OPEN"}
    assert 0.0 <= gap["oos_direction_acc_pct"] <= 100.0

    # 2. Geopolitical shock features & event tagging
    shocks = compute_geopolitical_shock_features(df, ohlcv_map={"CL=F": df, "GC=F": df, "^VIX": df})
    for col in ("shock_ret_z20", "shock_jump_flag", "shock_vol_z20", "geo_stress_score"):
        assert col in shocks.columns
        assert np.isfinite(shocks[col].iloc[-1])

    assert "geopolitical" in classify_event_tags("War fears lift crude oil and gold prices")
    assert "regulatory_legal" in classify_event_tags("SEBI probe and executive arrest shake stock")

    # 3. SQLite news event history persistence
    db = tmp_path / "news.db"
    news_df = pd.DataFrame(
        [{"title": "Central bank rate cut sparks rally", "ticker": "NIFTYBEES.NS", "source": "TestRSS", "sentiment": 0.45}]
    )
    assert record_news_events(news_df, db_path=db) == 1
    hist = get_news_event_history(ticker="NIFTYBEES.NS", db_path=db)
    assert len(hist) == 1 and "macro_central_bank" in hist[0]["event_tags"]

    # 4. Multi-source quote consensus (mocked Groww + NSE + Yahoo)
    monkeypatch.setattr(
        multi_quote,
        "fetch_groww_l2_microstructure",
        lambda sym: {"connected": True, "last_price": 103.38},
    )
    monkeypatch.setattr(multi_quote, "_fetch_nse_equity_ltp", lambda sym: 103.40)
    monkeypatch.setattr(multi_quote, "fetch_live_quotes", lambda syms: {syms[0]: {"price": 103.39}})
    qc = multi_quote.fetch_multi_source_quote_consensus("GOLDBEES.NS")
    assert qc["verified"] is True
    assert qc["consensus_price"] == 103.39
    assert len(qc["sources_used"]) == 3


def test_regime_conditional_weights_and_champion_challenger_autotrain(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from quant_alpha.api.app import app
    from quant_alpha.models.autotrain import (
        compute_rolling_drift_status,
        evaluate_challenger_promotion,
        get_autotrain_history,
        record_autotrain_event,
    )
    from quant_alpha.models.ensemble import _learn_regime_conditional_weights

    # 1. Regime-conditional weighting adapts per regime
    rng = np.random.default_rng(42)
    n = 300
    target = rng.normal(0.0, 1.0, size=n)
    regime = np.array([0] * 150 + [2] * 150)
    # m1 tracks target in regime 0, m2 tracks target in regime 2
    m1 = np.where(regime == 0, target + rng.normal(0, 0.2, n), -target + rng.normal(0, 0.5, n))
    m2 = np.where(regime == 2, target + rng.normal(0, 0.2, n), -target + rng.normal(0, 0.5, n))
    oof = pd.DataFrame(
        {"target_vol_norm_ret": target, "regime_state": regime, "pred_vol_m1": m1, "pred_vol_m2": m2}
    )
    rw = _learn_regime_conditional_weights(oof, ["m1", "m2"], min_regime_rows=100)
    assert rw[0]["m1"] > rw[0]["m2"]
    assert rw[2]["m2"] > rw[2]["m1"]
    assert rw[0]["m2"] == 0.0 and rw[2]["m1"] == 0.0

    # 2. Champion-Challenger promotion gate
    champ = {"spearman_ic": 0.05, "sharpe": 0.90, "alpha_ann_pct": 4.0, "max_drawdown_pct": -10.0}
    better = {"spearman_ic": 0.08, "sharpe": 1.25, "alpha_ann_pct": 7.5, "max_drawdown_pct": -9.0}
    worse = {"spearman_ic": 0.09, "sharpe": 0.85, "alpha_ann_pct": 2.0, "max_drawdown_pct": -15.0}
    d_yes = evaluate_challenger_promotion(champ, better)
    d_no = evaluate_challenger_promotion(champ, worse)
    assert d_yes["promote"] is True and d_yes["verdict"] == "PROMOTE_CHALLENGER"
    assert d_no["promote"] is False and d_no["verdict"] == "KEEP_CHAMPION"

    # 3. Drift detector
    dr_wait = compute_rolling_drift_status(48.0, 54.0, sample_count=5, min_samples=20)
    dr_hit = compute_rolling_drift_status(46.0, 54.0, sample_count=30, min_samples=20, max_decay_pct=5.0)
    dr_ok = compute_rolling_drift_status(53.0, 54.0, sample_count=30, min_samples=20, max_decay_pct=5.0)
    assert dr_wait["retrain_recommended"] is False
    assert dr_hit["retrain_recommended"] is True and dr_hit["status"] == "DRIFT_DETECTED"
    assert dr_ok["retrain_recommended"] is False and dr_ok["status"] == "HEALTHY"

    # 4. SQLite persistence & API endpoint
    db = tmp_path / "auto.db"
    assert record_autotrain_event("next_day", d_yes, champ, better, db_path=db)
    hist = get_autotrain_history(horizon="next_day", db_path=db)
    assert len(hist) == 1 and hist[0]["promoted"] == 1
    client = TestClient(app)
    assert client.get("/api/v1/models/autotrain/status").status_code == 200
    assert client.post("/api/v1/models/autotrain/check?horizon=next_day").status_code == 200

    # 5. Backtest CSV export reads parquet cleanly (no 404 when leaderboard.parquet exists)
    from quant_alpha.config import ARTIFACTS_DIR

    if (ARTIFACTS_DIR / "next_day" / "leaderboard.parquet").exists():
        r_csv = client.get("/api/v1/backtest/export?horizon=next_day")
        assert r_csv.status_code == 200
        assert "Meta-Ensemble" in r_csv.text


def test_autotrain_retrain_promote_reject_and_hot_reload(tmp_path, monkeypatch) -> None:
    import types

    from fastapi.testclient import TestClient

    from quant_alpha.api.app import app
    from quant_alpha.backtest import engine as bt_mod
    from quant_alpha.data import macro_feed, market_feed
    from quant_alpha.features import pipeline as pipe_mod
    from quant_alpha.models import autotrain
    from quant_alpha.models import ensemble as ens_mod

    db = tmp_path / "auto_cycle.db"
    saved_calls = []
    reloaded = []

    monkeypatch.setattr(market_feed, "fetch_universe_ohlcv", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(macro_feed, "load_all_macro_series", lambda *a, **kw: pd.DataFrame())
    monkeypatch.setattr(pipe_mod, "build_universe_dataset", lambda *a, **kw: object())
    monkeypatch.setattr(
        ens_mod,
        "train_and_evaluate_walkforward",
        lambda *a, **kw: types.SimpleNamespace(oof_predictions=pd.DataFrame(), model_names=["m1"]),
    )
    monkeypatch.setattr(ens_mod, "save_ensemble_artifacts", lambda res: saved_calls.append(res))
    monkeypatch.setattr(autotrain, "_persist_backtest_outputs", lambda h, bt: None)

    champ_m = {"spearman_ic": 0.05, "sharpe": 0.90, "alpha_ann_pct": 4.0, "max_drawdown_pct": -10.0}
    monkeypatch.setattr(autotrain, "_load_champion_metrics", lambda h: champ_m)

    # Case 1: Weak Challenger -> MUST reject & NOT overwrite Champion
    weak_lb = pd.DataFrame(
        [{"strategy": "Meta-Ensemble (Blended)", "spearman_ic": 0.04, "sharpe": 0.70, "alpha_ann_pct": 1.0, "max_drawdown_pct": -14.0}]
    )
    monkeypatch.setattr(bt_mod, "run_backtest_comparison", lambda *a, **kw: types.SimpleNamespace(leaderboard=weak_lb))
    res_rej = autotrain.run_champion_challenger_retrain(
        horizon="next_day", on_promote=lambda h: reloaded.append(h), db_path=db
    )
    assert res_rej["promoted"] is False
    assert len(saved_calls) == 0 and len(reloaded) == 0

    # Case 2: Strong Challenger -> MUST promote, persist, and hot-reload
    strong_lb = pd.DataFrame(
        [{"strategy": "Meta-Ensemble (Blended)", "spearman_ic": 0.09, "sharpe": 1.45, "alpha_ann_pct": 8.5, "max_drawdown_pct": -8.0}]
    )
    monkeypatch.setattr(bt_mod, "run_backtest_comparison", lambda *a, **kw: types.SimpleNamespace(leaderboard=strong_lb))
    res_ok = autotrain.run_champion_challenger_retrain(
        horizon="next_day", on_promote=lambda h: reloaded.append(h), db_path=db
    )
    assert res_ok["promoted"] is True
    assert len(saved_calls) == 1 and reloaded == ["next_day"]

    client = TestClient(app)
    st = client.get("/api/v1/models/autotrain/status").json()
    assert "scheduler" in st and "scheduler_running" in st["scheduler"]
    assert "tune" in st["scheduler"] and "n_trials" in st["scheduler"]


def test_expanded_growth_universe_and_fresh_cache_ttls() -> None:
    from quant_alpha.config import UNIVERSES, EngineSettings

    growth = UNIVERSES["india_nifty100_growth"]
    assert len(growth) >= 100
    assert len(growth) == len(set(growth))
    assert "LTIM.NS" not in growth and "VARUNBEV.NS" not in growth
    assert "VBL.NS" in growth
    settings = EngineSettings()
    assert settings.cache_ttl_hours_daily <= 1.0
    assert settings.cache_ttl_hours_intraday <= 0.25


def test_audit_regression_news_history_and_drift_summary(tmp_path, monkeypatch) -> None:
    import importlib

    from fastapi.testclient import TestClient

    from quant_alpha.models import autotrain
    from quant_alpha.paper.ledger import PaperLedger

    app_mod = importlib.import_module("quant_alpha.api.app")
    monkeypatch.setattr(app_mod, "fetch_all_news", lambda *a, **kw: pd.DataFrame())
    client = TestClient(app_mod.create_app())
    r = client.get("/api/v1/news/history?limit=10")
    assert r.status_code == 200
    assert "events" in r.json()

    # Drift detector must read PaperLedger.get_summary(horizon_name=...)["hit_rate_pct"]
    monkeypatch.setattr(
        PaperLedger,
        "get_summary",
        lambda self, horizon_name=None: {
            "matured_count": 30,
            "active_matured_count": 30,
            "hit_rate_pct": 44.0,
        },
    )
    drift_res = autotrain.check_horizon_drift_and_log("next_day", db_path=tmp_path / "drift.db")
    assert drift_res["drift"]["sample_count"] == 30
    assert drift_res["drift"]["live_hit_rate_pct"] == 44.0


def test_pit_store_survivorship_free_and_no_lookahead(tmp_path) -> None:
    from quant_alpha.data.pit_store import PointInTimeStore

    store = PointInTimeStore(db_path=tmp_path / "pit.db")
    df = _synthetic_ohlcv(20, seed=7)
    n_rows = store.upsert_ohlcv("INFY.NS", df, source="yfinance")
    assert n_rows == 20

    cutoff = df.index[9].strftime("%Y-%m-%d")
    sub = store.get_ohlcv_as_of("INFY.NS", as_of_date=cutoff)
    assert len(sub) == 10
    assert sub.index.max() <= pd.Timestamp(cutoff)

    store.record_universe_membership("test_uni", ["INFY.NS", "OLDCO.NS"], effective_from="2020-01-01", effective_to="2022-12-31")
    store.record_universe_membership("test_uni", ["INFY.NS", "NEWCO.NS"], effective_from="2023-01-01")
    assert store.get_universe_as_of("test_uni", "2021-06-01") == ["INFY.NS", "OLDCO.NS"]
    assert store.get_universe_as_of("test_uni", "2024-06-01") == ["INFY.NS", "NEWCO.NS"]

    deliv = pd.DataFrame([{"ticker": "INFY.NS", "traded_qty": 100000, "delivery_qty": 55000, "delivery_pct": 55.0}])
    assert store.upsert_delivery_volume(deliv, trade_date="2026-12-28") == 1
    st = store.get_status()
    assert st["ohlcv_rows"] == 20 and st["delivery_rows"] == 1 and st["membership_rows"] == 4


def test_sector_universes_and_lgbm_rank_alpha_model() -> None:
    from quant_alpha.config import UNIVERSES
    from quant_alpha.models.zoo import MODEL_DISPLAY_NAMES, build_model_pair

    for u in ("india_it_leaders", "india_bullion_rates", "india_banking_fin", "india_auto_defense_infra"):
        assert u in UNIVERSES and len(UNIVERSES[u]) >= 10
    assert "lgbm_rank_alpha" in MODEL_DISPLAY_NAMES

    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(180, 8)), columns=[f"f{i}" for i in range(8)])
    y_reg = rng.normal(size=180)
    y_cls = (y_reg > 0).astype(int)
    reg, clf = build_model_pair("lgbm_rank_alpha", params={"n_estimators": 20, "min_child_samples": 10})
    reg.fit(X, y_reg)
    clf.fit(X, y_cls)
    assert len(reg.predict(X)) == 180
    proba = clf.predict_proba(X)
    assert proba.shape == (180, 2)


def test_auto_discover_alerts_mcp_and_new_routes(tmp_path) -> None:
    import importlib

    from fastapi.testclient import TestClient

    from quant_alpha.alerts import dispatch_alert, get_alerts_status
    from quant_alpha.features.auto_discover import discover_and_log_factors, list_discovered_factors
    from quant_alpha.mcp_server import handle_tool_call

    rng = np.random.default_rng(99)
    dates = np.repeat(pd.date_range("2025-01-01", periods=30, freq="B"), 8)
    tickers = np.tile([f"T{i}" for i in range(8)], 30)
    ret_5 = rng.normal(0, 0.02, size=len(dates))
    panel = pd.DataFrame(
        {
            "Timestamp": dates,
            "ticker": tickers,
            "ret_1": rng.normal(0, 0.01, size=len(dates)),
            "ret_5": ret_5,
            "ret_21": rng.normal(0, 0.04, size=len(dates)),
            "rv_21": np.abs(rng.normal(0.2, 0.05, size=len(dates))),
            "rsi_14": rng.uniform(25, 75, size=len(dates)),
            "target_vol_norm_ret": -0.6 * ret_5 + rng.normal(0, 0.01, size=len(dates)),
        }
    )
    disc_db = tmp_path / "disc.db"
    disc = discover_and_log_factors(panel, horizon="next_day", db_path=disc_db)
    assert disc["evaluated"] >= 4
    assert len(list_discovered_factors(horizon="next_day", db_path=disc_db)) == disc["evaluated"]

    alert_db = tmp_path / "alerts.db"
    res_alert = dispatch_alert("TEST_EVENT", "Smoke", "All systems nominal", db_path=alert_db)
    assert res_alert["mode"] in {"local_only", "telegram", "discord", "telegram,discord"}
    assert len(get_alerts_status(db_path=alert_db)["events"]) == 1

    uni_res = handle_tool_call("list_universes", {})
    assert "india_it_leaders" in uni_res["universes"]
    pg_res = handle_tool_call("get_passgate_status", {})
    assert "horizons" in pg_res

    app_mod = importlib.import_module("quant_alpha.api.app")
    client = TestClient(app_mod.create_app())
    assert client.get("/api/v1/data/pit/status").status_code == 200
    assert client.get("/api/v1/factors/discovered").status_code == 200
    assert client.get("/api/v1/alerts/status").status_code == 200


def test_tuner_cross_sectional_ic_and_infold_pruning() -> None:
    from quant_alpha.models.tuner import _cross_sectional_rank_ic, _select_fold_features

    rng = np.random.default_rng(12)
    dates = pd.Series(np.repeat(pd.date_range("2025-01-01", periods=10, freq="B"), 10))
    y = rng.normal(size=100)
    # Perfect cross-sectional ranking with date-shifted beta noise
    p_good = y + np.repeat(rng.normal(0, 0.2, size=10), 10)
    ic_good = _cross_sectional_rank_ic(y, p_good, dates)
    assert ic_good > 0.90

    X = pd.DataFrame(rng.normal(size=(100, 30)), columns=[f"feat_{i}" for i in range(30)])
    X["sig_classical_trend"] = y * 0.5
    sel = _select_fold_features(X, y, min_abs_ic=0.05, min_keep=10)
    assert "sig_classical_trend" in sel
    assert len(sel) >= 10


def test_record_news_events_extracts_sentiment_score(tmp_path) -> None:
    from quant_alpha.features.shock_events import get_news_event_history, record_news_events

    db_path = tmp_path / "news_history.db"
    df = pd.DataFrame(
        [
            {
                "published_at": "2026-12-30T10:00:00Z",
                "ticker": "RELIANCE.NS",
                "source": "TestWire",
                "title": "Reliance wins major renewable energy contract",
                "sentiment_score": 0.72,
            },
            {
                "published_at": "2026-12-30T11:00:00Z",
                "ticker": "INFY.NS",
                "source": "TestWire",
                "title": "Infosys faces regulatory probe",
                "sentiment": -0.55,
            },
            {
                "published_at": "2026-12-30T12:00:00Z",
                "ticker": "MACRO",
                "source": "TestWire",
                "title": "Central bank rate decision unchanged",
                "sentiment_score": float("nan"),
                "compound": 0.15,
            },
            {
                "published_at": "2026-12-30T13:00:00Z",
                "ticker": "TCS.NS",
                "source": "TestWire",
                "title": "TCS guidance surge",
                "sentiment_score": 1.8,
            },
        ]
    )
    inserted = record_news_events(df, db_path=db_path)
    assert inserted == 4

    rows = get_news_event_history(limit=10, db_path=db_path)
    by_ticker = {r["ticker"]: r["sentiment"] for r in rows}
    assert by_ticker["RELIANCE.NS"] == pytest.approx(0.72)
    assert by_ticker["INFY.NS"] == pytest.approx(-0.55)
    assert by_ticker["MACRO"] == pytest.approx(0.15)
    assert by_ticker["TCS.NS"] == pytest.approx(1.0)


def test_esg_store_and_causal_alignment(tmp_path) -> None:
    from quant_alpha.data.esg_feed import ESGStore, build_causal_esg_features

    store = ESGStore(db_path=tmp_path / "esg.db")
    n = store.upsert_ratings(
        [
            {
                "ticker": "RELIANCE.NS",
                "as_of_date": "2026-12-20",
                "env_score": 25.0,
                "soc_score": 18.0,
                "gov_score": 12.0,
                "total_score": 55.0,
                "controversy_level": 2.0,
            }
        ],
        source="test",
    )
    assert n == 1
    assert store.status()["n_rows"] == 1

    idx = pd.date_range("2026-12-18", periods=6, freq="D")
    feats = build_causal_esg_features("RELIANCE.NS", idx, store.load_dataframe(), publication_lag_days=1)
    # Must be 0.0 before publication_lag_days (+1 day -> 2026-12-21)
    assert feats.loc["2026-12-20", "esg_total_score"] == pytest.approx(0.0)
    assert feats.loc["2026-12-21", "esg_total_score"] == pytest.approx(55.0)
    assert feats.loc["2026-12-22", "esg_gov_score"] == pytest.approx(12.0)


def test_historical_news_causal_lag_and_features() -> None:
    from quant_alpha.data.historical_news_feed import build_causal_news_features

    idx = pd.date_range("2026-12-21", periods=5, freq="D")
    news_df = pd.DataFrame(
        [
            {
                "published_at": "2026-12-22T12:00:00Z",
                "ticker": "INFY.NS",
                "sentiment": 0.80,
                "event_tags": "geopolitical",
            }
        ]
    )
    feats = build_causal_news_features("INFY.NS", idx, news_df, lag_bars=1)
    # News on Dec 22 must NOT leak onto Dec 22; it appears on Dec 23
    assert feats.loc["2026-12-22", "sent_score_1d"] == pytest.approx(0.0)
    assert feats.loc["2026-12-23", "sent_score_1d"] == pytest.approx(0.80)
    assert feats.loc["2026-12-23", "news_shock_flag"] == pytest.approx(1.0)
    assert feats.loc["2026-12-23", "geo_event_flag"] == pytest.approx(1.0)


def test_sqlite_wal_slippage_and_archive_api(tmp_path) -> None:
    import importlib

    from fastapi.testclient import TestClient

    from quant_alpha.db import connect_sqlite
    from quant_alpha.paper.ledger import PaperLedger
    from quant_alpha.paper.simulator import PaperBrokerSimulator

    db_file = tmp_path / "wal_check.db"
    with connect_sqlite(db_file) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert str(mode).lower() == "wal"

    sim = PaperBrokerSimulator(db_path=tmp_path / "sim.db")
    slip = sim.estimate_liquidity_slippage_bps(order_notional=100000, avg_daily_value=10000000)
    assert slip > 2.5
    prev_hi = sim.preview_order(
        "india_inr_desk", "RELIANCE.NS", "BUY", 10, 1000.0, apply_slippage=True, avg_daily_value=100000.0
    )
    prev_lo = sim.preview_order(
        "india_inr_desk", "RELIANCE.NS", "BUY", 10, 1000.0, apply_slippage=True, avg_daily_value=100000000.0
    )
    assert prev_hi.valid and prev_lo.valid
    assert prev_hi.price > prev_lo.price
    snap = sim.record_equity_snapshot("india_inr_desk")
    assert snap["account_id"] == "india_inr_desk"
    assert len(sim.get_equity_history("india_inr_desk")) == 1

    ledger = PaperLedger(db_path=tmp_path / "ledger.db")
    assert ledger.get_prediction_archive(limit=10) == []

    app_mod = importlib.import_module("quant_alpha.api.app")
    client = TestClient(app_mod.create_app())
    assert client.get("/api/v1/data/esg/status").status_code == 200
    assert client.get("/api/v1/predictions/archive").status_code == 200
    assert client.get("/api/v1/paper/equity-history").status_code == 200


def test_2026_upgrades_rank_loss_finbert_fallback_and_patch_seq() -> None:
    from quant_alpha.features.sentiment import benchmark_sentiment_backends, score_news_dataframe
    from quant_alpha.models.patch_seq import PatchTemporalRegressor
    from quant_alpha.models.rank_loss import compute_rank_position_weights, compute_top_bottom_spread

    # 1. U-shaped rank-position weights emphasize head & tail stocks symmetrically
    ts = np.repeat(pd.date_range("2026-01-01", periods=2, freq="B"), 10)
    y = np.tile(np.linspace(-0.05, 0.05, 10), 2)
    w = compute_rank_position_weights(y, ts, tail_boost=2.0, min_weight=0.5)
    assert w.shape == y.shape
    assert w[0] > w[4] and w[9] > w[5]
    assert np.isclose(w[0], w[9], atol=1e-9)
    assert np.isclose(w[1], w[8], atol=1e-9)
    assert np.isclose(np.mean(w[:10]), 1.0, atol=1e-6)

    spread = compute_top_bottom_spread(y, y, ts, quantile=0.2, min_cross_section=8)
    assert spread["mean_spread"] > 0.0
    assert spread["positive_date_pct"] == 100.0

    # 2. Sentiment backend handles missing summary column, finbert fallback, and benchmark helper
    news_df = pd.DataFrame([{"title": "Reliance surges after record earnings beat"}])
    scored_v = score_news_dataframe(news_df, backend="vader")
    scored_fb = score_news_dataframe(news_df, backend="auto")
    assert scored_v["sentiment_backend"].iloc[0] == "vader_lexicon"
    assert scored_fb["sentiment_score"].iloc[0] > 0.0
    bm = benchmark_sentiment_backends(news_df)
    assert bm["n_rows"] == 1

    # 3. PatchTST-inspired temporal regressor isolates multi-asset groups with zero cross-asset bleed
    from quant_alpha.models.patch_seq import build_temporal_patch_features

    X_grp = np.array([[100.0], [100.0], [1.0], [1.0]])
    g_ids = np.array(["A", "A", "B", "B"])
    patched = build_temporal_patch_features(X_grp, patch_sizes=(5,), group_ids=g_ids)
    assert np.isclose(patched[2, 1], 1.0, atol=1e-9)  # Asset B must NOT inherit Asset A's 100.0

    rng = np.random.default_rng(7)
    X = rng.normal(size=(80, 6))
    y_reg = 0.4 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(scale=0.1, size=80)
    reg = PatchTemporalRegressor(alpha=10.0)
    reg.fit(X[:60], y_reg[:60], sample_weight=np.ones(60), group_ids=np.repeat(["A", "B"], 30))
    preds = reg.predict(X[60:], group_ids=np.repeat(["A", "B"], 10))
    assert preds.shape == (20,)
    assert np.all(np.isfinite(preds))


def test_fundamentals_store_edge_scorecard_and_screener(tmp_path) -> None:
    import importlib

    from fastapi.testclient import TestClient

    from quant_alpha.data.fundamentals_feed import FundamentalsStore, compute_edge_scorecard
    from quant_alpha.screener import run_screener

    store = FundamentalsStore(db_path=tmp_path / "fund.db")
    store.upsert(
        {
            "ticker": "INFY.NS",
            "sector": "Technology",
            "pe_trailing": 21.0,
            "roe_pct": 30.0,
            "debt_to_equity": 10.0,
            "profit_margin_pct": 19.0,
            "revenue_growth_pct": 16.0,
            "beta": 0.9,
            "dividend_yield_pct": 2.2,
        }
    )
    store.upsert(
        {
            "ticker": "WEAK.NS",
            "sector": "Industrial",
            "pe_trailing": 85.0,
            "roe_pct": 3.0,
            "debt_to_equity": 220.0,
            "profit_margin_pct": -2.0,
            "revenue_growth_pct": -5.0,
            "beta": 1.6,
            "dividend_yield_pct": 0.0,
        }
    )
    infy_card = compute_edge_scorecard(store.get("INFY.NS") or {}, ml_prob_up_pct=58.0)
    weak_card = compute_edge_scorecard(store.get("WEAK.NS") or {}, ml_prob_up_pct=42.0)
    assert infy_card["edge_score"] > weak_card["edge_score"]
    assert infy_card["tier"] == "Strong"

    res = run_screener(preset="quality_compounders", store=store)
    assert res["matched_count"] == 1
    assert res["results"][0]["ticker"] == "INFY.NS"

    app_mod = importlib.import_module("quant_alpha.api.app")
    client = TestClient(app_mod.create_app())
    assert client.get("/api/v1/screener?preset=quality_compounders").status_code == 200


def test_institutional_tearsheet_quantiles_cvar_and_api() -> None:
    import importlib

    from fastapi.testclient import TestClient

    from quant_alpha.backtest.tearsheet import (
        compute_quantile_buckets,
        compute_rolling_rank_ic,
        compute_tail_risk_metrics,
    )

    rng = np.random.default_rng(42)
    dates = np.repeat(pd.date_range("2025-01-01", periods=25, freq="B"), 12)
    pred = rng.normal(size=len(dates))
    ret = 0.015 * pred + rng.normal(scale=0.005, size=len(dates))
    df = pd.DataFrame({"Timestamp": dates, "pred_ret_ensemble": pred, "target_fwd_ret": ret})

    q_res = compute_quantile_buckets(df, bars_per_year=252)
    assert len(q_res["buckets"]) == 5
    assert q_res["monotonic"] is True
    assert q_res["long_short_spread_bps"] > 0

    roll = compute_rolling_rank_ic(df, window_dates=10)
    assert len(roll) > 0
    assert roll[-1]["rolling_ic"] > 0.5

    tail = compute_tail_risk_metrics(ret)
    assert tail["cvar_99_pct"] <= tail["cvar_95_pct"] <= tail["var_95_pct"]

    app_mod = importlib.import_module("quant_alpha.api.app")
    client = TestClient(app_mod.create_app())
    assert client.get("/api/v1/research/tearsheet?horizon=next_day").status_code == 200


def test_resilience_circuit_breaker_and_api() -> None:
    import importlib

    from fastapi.testclient import TestClient

    from quant_alpha.resilience import CircuitBreaker, call_with_resilience

    cb = CircuitBreaker("test_cb", failure_threshold=2, cooldown_sec=60.0)
    assert not cb.is_open()
    cb.record_failure("boom1")
    assert not cb.is_open()
    cb.record_failure("boom2")
    assert cb.is_open()
    assert cb.status()["state"] == "OPEN"
    cb.record_success()
    assert not cb.is_open()
    assert cb.status()["state"] == "CLOSED"

    calls = {"n": 0}

    def _flaky():
        calls["n"] += 1
        if calls["n"] < 2:
            raise ConnectionError("transient")
        return "ok"

    assert call_with_resilience("unit_flaky", _flaky, max_attempts=3, base_delay_sec=0.01) == "ok"
    assert calls["n"] == 2

    def _always_fail():
        raise TimeoutError("down")

    assert call_with_resilience("unit_down", _always_fail, fallback=lambda: "cached", max_attempts=2, base_delay_sec=0.01) == "cached"

    app_mod = importlib.import_module("quant_alpha.api.app")
    client = TestClient(app_mod.create_app())
    assert client.get("/api/v1/system/circuits").status_code == 200
    assert client.get("/api/v1/system/readiness").status_code == 200


def test_ledger_horizon_scoped_summary_and_drift(tmp_path) -> None:
    from quant_alpha.models.autotrain import check_horizon_drift_and_log
    from quant_alpha.paper.ledger import PaperLedger

    ledger = PaperLedger(db_path=tmp_path / "scoped_ledger.db")
    with ledger._connect() as conn:
        for idx, (h, status, direction, correct) in enumerate(
            [
                ("next_day", "MATURED", 1, 1),
                ("next_day", "MATURED", 1, 0),
                ("swing", "MATURED", 1, 1),
                ("next_day", "MATURED", 0, None),
            ]
        ):
            conn.execute(
                """
                INSERT INTO paper_predictions (
                    logged_at_utc, ticker, horizon_name, forecast_horizon,
                    as_of_timestamp, entry_price, verdict, direction,
                    quant_expected_ret_pct, composite_expected_ret_pct,
                    prob_up_pct, model_agreement_pct, suggested_allocation_pct,
                    stop_loss_price, take_profit_price, garch_ann_vol_pct,
                    regime_label, news_sentiment, cost_hurdle_pct, model_preds_json,
                    status, actual_asset_ret_pct, direction_correct,
                    net_strategy_ret_pct, risk_managed_ret_pct
                ) VALUES (?, ?, ?, 1, ?, 100.0, 'BULLISH', ?, 1.0, 1.0, 55.0, 75.0, 10.0,
                          95.0, 110.0, 20.0, 'Calm', 0.0, 0.2, '[]', ?, 1.0, ?, 0.8, 0.8)
                """,
                (
                    "2026-12-30 10:00:00",
                    f"T{idx}.NS",
                    h,
                    f"2026-12-{20 + idx} 00:00:00",
                    direction,
                    status,
                    correct,
                ),
            )

    all_sum = ledger.get_summary()
    nd_sum = ledger.get_summary(horizon_name="next_day")
    sw_sum = ledger.get_summary(horizon_name="swing")

    assert all_sum["matured_count"] == 4
    assert all_sum["active_matured_count"] == 3
    assert nd_sum["matured_count"] == 3
    assert nd_sum["active_matured_count"] == 2
    assert nd_sum["hit_rate_pct"] == 50.0
    assert sw_sum["matured_count"] == 1
    assert sw_sum["active_matured_count"] == 1
    assert sw_sum["hit_rate_pct"] == 100.0

    drift_res = check_horizon_drift_and_log(horizon="next_day", db_path=tmp_path / "at.db")
    assert drift_res["drift"]["scope_horizon"] == "next_day"
    assert "total_matured_count" in drift_res["drift"]


def test_live_news_esg_proxy_ingestion(tmp_path) -> None:
    from quant_alpha.data.esg_feed import (
        ESGStore,
        compute_live_news_esg_proxy,
        ingest_live_news_esg_proxy,
    )

    sample = pd.DataFrame(
        [
            {
                "ticker": "INFY.NS",
                "title": "Infosys achieves net zero renewable solar milestone",
                "summary": "Strong sustainability progress reported",
                "sentiment_score": 0.75,
            },
            {
                "ticker": "TCS.NS",
                "title": "TCS faces SEBI investigation and governance lawsuit penalty",
                "summary": "Regulatory audit underway",
                "sentiment_score": -0.80,
            },
            {
                "ticker": "MACRO",
                "title": "Carbon emissions tariff debate continues globally",
                "summary": "",
                "sentiment_score": -0.30,
            },
        ]
    )
    records = compute_live_news_esg_proxy(sample, as_of_date="2027-01-01")
    by_ticker = {r["ticker"]: r for r in records}
    assert "MACRO" not in by_ticker
    assert by_ticker["INFY.NS"]["source"] == "live_news_proxy"
    assert by_ticker["INFY.NS"]["env_score"] > 50.0
    assert by_ticker["INFY.NS"]["controversy_level"] == 0.0
    assert by_ticker["TCS.NS"]["gov_score"] < 50.0
    assert by_ticker["TCS.NS"]["controversy_level"] > 0.0

    store = ESGStore(db_path=tmp_path / "esg_proxy.db")
    upserted = ingest_live_news_esg_proxy(sample, as_of_date="2027-01-01", store=store)
    assert upserted == 2
    st = store.status()
    assert st["n_rows"] == 2
    assert st["sources"][0]["source"] == "live_news_proxy"


def test_causal_news_mixed_timestamps_and_sentiment_coalesce() -> None:
    from quant_alpha.data.historical_news_feed import build_causal_news_features

    mixed_df = pd.DataFrame(
        [
            {
                "published_at": "2026-12-30 16:10:00",
                "ticker": "NVDA",
                "sentiment": 0.65,
                "sentiment_score": np.nan,
                "event_tags": "",
                "title": "Live headline",
            },
            {
                "published_at": "2024-06-10",
                "ticker": "NVDA",
                "sentiment": np.nan,
                "sentiment_score": -0.70,
                "event_tags": "regulatory_legal",
                "title": "Historical 2024 headline",
            },
        ]
    )
    idx = pd.to_datetime(["2024-06-10", "2024-06-11", "2026-12-30", "2026-12-31"])
    feat = build_causal_news_features("NVDA", idx, mixed_df, lag_bars=1)
    # 2024-06-10 negative sentiment must appear strictly lagged on 2024-06-11
    assert feat.loc[pd.Timestamp("2024-06-10"), "sent_score_1d"] == 0.0
    assert feat.loc[pd.Timestamp("2024-06-11"), "sent_score_1d"] == pytest.approx(-0.70)
    assert feat.loc[pd.Timestamp("2024-06-11"), "reg_event_flag"] == 1.0
    # 2026-12-30 positive sentiment must appear strictly lagged on 2026-12-31
    assert feat.loc[pd.Timestamp("2026-12-31"), "sent_score_1d"] == pytest.approx(0.65)












