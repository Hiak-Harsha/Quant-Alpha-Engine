"""Auto-sync README.md out-of-sample benchmark tables directly from artifacts/*/leaderboard.parquet."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
README_PATH = PROJECT_ROOT / "README.md"

START_MARKER = "<!-- BENCHMARKS:START -->"
END_MARKER = "<!-- BENCHMARKS:END -->"
HORIZONS = ("intraday", "next_day", "swing", "longterm")
TOP_STRATEGIES = (
    "ElasticNet / Logistic Baseline",
    "Classical Multi-Signal Quant",
    "ExtraTrees Ensemble",
    "XGBoost (Depth-wise GBDT)",
    "LightGBM (Leaf-wise GBDT)",
    "HistGBDT (Regularized Binned)",
    "Meta-Ensemble (Blended)",
    "Buy & Hold (Equal Weight)",
)


def _fmt(val: object, digits: int = 2, suffix: str = "", signed: bool = False) -> str:
    try:
        num = float(val)
        if not pd.notna(num):
            return "—"
    except Exception:
        return "—"
    fmt_spec = f"+.{digits}f" if signed else f".{digits}f"
    return f"{num:{fmt_spec}}{suffix}"


def build_benchmark_markdown(artifacts_dir: Path = ARTIFACTS_DIR) -> str:
    """Render truthful markdown benchmark tables from saved parquet artifacts."""
    lines: List[str] = []
    total_models = 0
    total_passed = 0

    for idx, h in enumerate(HORIZONS, start=1):
        lb_path = artifacts_dir / h / "leaderboard.parquet"
        meta_path = artifacts_dir / h / "metadata.json"
        if not lb_path.exists():
            lines.append(f"### {idx}. `{h}`\n_No saved leaderboard artifact found._\n")
            continue

        df = pd.read_parquet(lb_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        non_bench = df[~df["strategy"].str.contains("Buy & Hold", na=False)]
        total_models += len(non_bench)
        total_passed += int(non_bench["gate_passed"].fillna(False).sum()) if "gate_passed" in non_bench.columns else 0

        oof_n = meta.get("n_oof_rows", "?")
        hold_n = meta.get("n_holdout_rows", "?")
        feat_n = meta.get("n_features", "?")
        tuned_any = any(bool(v) for v in (meta.get("tuned_params") or {}).values())
        tune_label = "Optuna-tuned" if tuned_any else "default/untuned"

        lines.append(
            f"### {idx}. `{h}` (`{oof_n}` OOF / `{hold_n}` holdout rows, `{feat_n}` features, {tune_label})"
        )
        lines.append(
            "| Strategy | Rank IC | Hit % (Base %) | Hit Edge % | Return % | Sharpe | Alpha %/yr | HAC t | DSR | Max DD % | Verdict |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")

        show = df[df["strategy"].isin(TOP_STRATEGIES)].copy()
        if show.empty:
            show = df.head(6).copy()
        show = show.sort_values("sharpe", ascending=False)

        for _, row in show.iterrows():
            strat = str(row.get("strategy", "Unknown"))
            ic = _fmt(row.get("spearman_ic"), 4)
            hit = _fmt(row.get("hit_rate_pct"), 2, "%")
            base = _fmt(row.get("always_long_hit_pct"), 2, "%")
            edge = _fmt(row.get("hit_edge_pct"), 2, "%", signed=True)
            ret = _fmt(row.get("total_return_pct"), 2, "%", signed=True)
            sharpe = _fmt(row.get("sharpe"), 3)
            alpha = _fmt(row.get("alpha_ann_pct"), 2, "%", signed=True)
            hac = _fmt(row.get("hac_t_stat"), 3)
            dsr = _fmt(row.get("dsr_prob"), 4)
            dd = _fmt(row.get("max_drawdown_pct"), 2, "%")
            verdict = str(row.get("edge_verdict", "—"))
            lines.append(
                f"| **{strat}** | {ic} | {hit} ({base}) | {edge} | {ret} | {sharpe} | {alpha} | {hac} | {dsr} | {dd} | {verdict} |"
            )
        lines.append("")

    header = [
        f"> **Auto-synced from `artifacts/*/leaderboard.parquet`** via `scripts/sync_readme_benchmarks.py` "
        f"— PassGate cleared: **`{total_passed} / {total_models}`** model-horizon runs.",
        "",
    ]
    return "\n".join(header + lines).rstrip() + "\n"


def sync_readme(check_only: bool = False) -> int:
    """Replace benchmark block in README.md between markers."""
    content = README_PATH.read_text(encoding="utf-8")
    if START_MARKER not in content or END_MARKER not in content:
        print(f"ERROR: Missing {START_MARKER} / {END_MARKER} markers in {README_PATH}", file=sys.stderr)
        return 1

    before, rest = content.split(START_MARKER, 1)
    _, after = rest.split(END_MARKER, 1)
    generated = build_benchmark_markdown()
    updated = f"{before}{START_MARKER}\n{generated}{END_MARKER}{after}"

    if check_only:
        if updated != content:
            print("DRIFT DETECTED: README.md benchmarks do not match artifacts/*/leaderboard.parquet", file=sys.stderr)
            return 1
        print("OK: README.md benchmarks match saved artifacts.")
        return 0

    README_PATH.write_text(updated, encoding="utf-8")
    print(f"Updated {README_PATH} from {ARTIFACTS_DIR}/*/leaderboard.parquet")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync README.md benchmark tables from saved parquet artifacts.")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if README.md is out of sync.")
    args = parser.parse_args()
    return sync_readme(check_only=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
