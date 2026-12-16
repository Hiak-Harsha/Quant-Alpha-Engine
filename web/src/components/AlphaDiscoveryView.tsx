import { useEffect, useState } from "react";
import { api } from "../api";

interface Props {
  horizon: string;
}

type FactorRow = {
  feature: string;
  category: string;
  mean_ic: number;
  ic_std: number;
  ic_ir: number;
  positive_ic_pct: number;
  turnover_proxy: number;
  missing_pct: number;
  status: string;
  n_timestamps: number;
};

export function AlphaDiscoveryView({ horizon }: Props) {
  const [factors, setFactors] = useState<FactorRow[]>([]);
  const [shapTop, setShapTop] = useState<Array<{ feature: string; mean_abs_shap: number }>>([]);
  const [filterCat, setFilterCat] = useState("ALL");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    setError(null);
    api
      .getFactorsRegistry(horizon)
      .then((res) => {
        setFactors(res.factors ?? []);
        setShapTop(res.shap_top ?? []);
      })
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false));
  }, [horizon]);

  const categories = ["ALL", ...Array.from(new Set(factors.map((f) => f.category)))];
  const visible = filterCat === "ALL" ? factors : factors.filter((f) => f.category === filterCat);

  const badgeClass = (status: string) => {
    if (status === "STRONG_EVIDENCE") return "badge-bull";
    if (status === "MODERATE_EVIDENCE") return "badge-live";
    if (status === "DATA_QUALITY_FAILURE") return "badge-bear";
    return "badge-neut";
  };

  return (
    <div className="stack">
      <div className="panel">
        <div className="panel-head">
          <div>
            <h3>Alpha Factor Evidence Registry ({horizon})</h3>
            <p className="muted">
              Out-of-fold Spearman Rank IC, Information Ratio (IC IR), sign stability, and turnover proxy. Factors are
              classified by empirical evidence — never by in-sample fit alone.
            </p>
          </div>
          <select value={filterCat} onChange={(e) => setFilterCat(e.target.value)}>
            {categories.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>

        {loading && <div className="empty-state">Evaluating factor evidence...</div>}
        {error && <div className="error-banner">{error}</div>}
        {!loading && !error && visible.length === 0 && (
          <div className="empty-state">
            No factor evidence records available. Train a walk-forward model bundle for &ldquo;{horizon}&rdquo; first.
          </div>
        )}

        {visible.length > 0 && (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Feature</th>
                  <th>Category</th>
                  <th className="num">Mean IC</th>
                  <th className="num">IC IR</th>
                  <th className="num">Pos IC %</th>
                  <th className="num">Turnover</th>
                  <th className="num">Bars</th>
                  <th>Evidence Status</th>
                </tr>
              </thead>
              <tbody>
                {visible.map((f) => (
                  <tr key={f.feature}>
                    <td className="mono">{f.feature}</td>
                    <td>{f.category}</td>
                    <td className={`num ${f.mean_ic > 0 ? "up" : f.mean_ic < 0 ? "down" : ""}`}>
                      {f.mean_ic >= 0 ? "+" : ""}
                      {f.mean_ic.toFixed(4)}
                    </td>
                    <td className="num">{f.ic_ir.toFixed(3)}</td>
                    <td className="num">{f.positive_ic_pct.toFixed(1)}%</td>
                    <td className="num">{f.turnover_proxy.toFixed(3)}</td>
                    <td className="num">{f.n_timestamps}</td>
                    <td>
                      <span className={`badge ${badgeClass(f.status)}`}>{f.status}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {shapTop.length > 0 && (
        <div className="panel">
          <h3>Top Global SHAP Attribution (Model Behavior, Not Causality)</h3>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Feature</th>
                  <th className="num">Mean |SHAP|</th>
                </tr>
              </thead>
              <tbody>
                {shapTop.slice(0, 15).map((s) => (
                  <tr key={s.feature}>
                    <td className="mono">{s.feature}</td>
                    <td className="num">{Number(s.mean_abs_shap).toFixed(5)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
