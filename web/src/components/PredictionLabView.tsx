import { useEffect, useState } from "react";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { getChartPalette, useIsDarkTheme } from "../theme";

interface Props {
  horizon: string;
}

export function PredictionLabView({ horizon }: Props) {
  const isDark = useIsDarkTheme();
  const pal = getChartPalette(isDark);
  const [oofRows, setOofRows] = useState<Array<Record<string, string | number>>>([]);
  const [holdoutRows, setHoldoutRows] = useState<Array<Record<string, string | number>>>([]);
  const [calCurve, setCalCurve] = useState<
    Array<{ bin: string; mean_pred_prob: number; actual_freq: number; count: number }>
  >([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    setError(null);
    api
      .getPredictionsLab(horizon)
      .then((res) => {
        setOofRows(res.oof_metrics ?? []);
        setHoldoutRows(res.holdout_metrics ?? []);
        setCalCurve(res.calibration_curve ?? []);
      })
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false));
  }, [horizon]);

  const renderTable = (title: string, rows: Array<Record<string, string | number>>) => (
    <div className="panel">
      <h3>{title}</h3>
      {rows.length === 0 ? (
        <div className="empty-state">No evaluation rows available for this split.</div>
      ) : (
        <div className="table-wrap">
          <table className="data-table" aria-label={title}>
            <thead>
              <tr>
                <th>Model</th>
                <th className="num">MAE %</th>
                <th className="num">RMSE %</th>
                <th className="num">Rank IC</th>
                <th className="num">Hit %</th>
                <th className="num">Hit Edge %</th>
                <th className="num">ROC-AUC</th>
                <th className="num">Brier</th>
                <th className="num">LogLoss</th>
                <th className="num">ECE</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={String(r.model)}>
                  <td className="mono">{String(r.model)}</td>
                  <td className="num">{Number(r.mae_pct).toFixed(3)}</td>
                  <td className="num">{Number(r.rmse_pct).toFixed(3)}</td>
                  <td className={`num ${Number(r.spearman_ic) > 0 ? "up" : "down"}`}>
                    {Number(r.spearman_ic).toFixed(4)}
                  </td>
                  <td className="num">{Number(r.hit_rate_pct).toFixed(2)}%</td>
                  <td className={`num ${Number(r.hit_edge_pct) > 0 ? "up" : "down"}`}>
                    {Number(r.hit_edge_pct) >= 0 ? "+" : ""}
                    {Number(r.hit_edge_pct).toFixed(2)}%
                  </td>
                  <td className="num">{Number(r.roc_auc).toFixed(4)}</td>
                  <td className="num">{Number(r.brier).toFixed(4)}</td>
                  <td className="num">{Number(r.log_loss).toFixed(4)}</td>
                  <td className="num">{Number(r.ece).toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );

  return (
    <div className="stack">
      {loading && <div className="empty-state">Loading prediction laboratory metrics...</div>}
      {error && <div className="error-banner">{error}</div>}

      {!loading && !error && (
        <>
          {renderTable(`Walk-Forward OOF Evaluation (${horizon})`, oofRows)}
          {renderTable(`Untouched Final Holdout Evaluation (${horizon})`, holdoutRows)}

          {calCurve.length > 0 && (
            <div className="panel">
              <h3>Probability Calibration Reliability Curve (Meta-Ensemble OOF)</h3>
              <p className="muted">
                Compares predicted P(Up) against actual empirical up-bar frequency across 10 probability bins.
              </p>
              <div style={{ width: "100%", height: 280 }}>
                <ResponsiveContainer>
                  <LineChart data={calCurve}>
                    <CartesianGrid strokeDasharray="3 3" stroke={pal.grid} />
                    <XAxis dataKey="bin" stroke={pal.tick} />
                    <YAxis stroke={pal.tick} domain={[0, 100]} unit="%" />
                    <Tooltip
                      contentStyle={{ backgroundColor: pal.tooltipBg, border: `1px solid ${pal.tooltipBorder}`, color: pal.tooltipText, borderRadius: 8 }}
                      itemStyle={{ color: pal.tooltipText }}
                      labelStyle={{ color: pal.tooltipText, fontWeight: 600 }}
                      cursor={{ fill: "rgba(148, 163, 184, 0.14)" }}
                    />
                    <Legend />
                    <Line type="monotone" dataKey="mean_pred_prob" name="Predicted Prob %" stroke={pal.accent} strokeWidth={2} />
                    <Line type="monotone" dataKey="actual_freq" name="Actual Up Freq %" stroke={pal.green} strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
