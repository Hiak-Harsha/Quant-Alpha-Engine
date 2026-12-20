import { useEffect, useState } from "react";
import { api } from "../api";

interface Props {
  horizon: string;
}

export function ModelObservatoryView({ horizon }: Props) {
  const [entries, setEntries] = useState<Array<Record<string, unknown>>>([]);
  const [bundles, setBundles] = useState<Array<Record<string, unknown>>>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    setError(null);
    api
      .getModelsRegistry(horizon)
      .then((res) => {
        setEntries(res.entries ?? []);
        setBundles(res.active_bundles ?? []);
      })
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false));
  }, [horizon]);

  return (
    <div className="stack">
      <div className="panel">
        <h3>Active Trained Model Bundles ({horizon})</h3>
        <p className="muted">
          Persisted walk-forward ensemble artifacts, OOF/holdout row counts, and feature counts. Models must pass
          pre-registered PassGate thresholds before live directional deployment.
        </p>
        {loading && <div className="empty-state">Loading model registry...</div>}
        {error && <div className="error-banner">{error}</div>}
        {!loading && bundles.length === 0 && (
          <div className="empty-state">No trained artifact metadata found for &ldquo;{horizon}&rdquo;.</div>
        )}
        {bundles.length > 0 && (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Horizon</th>
                  <th>Status</th>
                  <th className="num">OOF Rows</th>
                  <th className="num">Holdout Rows</th>
                  <th className="num">Features</th>
                  <th>Model Families</th>
                </tr>
              </thead>
              <tbody>
                {bundles.map((b, i) => (
                  <tr key={i}>
                    <td className="mono">{String(b.horizon_name ?? b.horizon)}</td>
                    <td>
                      <span className="badge badge-live">{String(b.status ?? "TRAINED")}</span>
                    </td>
                    <td className="num">{String(b.n_oof_rows ?? 0)}</td>
                    <td className="num">{String(b.n_holdout_rows ?? 0)}</td>
                    <td className="num">{String(b.n_features ?? 0)}</td>
                    <td className="mono">
                      {Array.isArray(b.model_names) ? b.model_names.join(", ") : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {bundles.length > 0 && (
        <div className="panel">
          <h3>Ensemble Health &amp; Drift Summary</h3>
          <div className="kpi-grid">
            <div className="metric-card">
              <div className="metric-label">Active Bundles</div>
              <div className="metric-value num">{bundles.length}</div>
              <div className="metric-sub muted">Horizon: {horizon}</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Total Registry Entries</div>
              <div className="metric-value num">{entries.length}</div>
              <div className="metric-sub muted">Versioned under artifacts/registry.json</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Pruning Policy</div>
              <div className="metric-value num">IC &gt; 0</div>
              <div className="metric-sub muted">Zero-weights negative-IC models causally</div>
            </div>
          </div>
        </div>
      )}

      <div className="panel">
        <h3>Versioned Model Registry Ledger</h3>
        {entries.length === 0 ? (
          <div className="empty-state">
            No versioned registry entries recorded yet. New training runs register versions under{" "}
            <code>artifacts/registry.json</code>.
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model ID</th>
                  <th>Version</th>
                  <th>Market</th>
                  <th>Status</th>
                  <th>Created (UTC)</th>
                </tr>
              </thead>
              <tbody>
                {entries.map((e, idx) => (
                  <tr key={idx}>
                    <td className="mono">{String(e.model_id)}</td>
                    <td className="mono">{String(e.version)}</td>
                    <td>{String(e.market)}</td>
                    <td>
                      <span className="badge badge-neut">{String(e.status)}</span>
                    </td>
                    <td className="num">{String(e.created_at_utc)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
