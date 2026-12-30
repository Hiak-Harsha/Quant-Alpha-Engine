import { useCallback, useEffect, useState } from "react";
import { api } from "../api";

interface Props {
  horizon: string;
}

type AutotrainState = Awaited<ReturnType<typeof api.getAutotrainStatus>>;
type PitState = Awaited<ReturnType<typeof api.getPitStoreStatus>>;
type AlertsState = Awaited<ReturnType<typeof api.getAlertsStatus>>;

export function ModelObservatoryView({ horizon }: Props) {
  const [entries, setEntries] = useState<Array<Record<string, unknown>>>([]);
  const [bundles, setBundles] = useState<Array<Record<string, unknown>>>([]);
  const [autotrain, setAutotrain] = useState<AutotrainState | null>(null);
  const [pit, setPit] = useState<PitState | null>(null);
  const [alerts, setAlerts] = useState<AlertsState | null>(null);
  const [schedUniverse, setSchedUniverse] = useState("india_nifty100_growth");
  const [tuneEnabled, setTuneEnabled] = useState(true);
  const [nTrials, setNTrials] = useState(12);
  const [actionBusy, setActionBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [regRes, autoRes, pitRes, alertRes] = await Promise.all([
        api.getModelsRegistry(horizon),
        api.getAutotrainStatus(horizon).catch(() => null),
        api.getPitStoreStatus().catch(() => null),
        api.getAlertsStatus(15).catch(() => null),
      ]);
      setEntries(regRes.entries ?? []);
      setBundles(regRes.active_bundles ?? []);
      if (autoRes) setAutotrain(autoRes);
      if (pitRes) setPit(pitRes);
      if (alertRes) setAlerts(alertRes);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed loading model observatory");
    } finally {
      setLoading(false);
    }
  }, [horizon]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const handleRunNow = async () => {
    setActionBusy(true);
    setNotice(null);
    try {
      const res = await api.runAutotrain(horizon, schedUniverse, tuneEnabled, nTrials);
      setNotice(
        res.started
          ? `Started Champion-Challenger run for ${horizon} (${schedUniverse}, tune=${tuneEnabled}, trials=${nTrials}).`
          : res.reason ?? "Could not start retraining run.",
      );
      await loadAll();
    } catch (err) {
      setNotice(err instanceof Error ? err.message : "Retrain launch failed");
    } finally {
      setActionBusy(false);
    }
  };

  const handleToggleScheduler = async () => {
    setActionBusy(true);
    setNotice(null);
    try {
      if (autotrain?.scheduler.scheduler_running) {
        await api.stopAutotrainSchedule();
        setNotice("Weekly auto-retrain scheduler stopped.");
      } else {
        await api.startAutotrainSchedule(schedUniverse, 168, tuneEnabled, nTrials);
        setNotice(`Weekly auto-retrain scheduler started (${schedUniverse}, tune=${tuneEnabled}).`);
      }
      await loadAll();
    } catch (err) {
      setNotice(err instanceof Error ? err.message : "Scheduler toggle failed");
    } finally {
      setActionBusy(false);
    }
  };

  const sched = autotrain?.scheduler;

  return (
    <div className="stack">
      <div className="panel" style={{ padding: "0.7rem 1rem" }}>
        <strong>Model Observatory</strong>{" "}
        <span className="muted" style={{ fontSize: "0.82rem" }}>
          — Tracks active model versions, ensemble weights, Champion–Challenger autotrain runs, PIT data coverage, and promotion alerts.
        </span>
      </div>
      <div className="panel">
        <div className="panel-head">
          <div>
            <h3>Champion–Challenger Auto-Retrain Engine</h3>
            <p className="muted">
              Trains Challengers in memory using purged walk-forward CV, embargo, 15% untouched holdout, and optional
              Optuna tuning. Promotes &amp; hot-reloads only when IC, Sharpe, Alpha, and Max DD all clear strict gates.
            </p>
          </div>
          <div className="inline-actions">
            <span className={`badge ${sched?.job_running ? "badge-live" : sched?.scheduler_running ? "badge-bull" : "badge-neut"}`}>
              <span className={`pulse-dot ${sched?.job_running ? "amber" : sched?.scheduler_running ? "" : "muted"}`} />
              {sched?.job_running ? "TRAINING NOW" : sched?.scheduler_running ? "SCHEDULER ACTIVE" : "IDLE"}
            </span>
            <button className="btn btn-sm" onClick={loadAll} disabled={loading}>
              Refresh
            </button>
          </div>
        </div>

        <div className="inline-actions" style={{ marginBottom: "0.85rem" }}>
          <select aria-label="Retrain Universe" value={schedUniverse} onChange={(e) => setSchedUniverse(e.target.value)}>
            <option value="india_nifty100_growth">india_nifty100_growth (120+)</option>
            <option value="india_it_leaders">india_it_leaders</option>
            <option value="india_bullion_rates">india_bullion_rates</option>
            <option value="india_banking_fin">india_banking_fin</option>
            <option value="india_auto_defense_infra">india_auto_defense_infra</option>
            <option value="india_market_gold_silver">india_market_gold_silver</option>
          </select>
          <label className="chip-btn" style={{ cursor: "pointer" }}>
            <input type="checkbox" checked={tuneEnabled} onChange={(e) => setTuneEnabled(e.target.checked)} />
            Optuna Tune
          </label>
          <select aria-label="Optuna Trials" value={nTrials} onChange={(e) => setNTrials(Number(e.target.value))}>
            <option value={8}>8 trials</option>
            <option value={12}>12 trials</option>
            <option value={20}>20 trials</option>
          </select>
          <button className="btn btn-primary btn-sm" onClick={handleRunNow} disabled={actionBusy || sched?.job_running}>
            Run {horizon} Challenger
          </button>
          <button className="btn btn-sm" onClick={handleToggleScheduler} disabled={actionBusy}>
            {sched?.scheduler_running ? "Stop Weekly Scheduler" : "Start Weekly Scheduler"}
          </button>
        </div>

        {notice && <div className="notice-banner" style={{ marginBottom: "0.75rem" }}>{notice}</div>}
        {sched?.last_error && <div className="error-banner" style={{ marginBottom: "0.75rem" }}>Last Error: {sched.last_error}</div>}

        <div className="kpi-grid">
          <div className="metric-card">
            <div className="metric-label">Retrain Cycles</div>
            <div className="metric-value num">{sched?.cycles ?? 0}</div>
            <div className="metric-sub muted">Interval: {sched?.interval_hours ?? 168}h</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Target Universe</div>
            <div className="metric-value mono" style={{ fontSize: "0.96rem" }}>{sched?.universe ?? schedUniverse}</div>
            <div className="metric-sub muted">Tune: {sched?.tune ? `Yes (${sched.n_trials ?? 12} trials)` : "No"}</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">PIT Store Rows</div>
            <div className="metric-value num">{pit?.ohlcv_rows?.toLocaleString() ?? "0"}</div>
            <div className="metric-sub muted">{pit?.ohlcv_tickers ?? 0} tickers · {pit?.delivery_rows ?? 0} delivery rows</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Alert Channels</div>
            <div className="metric-value" style={{ fontSize: "0.96rem" }}>
              {alerts?.channels.telegram_configured || alerts?.channels.discord_configured ? "Webhook Live" : "Local Log Only"}
            </div>
            <div className="metric-sub muted">
              TG: {alerts?.channels.telegram_configured ? "ON" : "OFF"} · Discord: {alerts?.channels.discord_configured ? "ON" : "OFF"}
            </div>
          </div>
        </div>

        {autotrain && autotrain.events.length > 0 && (
          <div className="table-wrap" style={{ marginTop: "0.85rem" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Horizon</th>
                  <th>Verdict</th>
                  <th className="num">IC Δ</th>
                  <th className="num">Sharpe Δ</th>
                  <th className="num">Alpha Δ %</th>
                  <th>Reasons</th>
                </tr>
              </thead>
              <tbody>
                {autotrain.events.map((ev) => (
                  <tr key={ev.id}>
                    <td className="num muted">{new Date(ev.ts * 1000).toLocaleString()}</td>
                    <td className="mono">{ev.horizon}</td>
                    <td>
                      <span className={`badge ${ev.promoted ? "badge-bull" : "badge-neut"}`}>{ev.verdict}</span>
                    </td>
                    <td className={`num ${ev.ic_delta > 0 ? "up" : ev.ic_delta < 0 ? "down" : ""}`}>
                      {ev.ic_delta >= 0 ? "+" : ""}
                      {ev.ic_delta.toFixed(4)}
                    </td>
                    <td className={`num ${ev.sharpe_delta > 0 ? "up" : ev.sharpe_delta < 0 ? "down" : ""}`}>
                      {ev.sharpe_delta >= 0 ? "+" : ""}
                      {ev.sharpe_delta.toFixed(3)}
                    </td>
                    <td className={`num ${ev.alpha_delta_pct > 0 ? "up" : ev.alpha_delta_pct < 0 ? "down" : ""}`}>
                      {ev.alpha_delta_pct >= 0 ? "+" : ""}
                      {ev.alpha_delta_pct.toFixed(2)}%
                    </td>
                    <td className="muted">{ev.reasons}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="panel">
        <h3>Active Trained Model Bundles ({horizon})</h3>
        <p className="muted">
          Persisted walk-forward ensemble artifacts, OOF/holdout row counts, and feature counts. Models must pass
          pre-registered PassGate thresholds before live directional deployment.
        </p>
        {loading && <div className="skeleton" style={{ marginTop: "0.6rem", height: "42px" }} />}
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
                    <td className="num">{Number(b.n_oof_rows ?? 0).toLocaleString()}</td>
                    <td className="num">{Number(b.n_holdout_rows ?? 0).toLocaleString()}</td>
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
