import { useEffect, useState } from "react";
import { api } from "../api";

type Paper = {
  id: string;
  title: string;
  authors: string;
  year: number;
  venue: string;
  type: string;
  relevance: string;
  status: string;
  summary: string;
};

export function ResearchLibraryView() {
  const [papers, setPapers] = useState<Paper[]>([]);
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    setLoading(true);
    api
      .getResearchLibrary()
      .then((res) => setPapers(res.papers ?? []))
      .finally(() => setLoading(false));
  }, []);

  const statuses = ["ALL", ...Array.from(new Set(papers.map((p) => p.status)))];
  const visible = statusFilter === "ALL" ? papers : papers.filter((p) => p.status === statusFilter);

  return (
    <div className="panel">
      <div className="panel-head">
        <div>
          <h3>Quantitative Finance Research Library</h3>
          <p className="muted">
            Peer-reviewed literature, econometric foundations, and implementation status in Quant Alpha Engine.
          </p>
        </div>
        <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
          {statuses.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
      </div>

      {loading ? (
        <div className="empty-state">Loading research library...</div>
      ) : (
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Paper / Method</th>
                <th>Authors &amp; Venue</th>
                <th className="num">Year</th>
                <th>Type</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {visible.map((p) => (
                <tr key={p.id}>
                  <td className="mono">{p.id}</td>
                  <td>
                    <div style={{ fontWeight: 600 }}>{p.title}</div>
                    <div className="muted" style={{ fontSize: "0.78rem" }}>
                      {p.summary}
                    </div>
                  </td>
                  <td>
                    <div>{p.authors}</div>
                    <div className="muted" style={{ fontSize: "0.76rem" }}>
                      {p.venue}
                    </div>
                  </td>
                  <td className="num">{p.year}</td>
                  <td>{p.type}</td>
                  <td>
                    <span className={`badge ${p.status === "IMPLEMENTED_AND_TESTED" ? "badge-bull" : "badge-neut"}`}>
                      {p.status}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
