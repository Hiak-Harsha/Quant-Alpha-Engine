"""Versioned Model Registry with lifecycle states, validation gates, and rollback."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from quant_alpha.config import ARTIFACTS_DIR, ensure_directories

VALID_LIFECYCLE_STATES = {
    "RESEARCH",
    "TRAINING",
    "VALIDATION",
    "APPROVED",
    "DEPLOYED",
    "DEPRECATED",
    "REJECTED",
}


@dataclass
class ModelRegistryEntry:
    """Immutable metadata record for a trained model version."""

    model_id: str
    version: str
    horizon: str
    market: str
    status: str
    created_at_utc: str
    n_oof_rows: int
    n_holdout_rows: int
    n_features: int
    metrics: Dict[str, Any]
    artifact_path: str


class ModelRegistry:
    """JSON-backed model registry under artifacts/registry.json."""

    def __init__(self, registry_path: Optional[Path] = None) -> None:
        ensure_directories()
        self.registry_path = Path(registry_path) if registry_path else (ARTIFACTS_DIR / "registry.json")
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.registry_path.exists():
            self._write({"entries": []})

    def _read(self) -> Dict[str, Any]:
        with open(self.registry_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _write(self, data: Dict[str, Any]) -> None:
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def list_entries(self, horizon: Optional[str] = None) -> List[Dict[str, Any]]:
        entries = list(self._read().get("entries", []))
        if horizon:
            entries = [e for e in entries if e.get("horizon") == horizon]
        return list(reversed(entries))

    def register(
        self,
        model_id: str,
        version: str,
        horizon: str,
        market: str,
        n_oof_rows: int,
        n_holdout_rows: int,
        n_features: int,
        metrics: Dict[str, Any],
        artifact_path: str,
        status: str = "VALIDATION",
    ) -> Dict[str, Any]:
        if status not in VALID_LIFECYCLE_STATES:
            raise ValueError(f"Invalid lifecycle state '{status}'.")
        data = self._read()
        entry = asdict(
            ModelRegistryEntry(
                model_id=model_id,
                version=version,
                horizon=horizon,
                market=market,
                status=status,
                created_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                n_oof_rows=int(n_oof_rows),
                n_holdout_rows=int(n_holdout_rows),
                n_features=int(n_features),
                metrics=metrics,
                artifact_path=artifact_path,
            )
        )
        data["entries"].append(entry)
        self._write(data)
        return entry

    def transition(self, model_id: str, version: str, new_status: str) -> Dict[str, Any]:
        if new_status not in VALID_LIFECYCLE_STATES:
            raise ValueError(f"Invalid lifecycle state '{new_status}'.")
        data = self._read()
        updated: Optional[Dict[str, Any]] = None
        for entry in data.get("entries", []):
            if entry.get("model_id") == model_id and entry.get("version") == version:
                if new_status == "DEPLOYED" and entry.get("status") not in {"APPROVED", "DEPRECATED"}:
                    raise ValueError("Only APPROVED or previously DEPLOYED/DEPRECATED models can be deployed.")
                entry["status"] = new_status
                updated = entry
            elif new_status == "DEPLOYED" and entry.get("horizon") == (updated or {}).get("horizon") and entry.get("status") == "DEPLOYED":
                entry["status"] = "DEPRECATED"
        if updated is None:
            raise KeyError(f"Model {model_id}@{version} not found.")
        self._write(data)
        return updated
