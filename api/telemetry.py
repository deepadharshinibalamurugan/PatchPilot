from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.orchestrator import HealingReport


class TelemetryStore:
    """Persists HealingReport runs and step telemetry to JSONL."""

    def __init__(self, runs_dir: str | Path = "runs") -> None:
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.runs_dir / "telemetry.jsonl"

    def record_run(self, report: HealingReport, run_id: str | None = None) -> dict[str, Any]:
        rid = run_id or uuid.uuid4().hex[:10]
        entry: dict[str, Any] = {
            "run_id": rid,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "report": report.to_dict(),
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return entry

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines if line.strip()]
        return list(reversed(records[-limit:]))

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        for record in self.list_runs(limit=200):
            if record.get("run_id") == run_id:
                return record
        return None