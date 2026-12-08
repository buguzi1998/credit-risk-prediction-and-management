"""Audit trail: every scoring run and every officer decision is recorded."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd


class AuditLog:
    """Append-only log, kept in memory and optionally written to a JSON-lines file."""

    def __init__(self, path: Optional[Union[str, Path]] = None) -> None:
        self._path = Path(path) if path else None
        self._events: List[Dict[str, Any]] = []

    def record(self, event: str, **details: Any) -> Dict[str, Any]:
        """Add an event with a UTC timestamp and return it."""
        entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "event": event, **details}
        self._events.append(entry)
        if self._path:
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, default=str) + "\n")
            except OSError:
                pass  # the in-memory log is still kept; never crash scoring over a log write
        return entry

    def record_decision(self, case_id: str, model_category: str, decision: str, reason: str) -> Dict[str, Any]:
        """Record an officer's decision; an override of the model needs a reason."""
        if decision.lower().startswith("override") and not reason.strip():
            raise ValueError("A reason is required when overriding the model.")
        return self.record("officer_decision", case_id=case_id, model_category=model_category,
                           decision=decision, reason=reason.strip())

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self._events)

    def __len__(self) -> int:
        return len(self._events)
