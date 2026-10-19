"""KgLedger: the LightRAG wrapper's guard file, keyed by feature id.

`parallax_ledger.json` sits in LightRAG's working folder and records which feature ids (made by the Docling wrapper) have been
ingested into the knowledge graph, per PDF. Ingestion is gated on it: only features that are not in the ledger are handed to
LightRAG, and a PDF whose features are all there is skipped. It lives with the graph it describes, so deleting the graph deletes
the ledger and the two cannot disagree.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

FILE = "parallax_ledger.json"


class KgLedger:
    def __init__(self, kg_dir: str | Path):
        self.path = Path(kg_dir) / FILE
        self._lock = threading.Lock()
        self._data: dict | None = None
        self._stamp: int | None = None
        self._ids: set[str] = set()

    def has(self, feature_id: str) -> bool:
        self._load()
        return feature_id in self._ids

    def pending(self, feature_ids: list[str]) -> list[str]:
        """The ids not yet ingested, in the order given."""
        self._load()
        return [i for i in feature_ids if i not in self._ids]

    def pdfs(self) -> list[str]:
        return sorted(self._load()["pdfs"])

    def ids_of(self, pdf: str) -> list[str]:
        return list(self._load()["pdfs"].get(pdf, {}).get("feature_ids", []))

    def record(self, pdf: str, feature_ids: list[str]) -> None:
        """Mark features as ingested into the graph. Recording ids already there changes nothing."""
        with self._lock:
            data = self._load()
            entry = data["pdfs"].setdefault(pdf, {"feature_ids": [], "ingested_at": ""})
            known = set(entry["feature_ids"])
            entry["feature_ids"] += [i for i in feature_ids if i not in known]
            entry["ingested_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(data))
            os.replace(tmp, self.path)
            self._ids |= set(feature_ids)

    def __len__(self) -> int:
        return len(self._ids) if self._load() else 0

    def _load(self) -> dict:
        stamp = self.path.stat().st_mtime_ns if self.path.exists() else None
        if self._data is None or stamp != self._stamp:
            self._data = json.loads(self.path.read_text()) if stamp is not None else {"version": 1, "pdfs": {}}
            self._ids = {i for e in self._data["pdfs"].values() for i in e["feature_ids"]}
            self._stamp = stamp
        return self._data

    def __repr__(self) -> str:
        return f"KgLedger({len(self._load()['pdfs'])} PDFs, {len(self)} features, {self.path})"
