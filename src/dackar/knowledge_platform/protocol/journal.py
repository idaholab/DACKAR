"""Write journal: Neo4j and Chroma share no transaction, so every write is journaled (§5c).

One JSON line per event, append-only, in the run folder:
- ``{"op": "begin", "id", "intent", "stores": [...], "payload_file", "digest"}``
- ``{"op": "done",  "id", "store"}`` once a store confirms the entry.

An entry is complete when every store it names has a ``done`` line. ``pending()`` lists incomplete
entries, so a rerun (or startup) can replay them; writes are idempotent, so replay is safe.

Batches, not records: one entry covers a whole batch (for example 5,000 log entries), whose payload
is saved beside the journal, so 1.4 million records make a few hundred lines, not millions.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import uuid
from typing import Any, Dict, List, Optional


class Journal:
    def __init__(self, folder: str):
        self.folder = folder
        self.path = os.path.join(folder, "journal.jsonl")
        self.payload_dir = os.path.join(folder, "payloads")
        os.makedirs(self.payload_dir, exist_ok=True)

    # ------------------------------------------------------------------ writing
    def _append(self, event: Dict[str, Any]) -> None:
        with open(self.path, "a") as fh:
            fh.write(json.dumps(event, default=str) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def begin(self, intent: str, stores: List[str], payload: Any) -> str:
        data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        entry_id = uuid.uuid4().hex[:12]
        pfile = os.path.join(self.payload_dir, f"{entry_id}.pkl")
        with open(pfile, "wb") as fh:
            fh.write(data)
        self._append({"op": "begin", "id": entry_id, "intent": intent, "stores": stores,
                      "payload_file": os.path.basename(pfile), "digest": hashlib.sha1(data).hexdigest()})
        return entry_id

    def done(self, entry_id: str, store: str) -> None:
        self._append({"op": "done", "id": entry_id, "store": store})

    # ------------------------------------------------------------------ reading
    def events(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.path):
            return []
        out = []
        with open(self.path) as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:            # a line cut short by a crash: ignore it
                    continue
        return out

    def pending(self) -> List[Dict[str, Any]]:
        """Incomplete entries, oldest first, each with the stores still missing."""
        begun: Dict[str, Dict[str, Any]] = {}
        confirmed: Dict[str, set] = {}
        for e in self.events():
            if e["op"] == "begin":
                begun[e["id"]] = e
            elif e["op"] == "done":
                confirmed.setdefault(e["id"], set()).add(e["store"])
        out = []
        for eid, e in begun.items():
            missing = [s for s in e["stores"] if s not in confirmed.get(eid, set())]
            if missing:
                out.append(dict(e, missing=missing))
        return out

    def load_payload(self, entry: Dict[str, Any]) -> Any:
        with open(os.path.join(self.payload_dir, entry["payload_file"]), "rb") as fh:
            data = fh.read()
        if hashlib.sha1(data).hexdigest() != entry["digest"]:
            raise ValueError(f"journal payload {entry['payload_file']} does not match its digest")
        return pickle.loads(data)

    def compact(self) -> int:
        """Delete payload files of completed entries; returns how many were removed."""
        keep = {e["payload_file"] for e in self.pending()}
        removed = 0
        for f in os.listdir(self.payload_dir):
            if f not in keep:
                os.remove(os.path.join(self.payload_dir, f))
                removed += 1
        return removed

    def stats(self) -> Dict[str, int]:
        ev = self.events()
        return {"entries": sum(e["op"] == "begin" for e in ev), "pending": len(self.pending())}
