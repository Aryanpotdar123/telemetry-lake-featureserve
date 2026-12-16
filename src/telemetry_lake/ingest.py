from __future__ import annotations

import hashlib
import json
import sqlite3
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .envelope import CURRENT_SCHEMA_VERSION, from_envelope
from .schemas import TelemetryRecord


@dataclass
class IngestStats:
    """Counters tracking ingestion outcomes for a single run."""
    processed_lines: int = 0
    ingested: int = 0
    quarantined: int = 0
    duplicates_skipped: int = 0


class Sink(ABC):
    """Abstract destination for telemetry records."""

    @abstractmethod
    def write_batch(self, records: list[TelemetryRecord], source: str) -> tuple[int, int]:
        """Write a batch of records. Returns (ingested_count, duplicates_skipped_count)."""
        ...

    @abstractmethod
    def flush(self) -> None:
        """Ensure all pending writes are persisted."""
        ...


class SQLiteSink(Sink):
    """Staging store backed by stdlib sqlite3 with idempotent writes."""

    def __init__(self, db_path: str, schema_version: int = CURRENT_SCHEMA_VERSION) -> None:
        self._schema_version = schema_version
        self._conn = sqlite3.connect(db_path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._create_tables()

    def _create_tables(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS telemetry (
                event_id TEXT PRIMARY KEY,
                device_id TEXT,
                timestamp TEXT,
                cycle_index INTEGER,
                voltage_v REAL,
                current_a REAL,
                temperature_c REAL,
                state_of_charge REAL,
                state_of_health REAL,
                anomaly TEXT,
                quality TEXT,
                schema_version INTEGER,
                ingested_at TEXT,
                source TEXT
            );
            CREATE TABLE IF NOT EXISTS quarantine (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                raw_payload TEXT,
                error TEXT,
                ingested_at TEXT,
                source TEXT
            );
            CREATE TABLE IF NOT EXISTS checkpoints (
                file_path TEXT PRIMARY KEY,
                content_hash TEXT,
                line_count INTEGER,
                processed_at TEXT
            );
        """)
        self._conn.commit()

    def write_batch(self, records: list[TelemetryRecord], source: str) -> tuple[int, int]:
        """Insert records idempotently in a single transaction. Returns (ingested, duplicates)."""
        now = datetime.now(timezone.utc).isoformat()
        ingested = 0
        duplicates = 0
        cur = self._conn.cursor()
        cur.execute("BEGIN")
        for rec in records:
            d = rec.to_dict()
            anomaly_val = d["anomaly"] if d["anomaly"] is not None else None
            quality_val = d["quality"] if hasattr(d["quality"], "value") else d["quality"]
            cur.execute(
                "INSERT OR IGNORE INTO telemetry "
                "(event_id, device_id, timestamp, cycle_index, voltage_v, current_a, "
                "temperature_c, state_of_charge, state_of_health, anomaly, quality, "
                "schema_version, ingested_at, source) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    d["event_id"], d["device_id"], d["timestamp"], d["cycle_index"],
                    d["voltage_v"], d["current_a"], d["temperature_c"],
                    d["state_of_charge"], d["state_of_health"], anomaly_val, quality_val,
                    self._schema_version, now, source,
                ),
            )
            if cur.rowcount == 0:
                duplicates += 1
            else:
                ingested += 1
        self._conn.commit()
        return ingested, duplicates

    def quarantine_line(self, raw_payload: str, error: str, source: str) -> None:
        """Store a malformed line in the quarantine table."""
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            "INSERT INTO quarantine (raw_payload, error, ingested_at, source) VALUES (?, ?, ?, ?)",
            (raw_payload, error, now, source),
        )
        self._conn.commit()

    def read_ordered(self) -> list[TelemetryRecord]:
        """Return all telemetry records ordered by (device_id, timestamp, event_id)."""
        cur = self._conn.execute(
            "SELECT event_id, device_id, timestamp, cycle_index, voltage_v, current_a, "
            "temperature_c, state_of_charge, state_of_health, anomaly, quality "
            "FROM telemetry ORDER BY device_id, timestamp, event_id"
        )
        results: list[TelemetryRecord] = []
        for row in cur.fetchall():
            d: dict = {
                "event_id": row[0],
                "device_id": row[1],
                "timestamp": row[2],
                "cycle_index": row[3],
                "voltage_v": row[4],
                "current_a": row[5],
                "temperature_c": row[6],
                "state_of_charge": row[7],
                "state_of_health": row[8],
                "anomaly": row[9],
                "quality": row[10],
            }
            results.append(TelemetryRecord.from_dict(d))
        return results

    def flush(self) -> None:
        """Commit any pending transaction."""
        self._conn.commit()

    def close(self) -> None:
        """Close the underlying connection."""
        self._conn.close()


class Checkpoint:
    """Per-file bookkeeping to skip unchanged files on re-ingestion."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def get_hash(self, file_path: str) -> Optional[str]:
        """Return stored content hash for file_path, or None if not tracked."""
        cur = self._conn.execute(
            "SELECT content_hash FROM checkpoints WHERE file_path = ?", (file_path,)
        )
        row = cur.fetchone()
        return row[0] if row else None

    def update(self, file_path: str, content_hash: str, line_count: int) -> None:
        """Record or update checkpoint for a file."""
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            "INSERT OR REPLACE INTO checkpoints (file_path, content_hash, line_count, processed_at) "
            "VALUES (?, ?, ?, ?)",
            (file_path, content_hash, line_count, now),
        )
        self._conn.commit()


class Ingestor:
    """Orchestrates JSONL ingestion with validation, quarantine, and checkpointing.

    Checkpoint behavior:
    - If the file's SHA-256 hash matches the stored checkpoint, ingestion is skipped entirely.
    - If the file is new or changed, full ingestion proceeds; idempotency is guaranteed by the
      event_id natural key (INSERT OR IGNORE), so re-ingesting changed files is safe.
    """

    def __init__(self, sink: SQLiteSink) -> None:
        self._sink = sink
        self._checkpoint = Checkpoint(sink._conn)

    def ingest_file(self, file_path: str, source: str) -> IngestStats:
        """Ingest a JSONL file. Returns stats describing the outcome."""
        path = Path(file_path)
        file_bytes = path.read_bytes()
        content_hash = hashlib.sha256(file_bytes).hexdigest()

        stored_hash = self._checkpoint.get_hash(str(path.resolve()))
        if stored_hash == content_hash:
            return IngestStats()

        stats = IngestStats()
        batch: list[TelemetryRecord] = []
        lines = file_bytes.decode("utf-8").splitlines()

        for line in lines:
            if not line.strip():
                continue
            stats.processed_lines += 1
            try:
                data = json.loads(line)
                record = self._normalize_to_record(data)
                batch.append(record)
            except Exception as e:
                stats.quarantined += 1
                self._sink.quarantine_line(line, str(e), source)

        if batch:
            ingested, duplicates = self._sink.write_batch(batch, source)
            stats.ingested = ingested
            stats.duplicates_skipped = duplicates

        self._checkpoint.update(str(path.resolve()), content_hash, stats.processed_lines)
        return stats

    def _normalize_to_record(self, data: dict) -> TelemetryRecord:
        """Handle both bare record dicts and envelope-wrapped dicts."""
        if "schema_version" in data:
            return from_envelope(data)
        return TelemetryRecord.from_dict(data)
