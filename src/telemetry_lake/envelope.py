from __future__ import annotations

from datetime import datetime, timezone

from .schemas import TelemetryRecord

CURRENT_SCHEMA_VERSION = 1


def to_envelope(record_dict: dict, source: str) -> dict:
    """Wrap a TelemetryRecord dict in a schema-versioned envelope."""
    return {
        "schema_version": CURRENT_SCHEMA_VERSION,
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "record": record_dict,
    }


def from_envelope(envelope: dict) -> TelemetryRecord:
    """Unwrap an envelope and return the validated TelemetryRecord."""
    version = envelope.get("schema_version")
    if version != CURRENT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version: {version!r} (expected {CURRENT_SCHEMA_VERSION})"
        )
    return TelemetryRecord.from_dict(envelope["record"])
