"""Regression tests for Stage 3 feature pipeline."""
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone

from telemetry_lake.cli_features import read_records_from_db
from telemetry_lake.schemas import TelemetryRecord, AnomalyType, QualityStatus


class TestReadRecordsFromDb(unittest.TestCase):
    """Verify read_records_from_db correctly parses SQLite rows into TelemetryRecords."""

    def _create_test_db(self, path: str) -> None:
        conn = sqlite3.connect(path)
        conn.execute(
            "CREATE TABLE telemetry ("
            "  event_id TEXT,"
            "  device_id TEXT,"
            "  timestamp TEXT,"
            "  cycle_index INTEGER,"
            "  voltage_v REAL,"
            "  current_a REAL,"
            "  temperature_c REAL,"
            "  state_of_charge REAL,"
            "  state_of_health REAL,"
            "  anomaly TEXT,"
            "  quality TEXT"
            ")"
        )
        conn.execute(
            "INSERT INTO telemetry VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                "evt-001",
                "device-A",
                "2024-01-15T10:30:00+00:00",
                1,
                3.7,
                1.5,
                25.0,
                0.85,
                0.95,
                None,
                "GOOD",
            ),
        )
        conn.commit()
        conn.close()

    def test_returns_tz_aware_datetime_and_correct_enums(self):
        with tempfile.NamedTemporaryFile(suffix=".db") as f:
            self._create_test_db(f.name)
            records = read_records_from_db(f.name)

        self.assertEqual(len(records), 1)
        rec = records[0]

        # timestamp must be a tz-aware datetime
        self.assertIsInstance(rec.timestamp, datetime)
        self.assertIsNotNone(rec.timestamp.tzinfo)
        self.assertEqual(rec.timestamp.tzinfo, timezone.utc)

        # enum fields
        self.assertEqual(rec.anomaly, None)
        self.assertEqual(rec.quality, QualityStatus("GOOD"))

        # basic field passthrough
        self.assertEqual(rec.event_id, "evt-001")
        self.assertEqual(rec.device_id, "device-A")
        self.assertEqual(rec.cycle_index, 1)


if __name__ == "__main__":
    unittest.main()
