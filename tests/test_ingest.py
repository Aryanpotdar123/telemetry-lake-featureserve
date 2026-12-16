from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from telemetry_lake.envelope import to_envelope, from_envelope, CURRENT_SCHEMA_VERSION
from telemetry_lake.ingest import Ingestor, SQLiteSink, IngestStats
from telemetry_lake.schemas import AnomalyType, QualityStatus, TelemetryRecord


def _make_record(event_id: str = "evt-1", device_id: str = "dev-1",
                 timestamp: str = "2024-01-01T00:00:00+00:00",
                 cycle_index: int = 0, voltage_v: float = 3.7,
                 current_a: float = 1.0, temperature_c: float = 25.0,
                 state_of_charge: float = 0.8, state_of_health: float = 0.95,
                 anomaly: str | None = None, quality: str = "GOOD") -> dict:
    return {
        "event_id": event_id,
        "device_id": device_id,
        "timestamp": timestamp,
        "cycle_index": cycle_index,
        "voltage_v": voltage_v,
        "current_a": current_a,
        "temperature_c": temperature_c,
        "state_of_charge": state_of_charge,
        "state_of_health": state_of_health,
        "anomaly": anomaly,
        "quality": quality,
    }


class TestEnvelope(unittest.TestCase):

    def test_round_trip(self) -> None:
        rec = TelemetryRecord(
            event_id="evt-rt", device_id="dev-rt",
            timestamp=datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc),
            cycle_index=42, voltage_v=3.9, current_a=2.1,
            temperature_c=30.5, state_of_charge=0.75, state_of_health=0.9,
            anomaly=AnomalyType.VOLTAGE_SPIKE, quality=QualityStatus.DEGRADED,
        )
        record_dict = rec.to_dict()
        envelope = to_envelope(record_dict, source="test")
        restored = from_envelope(envelope)
        self.assertEqual(restored.event_id, rec.event_id)
        self.assertEqual(restored.device_id, rec.device_id)
        self.assertEqual(restored.timestamp, rec.timestamp)
        self.assertEqual(restored.cycle_index, rec.cycle_index)
        self.assertAlmostEqual(restored.voltage_v, rec.voltage_v)
        self.assertAlmostEqual(restored.current_a, rec.current_a)
        self.assertAlmostEqual(restored.temperature_c, rec.temperature_c)
        self.assertAlmostEqual(restored.state_of_charge, rec.state_of_charge)
        self.assertAlmostEqual(restored.state_of_health, rec.state_of_health)
        self.assertEqual(restored.anomaly, rec.anomaly)
        self.assertEqual(restored.quality, rec.quality)

    def test_unsupported_schema_version_raises(self) -> None:
        envelope = {
            "schema_version": 999,
            "ingested_at": "2024-01-01T00:00:00+00:00",
            "source": "test",
            "record": _make_record(),
        }
        with self.assertRaises(ValueError):
            from_envelope(envelope)


class TestIngest(unittest.TestCase):

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._tmp_path = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_jsonl(self, lines: list[str], name: str = "input.jsonl") -> str:
        path = self._tmp_path / name
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return str(path)

    def _db_path(self, name: str = "test.db") -> str:
        return str(self._tmp_path / name)

    def test_idempotent_replay(self) -> None:
        lines = [json.dumps(_make_record(event_id=f"evt-{i}")) for i in range(5)]
        file_path = self._write_jsonl(lines)
        db_path = self._db_path()

        sink = SQLiteSink(db_path)
        ingestor = Ingestor(sink)
        stats1 = ingestor.ingest_file(file_path, "test")
        self.assertEqual(stats1.ingested, 5)
        self.assertEqual(stats1.duplicates_skipped, 0)

        # Second run: checkpoint skips entirely
        stats2 = ingestor.ingest_file(file_path, "test")
        self.assertEqual(stats2.ingested, 0)
        self.assertEqual(stats2.duplicates_skipped, 0)
        self.assertEqual(stats2.processed_lines, 0)

        # Verify row count unchanged
        records = sink.read_ordered()
        self.assertEqual(len(records), 5)
        sink.close()

    def test_malformed_lines(self) -> None:
        valid = json.dumps(_make_record(event_id="evt-good"))
        garbage = "not json at all"
        missing_fields = json.dumps({"event_id": "evt-bad"})
        soc_out_of_range = json.dumps(_make_record(event_id="evt-soc", state_of_charge=1.5))

        lines = [valid, garbage, missing_fields, soc_out_of_range]
        file_path = self._write_jsonl(lines)
        db_path = self._db_path()

        sink = SQLiteSink(db_path)
        ingestor = Ingestor(sink)
        stats = ingestor.ingest_file(file_path, "test")

        self.assertEqual(stats.ingested, 1)
        self.assertEqual(stats.quarantined, 3)
        self.assertEqual(stats.processed_lines, 4)
        self.assertEqual(stats.ingested + stats.quarantined + stats.duplicates_skipped,
                         stats.processed_lines)

        records = sink.read_ordered()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].event_id, "evt-good")
        sink.close()

    def test_ordering(self) -> None:
        records_data = [
            _make_record(event_id="evt-c", device_id="dev-b", timestamp="2024-01-03T00:00:00+00:00"),
            _make_record(event_id="evt-a", device_id="dev-a", timestamp="2024-01-02T00:00:00+00:00"),
            _make_record(event_id="evt-b", device_id="dev-a", timestamp="2024-01-01T00:00:00+00:00"),
            _make_record(event_id="evt-d", device_id="dev-b", timestamp="2024-01-01T00:00:00+00:00"),
            _make_record(event_id="evt-e", device_id="dev-a", timestamp="2024-01-03T00:00:00+00:00"),
        ]
        lines = [json.dumps(r) for r in records_data]
        file_path = self._write_jsonl(lines)
        db_path = self._db_path()

        sink = SQLiteSink(db_path)
        ingestor = Ingestor(sink)
        ingestor.ingest_file(file_path, "test")

        ordered = sink.read_ordered()
        keys = [(r.device_id, r.timestamp.isoformat(), r.event_id) for r in ordered]
        self.assertEqual(keys, sorted(keys))
        sink.close()

    def test_checkpoint_noop(self) -> None:
        lines = [json.dumps(_make_record(event_id=f"evt-{i}")) for i in range(3)]
        file_path = self._write_jsonl(lines)
        db_path = self._db_path()

        sink = SQLiteSink(db_path)
        ingestor = Ingestor(sink)

        stats1 = ingestor.ingest_file(file_path, "test")
        self.assertEqual(stats1.ingested, 3)

        stats2 = ingestor.ingest_file(file_path, "test")
        self.assertEqual(stats2.processed_lines, 0)
        self.assertEqual(stats2.ingested, 0)
        self.assertEqual(stats2.quarantined, 0)
        self.assertEqual(stats2.duplicates_skipped, 0)
        sink.close()

    def test_stats_counters_add_up(self) -> None:
        lines = [
            json.dumps(_make_record(event_id="evt-1")),
            json.dumps(_make_record(event_id="evt-2")),
            "bad line",
            json.dumps(_make_record(event_id="evt-3", state_of_charge=2.0)),
            json.dumps(_make_record(event_id="evt-4")),
        ]
        file_path = self._write_jsonl(lines)
        db_path = self._db_path()

        sink = SQLiteSink(db_path)
        ingestor = Ingestor(sink)
        stats = ingestor.ingest_file(file_path, "test")

        self.assertEqual(
            stats.processed_lines,
            stats.ingested + stats.quarantined + stats.duplicates_skipped,
        )
        self.assertEqual(stats.ingested, 3)
        self.assertEqual(stats.quarantined, 2)
        self.assertEqual(stats.processed_lines, 5)
        sink.close()


if __name__ == "__main__":
    unittest.main()
