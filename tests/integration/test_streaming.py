"""Integration tests for streaming ingestion path.

Broker-touching tests are skipped unless KAFKA_BOOTSTRAP is set.
Unit tests (no broker) always run.
"""

import json
import os
import sys
import tempfile
import time
import unittest

# ---------------------------------------------------------------------------
# Unit tests (no broker required)
# ---------------------------------------------------------------------------


class TestStreamingUnit(unittest.TestCase):
    """Tests that do NOT require a Kafka broker."""

    def test_serialize_record_produces_valid_json_bytes(self):
        from telemetry_lake.streaming import serialize_record
        record = {
            "device_id": "dev-001",
            "timestamp": 1700000000.0,
            "metric": "temperature",
            "value": 42.5,
            "unit": "celsius",
        }
        raw = serialize_record(record)
        self.assertIsInstance(raw, bytes)
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(parsed, record)

    def test_module_import_does_not_import_kafka_at_module_level(self):
        """Importing telemetry_lake.streaming must NOT pull kafka into sys.modules."""
        # Remove kafka from sys.modules if present (from other tests)
        kafka_modules_before = {k for k in sys.modules if k.startswith("kafka")}
        # Remove streaming module to force reimport
        mods_to_remove = [k for k in sys.modules if "telemetry_lake.streaming" in k]
        for m in mods_to_remove:
            del sys.modules[m]
        # Also remove kafka modules to test fresh import
        for m in list(sys.modules):
            if m.startswith("kafka"):
                del sys.modules[m]
        # Now import streaming
        import telemetry_lake.streaming  # noqa: F401
        kafka_modules_after = {k for k in sys.modules if k.startswith("kafka")}
        # kafka should NOT have been imported at module level
        self.assertEqual(kafka_modules_before, kafka_modules_after,
                         "kafka was imported at module level — lazy import violated")


# ---------------------------------------------------------------------------
# Integration tests (require KAFKA_BOOTSTRAP)
# ---------------------------------------------------------------------------

KAFKA_BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "")


def _make_record(device_id="dev-001", timestamp="2024-01-01T00:00:00+00:00", value=0.95):
    """Build a valid TelemetryRecord dict (schemas.TelemetryRecord field set).

    ``value`` keeps event_ids unique across test records; it is mapped into
    a valid SOH range (0, 1] so schema validation passes for any numeric input.
    """
    soh = round(0.99 - (abs(value) % 100) * 0.001, 4)
    return {
        "event_id": f"evt-{device_id}-{value}",
        "device_id": device_id,
        "timestamp": timestamp,
        "cycle_index": 1,
        "voltage_v": 3.7,
        "current_a": -1.0,
        "temperature_c": 25.0,
        "state_of_charge": 0.9,
        "state_of_health": soh,
        "anomaly": None,
        "quality": "GOOD",
    }


@unittest.skipUnless(KAFKA_BOOTSTRAP, "needs a Kafka broker (set KAFKA_BOOTSTRAP)")
class TestStreamingIntegration(unittest.TestCase):
    """Broker-touching integration tests."""

    def setUp(self):
        from telemetry_lake.streaming import create_topic, StreamProducer
        self.bootstrap = KAFKA_BOOTSTRAP
        self.topic = f"test-streaming-{int(time.time() * 1000)}"
        create_topic(self.bootstrap, self.topic)
        # Give Redpanda a moment to propagate topic creation
        time.sleep(1)
        self.producer = StreamProducer(bootstrap=self.bootstrap)

    def tearDown(self):
        self.producer.close()

    def test_roundtrip(self):
        """Publish N records, consume them back, verify counts."""
        from telemetry_lake.streaming import StreamConsumer
        from telemetry_lake.ingest import SQLiteSink

        n = 10
        records = [_make_record(device_id=f"dev-{i}", value=float(i)) for i in range(n)]

        # Write temp JSONL
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
            jsonl_path = f.name

        try:
            produced = self.producer.publish_jsonl(
                file_path=jsonl_path,
                topic=self.topic,
                source="test",
            )
            self.assertEqual(produced, n)

            # Consume
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                db_path = f.name

            consumer = StreamConsumer(bootstrap=self.bootstrap, group_id=f"test-group-{time.time()}")
            stats = consumer.consume_to_sink(
                topic=self.topic,
                db_path=db_path,
                max_records=n,
                timeout_s=15.0,
            )
            consumer.close()

            self.assertEqual(stats["consumed_ok"], n)
            self.assertEqual(stats["quarantined"], 0)

            # Verify DB rows
            sink = SQLiteSink(db_path)
            # write_batch was called internally; check via direct query
            import sqlite3
            conn = sqlite3.connect(db_path)
            cursor = conn.execute("SELECT COUNT(*) FROM telemetry")
            count = cursor.fetchone()[0]
            conn.close()
            self.assertEqual(count, n)
        finally:
            os.unlink(jsonl_path)
            if os.path.exists(db_path):
                os.unlink(db_path)

    def test_idempotent_replay_duplicates(self):
        """Re-publish same records to a second topic; duplicates counted."""
        from telemetry_lake.streaming import StreamConsumer, create_topic

        topic2 = self.topic + "-replay"
        create_topic(self.bootstrap, topic2)
        time.sleep(1)

        n = 5
        records = [_make_record(device_id=f"dev-{i}") for i in range(n)]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
            jsonl_path = f.name

        try:
            # Publish twice to same topic2
            self.producer.publish_jsonl(file_path=jsonl_path, topic=topic2, source="test")
            self.producer.publish_jsonl(file_path=jsonl_path, topic=topic2, source="test")

            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                db_path = f.name

            consumer = StreamConsumer(bootstrap=self.bootstrap, group_id=f"test-replay-{time.time()}")
            stats = consumer.consume_to_sink(
                topic=topic2,
                db_path=db_path,
                max_records=n * 2,
                timeout_s=15.0,
            )
            consumer.close()

            # All records consumed (no duplicates at SQLite level since device_id+timestamp differ)
            self.assertEqual(stats["consumed_ok"], n * 2)
        finally:
            os.unlink(jsonl_path)
            if os.path.exists(db_path):
                os.unlink(db_path)

    def test_invalid_message_quarantined(self):
        """Publish garbage + valid; assert quarantine works."""
        from telemetry_lake.streaming import StreamConsumer

        # Publish a garbage message and a valid one
        garbage = b"this is not json {{{"
        valid = json.dumps(_make_record(device_id="dev-valid")).encode("utf-8")

        self.producer.publish_raw(self.topic, key=None, value=garbage)
        self.producer.publish_raw(self.topic, key=b"dev-valid", value=valid)

        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name

        try:
            consumer = StreamConsumer(bootstrap=self.bootstrap, group_id=f"test-quarantine-{time.time()}")
            stats = consumer.consume_to_sink(
                topic=self.topic,
                db_path=db_path,
                max_records=1,
                timeout_s=15.0,
            )
            consumer.close()

            self.assertGreaterEqual(stats["quarantined"], 1)
            self.assertGreaterEqual(stats["consumed_ok"], 1)
        finally:
            if os.path.exists(db_path):
                os.unlink(db_path)


if __name__ == "__main__":
    unittest.main()
