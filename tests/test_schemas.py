"""Tests for telemetry_lake.schemas."""

import unittest
from datetime import datetime, timezone

from telemetry_lake.schemas import AnomalyType, QualityStatus, TelemetryRecord


def _valid_record(**overrides) -> TelemetryRecord:
    defaults = dict(
        event_id="evt-001",
        device_id="device_000",
        timestamp=datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
        cycle_index=0,
        voltage_v=3.7,
        current_a=1.0,
        temperature_c=25.0,
        state_of_charge=0.85,
        state_of_health=0.95,
        anomaly=None,
        quality=QualityStatus.GOOD,
    )
    defaults.update(overrides)
    return TelemetryRecord(**defaults)


class TestTelemetryRecordValidation(unittest.TestCase):

    def test_valid_record_creation(self) -> None:
        rec = _valid_record()
        self.assertEqual(rec.event_id, "evt-001")
        self.assertEqual(rec.quality, QualityStatus.GOOD)
        self.assertIsNone(rec.anomaly)

    def test_bad_soc_raises(self) -> None:
        with self.assertRaises(ValueError):
            _valid_record(state_of_charge=1.5)

    def test_negative_soc_raises(self) -> None:
        with self.assertRaises(ValueError):
            _valid_record(state_of_charge=-0.1)

    def test_naive_timestamp_raises(self) -> None:
        with self.assertRaises(ValueError):
            _valid_record(timestamp=datetime(2024, 1, 1))

    def test_invalid_current_raises(self) -> None:
        with self.assertRaises(ValueError):
            _valid_record(current_a=float("inf"))

    def test_invalid_voltage_raises(self) -> None:
        with self.assertRaises(ValueError):
            _valid_record(voltage_v=float("nan"))

    def test_empty_event_id_raises(self) -> None:
        with self.assertRaises(ValueError):
            _valid_record(event_id="")

    def test_empty_device_id_raises(self) -> None:
        with self.assertRaises(ValueError):
            _valid_record(device_id="  ")

    def test_dict_round_trip(self) -> None:
        rec = _valid_record(
            anomaly=AnomalyType.VOLTAGE_SPIKE,
            quality=QualityStatus.DEGRADED,
        )
        d = rec.to_dict()
        restored = TelemetryRecord.from_dict(d)
        self.assertEqual(rec.event_id, restored.event_id)
        self.assertEqual(rec.device_id, restored.device_id)
        self.assertEqual(rec.timestamp, restored.timestamp)
        self.assertEqual(rec.voltage_v, restored.voltage_v)
        self.assertEqual(rec.current_a, restored.current_a)
        self.assertEqual(rec.temperature_c, restored.temperature_c)
        self.assertEqual(rec.state_of_charge, restored.state_of_charge)
        self.assertEqual(rec.state_of_health, restored.state_of_health)
        self.assertEqual(rec.anomaly, restored.anomaly)
        self.assertEqual(rec.quality, restored.quality)


if __name__ == "__main__":
    unittest.main()
