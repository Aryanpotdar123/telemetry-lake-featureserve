"""Tests for telemetry_lake.simulator."""

import json
import tempfile
import unittest
from pathlib import Path

from telemetry_lake.config import SimulationConfig
from telemetry_lake.schemas import QualityStatus, TelemetryRecord
from telemetry_lake.simulator import BatteryTelemetrySimulator, write_jsonl


class TestSimulatorDeterminism(unittest.TestCase):

    def test_deterministic_output(self) -> None:
        config = SimulationConfig(num_devices=3, samples_per_device=50, seed=123)
        sim = BatteryTelemetrySimulator(config)
        records_a = sim.generate()
        sim_b = BatteryTelemetrySimulator(config)
        records_b = sim_b.generate()
        self.assertEqual(len(records_a), len(records_b))
        for a, b in zip(records_a, records_b):
            self.assertEqual(a.event_id, b.event_id)
            self.assertEqual(a.voltage_v, b.voltage_v)
            self.assertEqual(a.current_a, b.current_a)

    def test_unique_event_ids(self) -> None:
        config = SimulationConfig(num_devices=5, samples_per_device=100, seed=42)
        sim = BatteryTelemetrySimulator(config)
        records = sim.generate()
        ids = [r.event_id for r in records]
        self.assertEqual(len(ids), len(set(ids)))

    def test_monotonic_timestamps_per_device(self) -> None:
        config = SimulationConfig(num_devices=4, samples_per_device=60, seed=7)
        sim = BatteryTelemetrySimulator(config)
        records = sim.generate()
        # Group by device
        by_device: dict[str, list] = {}
        for r in records:
            by_device.setdefault(r.device_id, []).append(r)
        for device_id, dev_records in by_device.items():
            for i in range(1, len(dev_records)):
                self.assertGreater(dev_records[i].timestamp, dev_records[i - 1].timestamp)

    def test_configured_record_count(self) -> None:
        config = SimulationConfig(num_devices=6, samples_per_device=200, seed=99)
        sim = BatteryTelemetrySimulator(config)
        records = sim.generate()
        self.assertEqual(len(records), 6 * 200)

    def test_anomaly_injection_occurs(self) -> None:
        config = SimulationConfig(num_devices=5, samples_per_device=120, seed=42, anomaly_rate=0.08)
        sim = BatteryTelemetrySimulator(config)
        records = sim.generate()
        anomalous = [r for r in records if r.anomaly is not None]
        self.assertGreater(len(anomalous), 0)
        # Anomalous records should have non-GOOD quality
        for r in anomalous:
            self.assertIn(r.quality, (QualityStatus.DEGRADED, QualityStatus.BAD))

    def test_jsonl_round_trip(self) -> None:
        config = SimulationConfig(num_devices=2, samples_per_device=10, seed=55)
        sim = BatteryTelemetrySimulator(config)
        records = sim.generate()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.jsonl"
            write_jsonl(path, records)
            self.assertTrue(path.exists())
            loaded: list[TelemetryRecord] = []
            with open(path, "r") as f:
                for line in f:
                    data = json.loads(line)
                    loaded.append(TelemetryRecord.from_dict(data))
            self.assertEqual(len(loaded), len(records))
            for orig, rest in zip(records, loaded):
                self.assertEqual(orig.event_id, rest.event_id)
                self.assertEqual(orig.voltage_v, rest.voltage_v)


if __name__ == "__main__":
    unittest.main()
