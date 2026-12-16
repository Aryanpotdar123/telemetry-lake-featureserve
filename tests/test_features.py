"""Stage 3 tests: feature engineering, feature stores, and pipeline."""
from __future__ import annotations

import math
import os
import tempfile
import unittest
from datetime import datetime, timezone, timedelta
from typing import Optional

from telemetry_lake.schemas import TelemetryRecord, AnomalyType, QualityStatus
from telemetry_lake.features import (
    FeatureRow,
    compute_window_features,
    build_feature_rows,
    temporal_split,
    detect_leakage,
)
from telemetry_lake.feature_store import (
    SQLiteOfflineStore,
    SQLiteOnlineStore,
    materialize,
    verify_parity,
)


def _make_record(
    device_id: str = "dev1",
    ts_offset_s: int = 0,
    voltage: float = 3.7,
    current: float = 1.0,
    temperature: float = 25.0,
    soc: float = 0.8,
    soh: float = 0.95,
    anomaly: Optional[AnomalyType] = None,
    quality: QualityStatus = QualityStatus.GOOD,
    base_time: datetime | None = None,
    event_id: str = "evt1",
) -> TelemetryRecord:
    """Helper to create a TelemetryRecord with sensible defaults."""
    if base_time is None:
        base_time = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    ts = base_time + timedelta(seconds=ts_offset_s)
    return TelemetryRecord(
        event_id=event_id,
        device_id=device_id,
        timestamp=ts,
        cycle_index=0,
        voltage_v=voltage,
        current_a=current,
        temperature_c=temperature,
        state_of_charge=soc,
        state_of_health=soh,
        anomaly=anomaly,
        quality=quality,
    )


class TestWindowFeatures(unittest.TestCase):
    """Test compute_window_features math correctness."""

    def test_basic_features(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        records = [
            _make_record(voltage=3.0, current=1.0, temperature=20.0, soc=0.5,
                         soh=0.9, base_time=base, ts_offset_s=0),
            _make_record(voltage=4.0, current=2.0, temperature=30.0, soc=0.7,
                         soh=0.8, base_time=base, ts_offset_s=10),
            _make_record(voltage=5.0, current=3.0, temperature=40.0, soc=0.9,
                         soh=0.85, base_time=base, ts_offset_s=20),
        ]
        feats = compute_window_features(records)
        self.assertEqual(feats["telemetry_record_count"], 3)
        self.assertAlmostEqual(feats["telemetry_voltage_mean"], 4.0)
        self.assertAlmostEqual(feats["telemetry_voltage_min"], 3.0)
        self.assertAlmostEqual(feats["telemetry_voltage_max"], 5.0)
        self.assertAlmostEqual(feats["telemetry_soc_delta"], 0.4)  # 0.9 - 0.5
        self.assertAlmostEqual(feats["telemetry_current_mean"], 2.0)
        self.assertAlmostEqual(feats["telemetry_temperature_mean"], 30.0)
        self.assertAlmostEqual(feats["telemetry_temperature_max"], 40.0)
        self.assertAlmostEqual(feats["telemetry_soh_mean"], 0.85)
        self.assertAlmostEqual(feats["telemetry_time_span_s"], 20.0)

    def test_temperature_slope_positive(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        records = [
            _make_record(temperature=20.0, base_time=base, ts_offset_s=0),
            _make_record(temperature=30.0, base_time=base, ts_offset_s=10),
            _make_record(temperature=40.0, base_time=base, ts_offset_s=20),
        ]
        feats = compute_window_features(records)
        # Slope should be positive (temperature increasing)
        self.assertGreater(feats["telemetry_temperature_slope_c_per_s"], 0)
        # Expected slope: (40-20)/20 = 1.0 deg/s
        self.assertAlmostEqual(feats["telemetry_temperature_slope_c_per_s"], 1.0, places=5)

    def test_anomaly_count(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        records = [
            _make_record(anomaly=None, base_time=base, ts_offset_s=0),
            _make_record(anomaly=AnomalyType.VOLTAGE_SPIKE, base_time=base, ts_offset_s=1),
            _make_record(anomaly=AnomalyType.VOLTAGE_SPIKE, base_time=base, ts_offset_s=2),
            _make_record(anomaly=None, base_time=base, ts_offset_s=3),
        ]
        feats = compute_window_features(records)
        self.assertEqual(feats["telemetry_anomaly_count"], 2)

    def test_single_record_std_zero(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        records = [_make_record(voltage=3.7, base_time=base)]
        feats = compute_window_features(records)
        self.assertEqual(feats["telemetry_voltage_std"], 0.0)
        self.assertEqual(feats["telemetry_time_span_s"], 0.0)
        self.assertEqual(feats["telemetry_temperature_slope_c_per_s"], 0.0)


class TestSlidingWindows(unittest.TestCase):
    """Test build_feature_rows sliding window logic."""

    def test_correct_window_count(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        records = [
            _make_record(device_id="dev1", ts_offset_s=i * 10, base_time=base,
                         event_id=f"e{i}")
            for i in range(10)
        ]
        rows = build_feature_rows(records, window_size=4, stride=2)
        # 10 records, window 4, stride 2: starts at 0,2,4,6 -> 4 windows
        # Actually: 0+4=4<=10, 2+4=6<=10, 4+4=8<=10, 6+4=10<=10 -> 4 windows
        self.assertEqual(len(rows), 4)

    def test_no_cross_device(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        records = []
        for i in range(6):
            records.append(_make_record(device_id="devA", ts_offset_s=i * 10,
                                        base_time=base, event_id=f"a{i}"))
        for i in range(6):
            records.append(_make_record(device_id="devB", ts_offset_s=i * 10,
                                        base_time=base, event_id=f"b{i}"))
        rows = build_feature_rows(records, window_size=4, stride=2)
        # Each device: 6 records, window 4, stride 2 -> starts 0,2 -> 2 windows each
        self.assertEqual(len(rows), 4)
        # All rows for devA should have entity_id devA
        dev_a_rows = [r for r in rows if r.entity_id == "devA"]
        self.assertEqual(len(dev_a_rows), 2)

    def test_as_of_equals_last_record_timestamp(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        records = [
            _make_record(device_id="dev1", ts_offset_s=i * 10, base_time=base,
                         event_id=f"e{i}")
            for i in range(8)
        ]
        rows = build_feature_rows(records, window_size=4, stride=4)
        # 8 records, window 4, stride 4: starts 0, 4 -> 2 windows
        self.assertEqual(len(rows), 2)
        # First window ends at record index 3 (ts_offset=30)
        expected_first_end = base + timedelta(seconds=30)
        self.assertEqual(rows[0].as_of, expected_first_end)
        # Second window ends at record index 7 (ts_offset=70)
        expected_second_end = base + timedelta(seconds=70)
        self.assertEqual(rows[1].as_of, expected_second_end)

    def test_skip_incomplete_windows(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        # Only 3 records, window_size=4 -> no full windows
        records = [
            _make_record(device_id="dev1", ts_offset_s=i * 10, base_time=base)
            for i in range(3)
        ]
        rows = build_feature_rows(records, window_size=4, stride=1)
        self.assertEqual(len(rows), 0)


class TestTemporalSplit(unittest.TestCase):
    """Test temporal_split logic."""

    def test_global_time_ordering(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        records = []
        for i in range(10):
            records.append(_make_record(device_id="devA", ts_offset_s=i * 10,
                                        base_time=base, event_id=f"a{i}"))
        for i in range(10):
            records.append(_make_record(device_id="devB", ts_offset_s=i * 10 + 5,
                                        base_time=base, event_id=f"b{i}"))
        rows = build_feature_rows(records, window_size=4, stride=2)
        splits = temporal_split(rows, train_frac=0.6, val_frac=0.2)

        # All train as_of <= all val as_of <= all test as_of
        if splits["train"] and splits["val"]:
            self.assertLessEqual(
                max(r.as_of for r in splits["train"]),
                min(r.as_of for r in splits["val"]),
            )
        if splits["val"] and splits["test"]:
            self.assertLessEqual(
                max(r.as_of for r in splits["val"]),
                min(r.as_of for r in splits["test"]),
            )

    def test_fractions_approximately_honored(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        records = [
            _make_record(device_id="dev1", ts_offset_s=i * 10, base_time=base)
            for i in range(20)
        ]
        rows = build_feature_rows(records, window_size=4, stride=1)
        splits = temporal_split(rows, train_frac=0.6, val_frac=0.2)
        total = len(rows)
        self.assertEqual(len(splits["train"]) + len(splits["val"]) + len(splits["test"]), total)
        # Train should be approximately 60% (allow for integer quantization on small N)
        self.assertAlmostEqual(len(splits["train"]) / total, 0.6, delta=1.0 / total)

    def test_every_row_assigned_once(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        records = [
            _make_record(device_id="dev1", ts_offset_s=i * 10, base_time=base)
            for i in range(10)
        ]
        rows = build_feature_rows(records, window_size=3, stride=1)
        splits = temporal_split(rows, train_frac=0.5, val_frac=0.25)
        all_split_rows = splits["train"] + splits["val"] + splits["test"]
        self.assertEqual(len(all_split_rows), len(rows))


class TestDetectLeakage(unittest.TestCase):
    """Test detect_leakage function."""

    def test_clean_split_no_violations(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        train = [
            FeatureRow(
                entity_id="dev1", window_end=base, as_of=base,
                telemetry_record_count=1, telemetry_voltage_mean=3.7,
                telemetry_voltage_std=0.0, telemetry_voltage_min=3.7,
                telemetry_voltage_max=3.7, telemetry_current_mean=1.0,
                telemetry_temperature_mean=25.0, telemetry_temperature_max=25.0,
                telemetry_temperature_slope_c_per_s=0.0, telemetry_soc_delta=0.0,
                telemetry_soh_mean=0.95, telemetry_anomaly_count=0,
                telemetry_quality_bad_count=0, telemetry_time_span_s=0.0,
                label_soc=0.8, label_soh=0.95, label_anomaly=None,
                label_quality="good",
            ),
        ]
        test = [
            FeatureRow(
                entity_id="dev1", window_end=base + timedelta(hours=1),
                as_of=base + timedelta(hours=1),
                telemetry_record_count=1, telemetry_voltage_mean=3.7,
                telemetry_voltage_std=0.0, telemetry_voltage_min=3.7,
                telemetry_voltage_max=3.7, telemetry_current_mean=1.0,
                telemetry_temperature_mean=25.0, telemetry_temperature_max=25.0,
                telemetry_temperature_slope_c_per_s=0.0, telemetry_soc_delta=0.0,
                telemetry_soh_mean=0.95, telemetry_anomaly_count=0,
                telemetry_quality_bad_count=0, telemetry_time_span_s=0.0,
                label_soc=0.8, label_soh=0.95, label_anomaly=None,
                label_quality="good",
            ),
        ]
        violations = detect_leakage(train, test)
        self.assertEqual(len(violations), 0)

    def test_leakage_detected(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        # Train row with as_of AFTER test row -> leakage
        train = [
            FeatureRow(
                entity_id="dev1", window_end=base + timedelta(hours=2),
                as_of=base + timedelta(hours=2),
                telemetry_record_count=1, telemetry_voltage_mean=3.7,
                telemetry_voltage_std=0.0, telemetry_voltage_min=3.7,
                telemetry_voltage_max=3.7, telemetry_current_mean=1.0,
                telemetry_temperature_mean=25.0, telemetry_temperature_max=25.0,
                telemetry_temperature_slope_c_per_s=0.0, telemetry_soc_delta=0.0,
                telemetry_soh_mean=0.95, telemetry_anomaly_count=0,
                telemetry_quality_bad_count=0, telemetry_time_span_s=0.0,
                label_soc=0.8, label_soh=0.95, label_anomaly=None,
                label_quality="good",
            ),
        ]
        test = [
            FeatureRow(
                entity_id="dev1", window_end=base + timedelta(hours=1),
                as_of=base + timedelta(hours=1),
                telemetry_record_count=1, telemetry_voltage_mean=3.7,
                telemetry_voltage_std=0.0, telemetry_voltage_min=3.7,
                telemetry_voltage_max=3.7, telemetry_current_mean=1.0,
                telemetry_temperature_mean=25.0, telemetry_temperature_max=25.0,
                telemetry_temperature_slope_c_per_s=0.0, telemetry_soc_delta=0.0,
                telemetry_soh_mean=0.95, telemetry_anomaly_count=0,
                telemetry_quality_bad_count=0, telemetry_time_span_s=0.0,
                label_soc=0.8, label_soh=0.95, label_anomaly=None,
                label_quality="good",
            ),
        ]
        violations = detect_leakage(train, test)
        self.assertGreater(len(violations), 0)


class TestOfflineStore(unittest.TestCase):
    """Test SQLiteOfflineStore."""

    def test_save_idempotent(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        records = [
            _make_record(device_id="dev1", ts_offset_s=i * 10, base_time=base)
            for i in range(6)
        ]
        rows = build_feature_rows(records, window_size=3, stride=3)
        with tempfile.NamedTemporaryFile(suffix=".db", delete=True) as f:
            store = SQLiteOfflineStore(f.name)
            count1 = store.save(rows)
            count2 = store.save(rows)  # idempotent
            self.assertEqual(count1, count2)
            # Verify only unique rows exist
            history = store.get_history("dev1")
            self.assertEqual(len(history), len(rows))
            store.close()

    def test_get_features_point_in_time(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        records = [
            _make_record(device_id="dev1", ts_offset_s=i * 10, base_time=base)
            for i in range(6)
        ]
        rows = build_feature_rows(records, window_size=3, stride=3)
        with tempfile.NamedTemporaryFile(suffix=".db", delete=True) as f:
            store = SQLiteOfflineStore(f.name)
            store.save(rows)
            # Lookup first row
            first_row = rows[0]
            result = store.get_features("dev1", first_row.as_of.isoformat())
            self.assertIsNotNone(result)
            self.assertEqual(result["entity_id"], "dev1")
            store.close()

    def test_get_history_ordered(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        records = [
            _make_record(device_id="dev1", ts_offset_s=i * 10, base_time=base)
            for i in range(10)
        ]
        rows = build_feature_rows(records, window_size=3, stride=1)
        with tempfile.NamedTemporaryFile(suffix=".db", delete=True) as f:
            store = SQLiteOfflineStore(f.name)
            store.save(rows)
            history = store.get_history("dev1")
            # Should be ordered by as_of
            as_ofs = [r["as_of"] for r in history]
            self.assertEqual(as_ofs, sorted(as_ofs))
            store.close()


class TestOnlineStoreAndMaterialize(unittest.TestCase):
    """Test SQLiteOnlineStore, materialize, and verify_parity."""

    def test_materialize_only_latest(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        records = [
            _make_record(device_id="dev1", ts_offset_s=i * 10, base_time=base)
            for i in range(10)
        ]
        rows = build_feature_rows(records, window_size=3, stride=3)
        with tempfile.NamedTemporaryFile(suffix=".db", delete=True) as f_off:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=True) as f_on:
                offline = SQLiteOfflineStore(f_off.name)
                online = SQLiteOnlineStore(f_on.name)
                offline.save(rows)
                count = materialize(offline, online)
                self.assertEqual(count, 1)  # one entity
                # Online should have the latest as_of
                latest = online.get_latest("dev1")
                self.assertIn("_as_of", latest)
                # The latest as_of should match the last row
                last_as_of = max(r.as_of.isoformat() for r in rows)
                self.assertEqual(latest["_as_of"], last_as_of)
                offline.close()
                online.close()

    def test_second_materialize_stable(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        records = [
            _make_record(device_id="dev1", ts_offset_s=i * 10, base_time=base)
            for i in range(10)
        ]
        rows = build_feature_rows(records, window_size=3, stride=3)
        with tempfile.NamedTemporaryFile(suffix=".db", delete=True) as f_off:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=True) as f_on:
                offline = SQLiteOfflineStore(f_off.name)
                online = SQLiteOnlineStore(f_on.name)
                offline.save(rows)
                materialize(offline, online)
                latest1 = online.get_latest("dev1")
                # Second materialize should not regress
                materialize(offline, online)
                latest2 = online.get_latest("dev1")
                self.assertEqual(latest1["_as_of"], latest2["_as_of"])
                offline.close()
                online.close()

    def test_parity_check_clean(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        records = [
            _make_record(device_id="dev1", ts_offset_s=i * 10, base_time=base)
            for i in range(6)
        ]
        rows = build_feature_rows(records, window_size=3, stride=3)
        with tempfile.NamedTemporaryFile(suffix=".db", delete=True) as f_off:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=True) as f_on:
                offline = SQLiteOfflineStore(f_off.name)
                online = SQLiteOnlineStore(f_on.name)
                offline.save(rows)
                materialize(offline, online)
                mismatches = verify_parity(offline, online, ["dev1"])
                self.assertEqual(len(mismatches), 0)
                offline.close()
                online.close()

    def test_parity_check_tampered(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        records = [
            _make_record(device_id="dev1", ts_offset_s=i * 10, base_time=base)
            for i in range(6)
        ]
        rows = build_feature_rows(records, window_size=3, stride=3)
        with tempfile.NamedTemporaryFile(suffix=".db", delete=True) as f_off:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=True) as f_on:
                offline = SQLiteOfflineStore(f_off.name)
                online = SQLiteOnlineStore(f_on.name)
                offline.save(rows)
                materialize(offline, online)
                # Tamper with online store
                online._conn.execute(
                    "UPDATE online_features SET feature_value = 'tampered' "
                    "WHERE feature_name = 'telemetry_voltage_mean'"
                )
                online._conn.commit()
                mismatches = verify_parity(offline, online, ["dev1"])
                self.assertGreater(len(mismatches), 0)
                offline.close()
                online.close()


class TestEndToEndMiniPipeline(unittest.TestCase):
    """End-to-end mini pipeline: 2 devices x 20 records."""

    def test_full_pipeline(self):
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        records = []
        for dev in ["devA", "devB"]:
            for i in range(20):
                records.append(_make_record(
                    device_id=dev,
                    ts_offset_s=i * 10,
                    voltage=3.5 + 0.1 * (i % 5),
                    current=1.0 + 0.5 * (i % 3),
                    temperature=25.0 + i * 0.5,
                    soc=0.5 + 0.02 * i,
                    soh=0.95 - 0.001 * i,
                    anomaly=AnomalyType.VOLTAGE_SPIKE if i == 10 else None,
                    quality=QualityStatus.GOOD if i % 4 != 0 else QualityStatus.BAD,
                    base_time=base,
                    event_id=f"{dev}_e{i}",
                ))

        # Build features
        rows = build_feature_rows(records, window_size=5, stride=3)
        self.assertGreater(len(rows), 0)

        # Temporal split
        splits = temporal_split(rows, train_frac=0.6, val_frac=0.2)
        total = len(splits["train"]) + len(splits["val"]) + len(splits["test"])
        self.assertEqual(total, len(rows))

        # Offline store
        with tempfile.NamedTemporaryFile(suffix=".db", delete=True) as f_off:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=True) as f_on:
                offline = SQLiteOfflineStore(f_off.name)
                online = SQLiteOnlineStore(f_on.name)

                # Save all splits
                for split_name in ("train", "val", "test"):
                    offline.save(splits[split_name])

                # Materialize
                mat_count = materialize(offline, online)
                self.assertEqual(mat_count, 2)  # 2 entities

                # Parity check
                entity_ids = sorted(set(r.entity_id for r in rows))
                mismatches = verify_parity(offline, online, entity_ids)
                self.assertEqual(len(mismatches), 0)

                # Leakage check
                violations = detect_leakage(splits["train"], splits["test"])
                self.assertEqual(len(violations), 0)

                offline.close()
                online.close()


if __name__ == "__main__":
    unittest.main()
