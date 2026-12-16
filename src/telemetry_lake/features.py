"""Stage 3: Temporal windowed feature engineering for battery telemetry.

Provides pure functions for computing window features, building sliding-window
feature rows, leakage-safe temporal splits, and leakage detection.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from typing import Optional

from telemetry_lake.schemas import TelemetryRecord


@dataclass(frozen=True)
class FeatureRow:
    """A single feature row produced by sliding-window feature engineering."""
    entity_id: str
    window_end: datetime
    as_of: datetime
    telemetry_record_count: int
    telemetry_voltage_mean: float
    telemetry_voltage_std: float
    telemetry_voltage_min: float
    telemetry_voltage_max: float
    telemetry_current_mean: float
    telemetry_temperature_mean: float
    telemetry_temperature_max: float
    telemetry_temperature_slope_c_per_s: float
    telemetry_soc_delta: float
    telemetry_soh_mean: float
    telemetry_anomaly_count: int
    telemetry_quality_bad_count: int
    telemetry_time_span_s: float
    label_soc: float
    label_soh: float
    label_anomaly: Optional[str]
    label_quality: str


def compute_window_features(records: list[TelemetryRecord]) -> dict:
    """Compute window/aggregate features over a list of records in time order.

    Returns a dict with keys matching the feature columns (without prefix).
    """
    n = len(records)
    voltages = [r.voltage_v for r in records]
    currents = [r.current_a for r in records]
    temps = [r.temperature_c for r in records]
    socs = [r.state_of_charge for r in records]
    sohs = [r.state_of_health for r in records]

    voltage_mean = statistics.mean(voltages)
    voltage_std = statistics.stdev(voltages) if n > 1 else 0.0
    voltage_min = min(voltages)
    voltage_max = max(voltages)
    current_mean = statistics.mean(currents)
    temperature_mean = statistics.mean(temps)
    temperature_max = max(temps)

    # Least-squares slope of temperature vs epoch seconds
    timestamps_s = [r.timestamp.timestamp() for r in records]
    if n > 1 and (timestamps_s[-1] - timestamps_s[0]) != 0:
        t_mean = statistics.mean(timestamps_s)
        temp_mean = statistics.mean(temps)
        numerator = sum((t - t_mean) * (temp - temp_mean) for t, temp in zip(timestamps_s, temps))
        denominator = sum((t - t_mean) ** 2 for t in timestamps_s)
        temperature_slope_c_per_s = numerator / denominator if denominator != 0 else 0.0
    else:
        temperature_slope_c_per_s = 0.0

    soc_delta = socs[-1] - socs[0]
    soh_mean = statistics.mean(sohs)
    anomaly_count = sum(1 for r in records if r.anomaly is not None)
    quality_bad_count = sum(1 for r in records if r.quality.value == "bad")
    time_span_s = (records[-1].timestamp - records[0].timestamp).total_seconds()

    return {
        "telemetry_record_count": n,
        "telemetry_voltage_mean": voltage_mean,
        "telemetry_voltage_std": voltage_std,
        "telemetry_voltage_min": voltage_min,
        "telemetry_voltage_max": voltage_max,
        "telemetry_current_mean": current_mean,
        "telemetry_temperature_mean": temperature_mean,
        "telemetry_temperature_max": temperature_max,
        "telemetry_temperature_slope_c_per_s": temperature_slope_c_per_s,
        "telemetry_soc_delta": soc_delta,
        "telemetry_soh_mean": soh_mean,
        "telemetry_anomaly_count": anomaly_count,
        "telemetry_quality_bad_count": quality_bad_count,
        "telemetry_time_span_s": time_span_s,
    }


def build_feature_rows(
    records: list[TelemetryRecord], window_size: int, stride: int
) -> list[FeatureRow]:
    """Group records by device_id preserving input order, then slide a window.

    Only full windows of exactly window_size records are emitted.
    Windows never cross device boundaries.
    """
    # Group by device_id preserving insertion order
    device_records: dict[str, list[TelemetryRecord]] = {}
    for r in records:
        device_records.setdefault(r.device_id, []).append(r)

    rows: list[FeatureRow] = []
    for device_id in sorted(device_records.keys()):
        dev_recs = device_records[device_id]
        n = len(dev_recs)
        # Slide window: start positions 0, stride, 2*stride, ...
        start = 0
        while start + window_size <= n:
            window = dev_recs[start : start + window_size]
            feats = compute_window_features(window)
            last_record = window[-1]
            window_end = last_record.timestamp
            rows.append(FeatureRow(
                entity_id=device_id,
                window_end=window_end,
                as_of=window_end,
                label_soc=last_record.state_of_charge,
                label_soh=last_record.state_of_health,
                label_anomaly=last_record.anomaly.value if last_record.anomaly else None,
                label_quality=last_record.quality.value,
                **feats,
            ))
            start += stride

    return rows


def temporal_split(
    rows: list[FeatureRow], train_frac: float, val_frac: float
) -> dict[str, list[FeatureRow]]:
    """Split rows into train/val/test by global temporal ordering.

    Leakage rationale: splits are separated by time — all training rows have
    as_of timestamps <= all validation rows <= all test rows. This ensures
    no future information leaks into the training set, which is critical for
    time-series prediction tasks.

    Rows are sorted by (as_of, entity_id) for deterministic ordering.
    No shuffling is performed.
    """
    sorted_rows = sorted(rows, key=lambda r: (r.as_of, r.entity_id))
    n = len(sorted_rows)
    train_end = int(n * train_frac)
    val_end = train_end + int(n * val_frac)

    return {
        "train": sorted_rows[:train_end],
        "val": sorted_rows[train_end:val_end],
        "test": sorted_rows[val_end:],
    }


def detect_leakage(
    train: list[FeatureRow], test: list[FeatureRow]
) -> list[str]:
    """Detect temporal leakage between train and test splits.

    Returns human-readable violation descriptions. Empty list means clean.
    Checks that no train row has as_of >= any test row as_of.
    """
    violations: list[str] = []
    if not train or not test:
        return violations

    train_max_as_of = max(r.as_of for r in train)
    test_min_as_of = min(r.as_of for r in test)

    if train_max_as_of >= test_min_as_of:
        violations.append(
            f"Temporal leakage: max train as_of ({train_max_as_of.isoformat()}) "
            f">= min test as_of ({test_min_as_of.isoformat()})"
        )

    # Check entity overlap with time range issues
    train_entities = {r.entity_id for r in train}
    test_entities = {r.entity_id for r in test}
    shared_entities = train_entities & test_entities
    if shared_entities:
        # For shared entities, verify temporal separation
        for entity_id in sorted(shared_entities):
            entity_train = [r for r in train if r.entity_id == entity_id]
            entity_test = [r for r in test if r.entity_id == entity_id]
            entity_train_max = max(r.as_of for r in entity_train)
            entity_test_min = min(r.as_of for r in entity_test)
            if entity_train_max >= entity_test_min:
                violations.append(
                    f"Entity '{entity_id}' leakage: train max as_of "
                    f"({entity_train_max.isoformat()}) >= test min as_of "
                    f"({entity_test_min.isoformat()})"
                )

    return violations
