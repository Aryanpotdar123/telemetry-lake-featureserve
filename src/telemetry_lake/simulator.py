"""Deterministic battery telemetry simulator."""

from __future__ import annotations

import json
import math
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from telemetry_lake.config import SimulationConfig
from telemetry_lake.schemas import AnomalyType, QualityStatus, TelemetryRecord


class BatteryTelemetrySimulator:
    """Generates deterministic battery telemetry with injected anomalies."""

    def __init__(self, config: SimulationConfig) -> None:
        self._config = config
        self._rng = __import__("random").Random(config.seed)

    def generate(self) -> list[TelemetryRecord]:
        """Generate all telemetry records."""
        records: list[TelemetryRecord] = []
        cfg = self._config
        dt = timedelta(seconds=1.0 / cfg.sample_rate_hz)
        base_time = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

        for device_idx in range(cfg.num_devices):
            device_id = f"device_{device_idx:03d}"
            # Per-device baseline parameters with deterministic variation
            base_voltage = 3.7 + self._rng.uniform(-0.2, 0.2)
            base_current = 1.0 + self._rng.uniform(-0.3, 0.3)
            base_temp = 25.0 + self._rng.uniform(-5.0, 5.0)
            base_soc = 0.85 + self._rng.uniform(-0.1, 0.1)
            base_soh = 0.95 + self._rng.uniform(-0.03, 0.0)

            # Per-device drift rates
            voltage_drift = self._rng.uniform(-0.001, 0.001)
            temp_drift = self._rng.uniform(0.01, 0.05)
            soc_drift = self._rng.uniform(-0.0005, 0.0001)

            # Track stuck sensor state
            stuck_value: Optional[float] = None
            stuck_counter = 0

            for cycle in range(cfg.samples_per_device):
                ts = base_time + dt * cycle

                # Normal evolution with noise
                noise_v = self._rng.gauss(0, 0.02)
                noise_i = self._rng.gauss(0, 0.05)
                noise_t = self._rng.gauss(0, 0.3)

                voltage = base_voltage + voltage_drift * cycle + noise_v
                current = base_current + noise_i
                temperature = base_temp + temp_drift * cycle + noise_t
                soc = max(0.0, min(1.0, base_soc + soc_drift * cycle))
                soh = max(0.0, min(1.0, base_soh - 0.00001 * cycle))

                anomaly: Optional[AnomalyType] = None
                quality = QualityStatus.GOOD

                # Anomaly injection
                if self._rng.random() < cfg.anomaly_rate:
                    anomaly = self._inject_anomaly(
                        anomaly_type=None,
                        voltage=voltage,
                        current=current,
                        temperature=temperature,
                        stuck_value=stuck_value,
                        stuck_counter=stuck_counter,
                    )
                    if anomaly == AnomalyType.VOLTAGE_SPIKE:
                        voltage = voltage * 2.5 + 3.0
                        quality = QualityStatus.DEGRADED
                    elif anomaly == AnomalyType.THERMAL_RUNAWAY:
                        temperature = temperature + 60.0 + self._rng.uniform(0, 20)
                        quality = QualityStatus.BAD
                    elif anomaly == AnomalyType.CURRENT_DROP:
                        current = current * 0.05
                        quality = QualityStatus.DEGRADED
                    elif anomaly == AnomalyType.SENSOR_STUCK:
                        if stuck_value is None:
                            stuck_value = voltage
                            stuck_counter = 1
                        else:
                            stuck_counter += 1
                        voltage = stuck_value
                        quality = QualityStatus.DEGRADED
                        if stuck_counter > 5:
                            # Reset stuck sensor after a while
                            stuck_value = None
                            stuck_counter = 0

                record = TelemetryRecord(
                    event_id=uuid.UUID(int=self._rng.getrandbits(128)).hex,
                    device_id=device_id,
                    timestamp=ts,
                    cycle_index=cycle,
                    voltage_v=round(voltage, 6),
                    current_a=round(current, 6),
                    temperature_c=round(temperature, 6),
                    state_of_charge=round(soc, 6),
                    state_of_health=round(soh, 6),
                    anomaly=anomaly,
                    quality=quality,
                )
                records.append(record)

        return records

    def _inject_anomaly(
        self,
        anomaly_type: Optional[AnomalyType],
        voltage: float,
        current: float,
        temperature: float,
        stuck_value: Optional[float],
        stuck_counter: int,
    ) -> AnomalyType:
        """Select an anomaly type randomly."""
        choices = list(AnomalyType)
        return self._rng.choice(choices)


def write_jsonl(path: Path, records: list[TelemetryRecord]) -> None:
    """Write records as newline-delimited JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record.to_dict()) + "\n")
