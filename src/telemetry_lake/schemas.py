"""Telemetry record schemas with validation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


class AnomalyType(Enum):
    """Types of injected anomalies."""

    VOLTAGE_SPIKE = "VOLTAGE_SPIKE"
    THERMAL_RUNAWAY = "THERMAL_RUNAWAY"
    CURRENT_DROP = "CURRENT_DROP"
    SENSOR_STUCK = "SENSOR_STUCK"


class QualityStatus(Enum):
    """Data quality classification."""

    GOOD = "GOOD"
    DEGRADED = "DEGRADED"
    BAD = "BAD"


@dataclass(frozen=True)
class TelemetryRecord:
    """A single validated telemetry reading."""

    event_id: str
    device_id: str
    timestamp: datetime  # must be timezone-aware
    cycle_index: int
    voltage_v: float
    current_a: float
    temperature_c: float
    state_of_charge: float
    state_of_health: float
    anomaly: Optional[AnomalyType] = None
    quality: QualityStatus = QualityStatus.GOOD

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        if not self.event_id or not self.event_id.strip():
            raise ValueError("event_id must be non-empty")
        if not self.device_id or not self.device_id.strip():
            raise ValueError("device_id must be non-empty")
        if self.timestamp.tzinfo is None:
            raise ValueError("timestamp must be timezone-aware")
        if not math.isfinite(self.voltage_v):
            raise ValueError(f"voltage_v must be finite, got {self.voltage_v}")
        if not math.isfinite(self.current_a):
            raise ValueError(f"current_a must be finite, got {self.current_a}")
        if not math.isfinite(self.temperature_c):
            raise ValueError(f"temperature_c must be finite, got {self.temperature_c}")
        if not (0.0 <= self.state_of_charge <= 1.0):
            raise ValueError(f"state_of_charge must be in [0, 1], got {self.state_of_charge}")
        if not (0.0 <= self.state_of_health <= 1.0):
            raise ValueError(f"state_of_health must be in [0, 1], got {self.state_of_health}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dictionary."""
        return {
            "event_id": self.event_id,
            "device_id": self.device_id,
            "timestamp": self.timestamp.isoformat(),
            "cycle_index": self.cycle_index,
            "voltage_v": self.voltage_v,
            "current_a": self.current_a,
            "temperature_c": self.temperature_c,
            "state_of_charge": self.state_of_charge,
            "state_of_health": self.state_of_health,
            "anomaly": self.anomaly.value if self.anomaly else None,
            "quality": self.quality.value,
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> TelemetryRecord:
        """Deserialize from a dictionary."""
        anomaly_raw = data.get("anomaly")
        quality_raw = data.get("quality", "GOOD")
        return TelemetryRecord(
            event_id=data["event_id"],
            device_id=data["device_id"],
            timestamp=datetime.fromisoformat(data["timestamp"]),
            cycle_index=data["cycle_index"],
            voltage_v=data["voltage_v"],
            current_a=data["current_a"],
            temperature_c=data["temperature_c"],
            state_of_charge=data["state_of_charge"],
            state_of_health=data["state_of_health"],
            anomaly=AnomalyType(anomaly_raw) if anomaly_raw else None,
            quality=QualityStatus(quality_raw),
        )
