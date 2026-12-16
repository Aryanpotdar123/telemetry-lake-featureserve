"""TelemetryLake + FeatureServe — battery telemetry simulation and feature serving."""

__version__: str = "0.1.0"

from telemetry_lake.config import ProjectPaths, SimulationConfig
from telemetry_lake.schemas import AnomalyType, QualityStatus, TelemetryRecord
from telemetry_lake.simulator import BatteryTelemetrySimulator, write_jsonl

__all__ = [
    "__version__",
    "AnomalyType",
    "BatteryTelemetrySimulator",
    "ProjectPaths",
    "QualityStatus",
    "SimulationConfig",
    "TelemetryRecord",
    "write_jsonl",
]
