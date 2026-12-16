"""Configuration dataclasses with validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SimulationConfig:
    """Immutable simulation parameters."""

    num_devices: int = 5
    samples_per_device: int = 120
    sample_rate_hz: float = 1.0
    seed: int = 42
    anomaly_rate: float = 0.08

    def __post_init__(self) -> None:
        if self.num_devices < 1:
            raise ValueError(f"num_devices must be >= 1, got {self.num_devices}")
        if self.samples_per_device < 1:
            raise ValueError(f"samples_per_device must be >= 1, got {self.samples_per_device}")
        if self.sample_rate_hz <= 0:
            raise ValueError(f"sample_rate_hz must be > 0, got {self.sample_rate_hz}")
        if not (0.0 <= self.anomaly_rate <= 1.0):
            raise ValueError(f"anomaly_rate must be in [0, 1], got {self.anomaly_rate}")


@dataclass(frozen=True)
class ProjectPaths:
    """Standard project directory layout."""

    root: Path = Path(".")

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def output_path(self) -> Path:
        return self.data_dir / "telemetry.jsonl"

    def ensure_data_dir(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
