"""Tests for the NASA Li-ion battery adapter.

Uses synthetic fixtures to avoid dependency on real .mat files.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np

from telemetry_lake.schemas import QualityStatus, TelemetryRecord
from telemetry_lake.nasa import (
    NasaDataError,
    cycle_arrays,
    derive_soc,
    export_records,
    iter_discharge_cycles,
    load_battery,
    map_cycle_to_records,
)


def make_cycles_struct(types: list[str], discharge_fields: list[dict]) -> np.ndarray:
    """Build a synthetic (1, N) structured array mirroring NASA .mat nesting.

    Parameters
    ----------
    types : list[str]
        Cycle type labels ('charge', 'discharge', 'impedance').
    discharge_fields : list[dict]
        For each discharge cycle, a dict with keys:
        Voltage_measured, Current_measured, Temperature_measured,
        Current_load, Voltage_load, Time, Capacity.

    Returns
    -------
    np.ndarray
        Shape (1, N) structured array with dtype=object fields.
    """
    n = len(types)
    dtype = np.dtype([
        ("type", object),
        ("ambient_temperature", object),
        ("time", object),
        ("data", object),
    ])
    arr = np.empty((1, n), dtype=dtype)

    discharge_idx = 0
    for i, t in enumerate(types):
        arr[0, i]["type"] = np.array([t], dtype=object)
        arr[0, i]["ambient_temperature"] = np.array([24.0])
        arr[0, i]["time"] = np.array([0.0])

        if t == "discharge":
            fields = discharge_fields[discharge_idx]
            discharge_idx += 1
            # Build a structured void mimicking the real data
            void_dtype = np.dtype([
                ("Voltage_measured", object),
                ("Current_measured", object),
                ("Temperature_measured", object),
                ("Current_load", object),
                ("Voltage_load", object),
                ("Time", object),
                ("Capacity", object),
            ])
            void = np.empty(1, dtype=void_dtype)[0]
            for key in void_dtype.names:
                void[key] = np.asarray(fields[key], dtype=np.float64)
            # Wrap in nested object array to mimic real structure
            arr[0, i]["data"] = np.array([[void]], dtype=object)
        else:
            # Use empty float arrays instead of None so savemat can serialize
            arr[0, i]["data"] = np.array([[np.array([], dtype=float)]], dtype=object)

    return arr


def make_simple_discharge_fields(n_samples: int = 100, capacity: float = 1.85) -> dict:
    """Create a simple discharge field dict for testing."""
    time_s = np.linspace(0, 1800, n_samples)
    current = np.full(n_samples, -2.0)
    voltage = np.linspace(4.2, 3.0, n_samples)
    temperature = np.full(n_samples, 24.0)
    return {
        "Voltage_measured": voltage,
        "Current_measured": current,
        "Temperature_measured": temperature,
        "Current_load": np.full(n_samples, -2.0),
        "Voltage_load": np.full(n_samples, 4.0),
        "Time": time_s,
        "Capacity": np.array([capacity]),
    }


class TestLoadBattery(unittest.TestCase):
    """Test load_battery with savemat round-trip and monkeypatch."""

    def test_savemat_roundtrip(self):
        """Save synthetic data via scipy.io.savemat and load it back."""
        from scipy.io import savemat

        types = ["charge", "discharge", "discharge", "impedance"]
        fields = [make_simple_discharge_fields(50, 1.85) for _ in range(2)]
        cycles_struct = make_cycles_struct(types, fields)

        # Build the nested dict structure that savemat expects
        # The real structure is: {"B0005": structured_array_shape_(1,1)}
        # where [0,0] is the (1,N) cycles array
        wrapper = np.empty((1, 1), dtype=object)
        wrapper[0, 0] = cycles_struct

        with tempfile.NamedTemporaryFile(suffix=".mat", delete=False) as f:
            tmp_path = f.name

        try:
            savemat(tmp_path, {"B0005": wrapper})
            name, loaded = load_battery(tmp_path)
            self.assertEqual(name, "B0005")
            self.assertEqual(loaded.shape, (1, len(types)))
        finally:
            os.unlink(tmp_path)

    def test_monkeypatch_loadmat(self):
        """Monkeypatch scipy.io.loadmat to return in-memory dict."""
        types = ["discharge", "discharge"]
        fields = [make_simple_discharge_fields(30, 1.5), make_simple_discharge_fields(40, 1.2)]
        cycles_struct = make_cycles_struct(types, fields)

        wrapper = np.empty((1, 1), dtype=object)
        wrapper[0, 0] = cycles_struct
        fake_data = {"B0006": wrapper}

        with patch("scipy.io.loadmat", return_value=fake_data):
            name, loaded = load_battery("fake.mat")
            self.assertEqual(name, "B0006")
            self.assertEqual(loaded.shape, (1, 2))

    def test_missing_file_raises(self):
        """NasaDataError raised for missing file."""
        with self.assertRaises(NasaDataError):
            load_battery("/nonexistent/path/B0005.mat")

    def test_wrong_structure_raises(self):
        """NasaDataError raised for dict without proper battery key."""
        with patch("scipy.io.loadmat", return_value={"__header__": "x", "__version__": "1.0"}):
            with self.assertRaises(NasaDataError):
                load_battery("fake.mat")

    def test_object_wrapped_container(self):
        """load_battery handles object-dtype wrapper from scipy round-trip."""
        from scipy.io import savemat

        types = ["charge", "discharge", "discharge", "impedance"]
        fields = [make_simple_discharge_fields(30, 1.85) for _ in range(2)]
        cycles_struct = make_cycles_struct(types, fields)

        # Simulate the scipy round-trip shape: object-dtype (1,1) wrapper
        wrapper = np.empty((1, 1), dtype=object)
        wrapper[0, 0] = cycles_struct

        with tempfile.NamedTemporaryFile(suffix=".mat", delete=False) as f:
            tmp_path = f.name

        try:
            savemat(tmp_path, {"B0005": wrapper})
            name, loaded = load_battery(tmp_path)
            self.assertEqual(name, "B0005")
            # Should be able to iterate discharge cycles
            discharges = list(iter_discharge_cycles(loaded))
            self.assertEqual(len(discharges), 2)
        finally:
            os.unlink(tmp_path)


class TestIterDischargeCycles(unittest.TestCase):
    """Test iter_discharge_cycles filtering."""

    def test_filters_correctly(self):
        types = ["charge", "discharge", "impedance", "discharge", "charge"]
        fields = [make_simple_discharge_fields(20, 1.8) for _ in range(2)]
        cycles_struct = make_cycles_struct(types, fields)

        result = list(iter_discharge_cycles(cycles_struct))
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0][0], 0)  # ordinal 0
        self.assertEqual(result[1][0], 1)  # ordinal 1

    def test_no_discharge_cycles(self):
        types = ["charge", "impedance"]
        cycles_struct = make_cycles_struct(types, [])
        result = list(iter_discharge_cycles(cycles_struct))
        self.assertEqual(len(result), 0)


class TestCycleArrays(unittest.TestCase):
    """Test cycle_arrays extraction."""

    def test_extracts_all_fields(self):
        fields = make_simple_discharge_fields(50, 1.85)
        void_dtype = np.dtype([
            ("Voltage_measured", object),
            ("Current_measured", object),
            ("Temperature_measured", object),
            ("Current_load", object),
            ("Voltage_load", object),
            ("Time", object),
            ("Capacity", object),
        ])
        void = np.empty(1, dtype=void_dtype)[0]
        for key in void_dtype.names:
            void[key] = np.asarray(fields[key], dtype=np.float64)

        result = cycle_arrays(void)
        self.assertIn("Voltage_measured", result)
        self.assertIn("Current_measured", result)
        self.assertIn("Time", result)
        self.assertEqual(len(result["Time"]), 50)


class TestDeriveSoc(unittest.TestCase):
    """Test derive_soc coulomb counting."""

    def test_constant_discharge(self):
        """Constant -2A over 1800s with capacity 2.0 -> soc ends at 0.1."""
        n = 100
        time_s = np.linspace(0, 1800, n)
        current = np.full(n, -2.0)
        capacity = 2.0

        soc = derive_soc(current, time_s, capacity)

        # First sample: dt=0, so discharged=0, soc=1.0
        self.assertAlmostEqual(soc[0], 1.0, places=6)
        # Last sample: total discharged = 2A * 1800s / 3600 = 1.0 Ah
        # soc = 1 - 1.0/2.0 = 0.5
        # Actually: trapezoid sum of I*dt where dt = diff(time)
        # sum of dt from index 1 to n-1 = 1800 (total time)
        # discharged = 2.0 * 1800 / 3600 = 1.0 Ah
        # soc = 1 - 1.0/2.0 = 0.5
        self.assertAlmostEqual(soc[-1], 0.5, places=4)
        # All values in [0, 1]
        self.assertTrue(np.all(soc >= 0.0))
        self.assertTrue(np.all(soc <= 1.0))

    def test_clip_at_zero(self):
        """SOC clips to 0 when discharged exceeds capacity."""
        n = 10
        time_s = np.linspace(0, 7200, n)  # 2 hours
        current = np.full(n, -2.0)  # 2A discharge
        capacity = 1.0  # Only 1 Ah capacity

        soc = derive_soc(current, time_s, capacity)
        # Total discharged = 2 * 7200 / 3600 = 4 Ah >> 1 Ah capacity
        # SOC should clip to 0
        self.assertTrue(np.all(soc >= 0.0))
        self.assertTrue(np.any(soc == 0.0))

    def test_all_values_in_range(self):
        """All SOC values are within [0, 1]."""
        n = 200
        time_s = np.linspace(0, 3600, n)
        current = np.full(n, -1.5)
        capacity = 2.0

        soc = derive_soc(current, time_s, capacity)
        self.assertTrue(np.all(soc >= 0.0))
        self.assertTrue(np.all(soc <= 1.0))


class TestMapCycleToRecords(unittest.TestCase):
    """Test map_cycle_to_records."""

    def test_record_count_and_structure(self):
        fields = make_simple_discharge_fields(50, 1.85)
        base_time = datetime(2008, 4, 2, tzinfo=timezone.utc)

        records = map_cycle_to_records("B0005", 0, fields, 1.85, base_time)
        self.assertEqual(len(records), 50)

        # Check event_ids are unique
        event_ids = [r.event_id for r in records]
        self.assertEqual(len(set(event_ids)), 50)

        # Check timestamps are monotonic increasing
        timestamps = [r.timestamp for r in records]
        for i in range(1, len(timestamps)):
            self.assertGreater(timestamps[i], timestamps[i - 1])

        # Check timezone-aware
        self.assertIsNotNone(timestamps[0].tzinfo)

    def test_soh_calculation(self):
        """SOH = capacity / 2.0, clipped."""
        fields = make_simple_discharge_fields(10, 1.85)
        base_time = datetime(2008, 4, 2, tzinfo=timezone.utc)

        records = map_cycle_to_records("B0005", 0, fields, 1.85, base_time)
        expected_soh = 1.85 / 2.0  # 0.925
        for r in records:
            self.assertAlmostEqual(r.state_of_health, expected_soh, places=6)

    def test_soc_non_increasing_for_discharge(self):
        """SOC should be non-increasing for a pure discharge cycle."""
        fields = make_simple_discharge_fields(100, 1.85)
        base_time = datetime(2008, 4, 2, tzinfo=timezone.utc)

        records = map_cycle_to_records("B0005", 0, fields, 1.85, base_time)
        socs = [r.state_of_charge for r in records]
        for i in range(1, len(socs)):
            self.assertLessEqual(socs[i], socs[i - 1] + 1e-12)

    def test_telemetry_record_validation_roundtrip(self):
        """Records pass TelemetryRecord validation via from_dict(to_dict())."""
        fields = make_simple_discharge_fields(10, 1.85)
        base_time = datetime(2008, 4, 2, tzinfo=timezone.utc)

        records = map_cycle_to_records("B0005", 0, fields, 1.85, base_time)
        # Round-trip a sample record
        sample = records[0]
        d = sample.to_dict()
        restored = TelemetryRecord.from_dict(d)
        self.assertEqual(restored.event_id, sample.event_id)
        self.assertEqual(restored.device_id, sample.device_id)


class TestStride(unittest.TestCase):
    """Test that stride reduces record count correctly."""

    def test_stride_reduces_records(self):
        fields = make_simple_discharge_fields(100, 1.85)
        base_time = datetime(2008, 4, 2, tzinfo=timezone.utc)

        # Apply stride of 5
        strided = {}
        for key, arr in fields.items():
            strided[key] = arr[::5]

        records = map_cycle_to_records("B0005", 0, strided, 1.85, base_time)
        # 100 samples with stride 5 -> 20 samples
        self.assertEqual(len(records), 20)


class TestExportRecords(unittest.TestCase):
    """Test JSONL export."""

    def test_export_and_reimport(self):
        fields = make_simple_discharge_fields(10, 1.85)
        base_time = datetime(2008, 4, 2, tzinfo=timezone.utc)

        records = map_cycle_to_records("B0005", 0, fields, 1.85, base_time)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            tmp_path = f.name

        try:
            count = export_records(records, tmp_path)
            self.assertEqual(count, 10)

            # Verify each line is valid JSON and re-importable
            with open(tmp_path) as f:
                lines = f.readlines()
            self.assertEqual(len(lines), 10)

            for line in lines:
                d = json.loads(line)
                record = TelemetryRecord.from_dict(d)
                self.assertEqual(record.device_id, "B0005")
        finally:
            os.unlink(tmp_path)


class TestCliSmoke(unittest.TestCase):
    """Smoke test for cli_nasa via subprocess."""

    def test_cli_runs_successfully(self):
        """Run cli_nasa against a small fixture .mat."""
        from scipy.io import savemat

        # Create a small fixture
        types = ["charge", "discharge", "discharge", "impedance"]
        fields = [make_simple_discharge_fields(20, 1.85) for _ in range(2)]
        cycles_struct = make_cycles_struct(types, fields)

        wrapper = np.empty((1, 1), dtype=object)
        wrapper[0, 0] = cycles_struct

        with tempfile.TemporaryDirectory() as tmpdir:
            mat_path = os.path.join(tmpdir, "B0005.mat")
            out_path = os.path.join(tmpdir, "output.jsonl")

            savemat(mat_path, {"B0005": wrapper})

            # Run CLI
            env = os.environ.copy()
            src_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "src")
            env["PYTHONPATH"] = src_path

            result = subprocess.run(
                [
                    sys.executable, "-m", "telemetry_lake.cli_nasa",
                    "--mat", mat_path,
                    "--out", out_path,
                    "--stride", "1",
                    "--max-cycles", "2",
                ],
                capture_output=True,
                text=True,
                env=env,
                cwd=os.path.dirname(os.path.dirname(__file__)),
            )

            self.assertEqual(result.returncode, 0, f"stderr: {result.stderr}")

            # Parse summary JSON from stdout
            summary = json.loads(result.stdout)
            self.assertEqual(summary["battery"], "B0005")
            self.assertEqual(summary["discharge_cycles"], 2)
            self.assertGreater(summary["records"], 0)
            self.assertIn("capacity_first", summary)
            self.assertIn("capacity_last", summary)
            self.assertIn("soh_first", summary)
            self.assertIn("soh_last", summary)

            # Verify output file exists and has content
            self.assertTrue(os.path.exists(out_path))
            with open(out_path) as f:
                lines = f.readlines()
            self.assertEqual(len(lines), summary["records"])


if __name__ == "__main__":
    unittest.main()
