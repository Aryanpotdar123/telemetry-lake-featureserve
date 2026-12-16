"""NASA Li-ion battery .mat adapter.

Loads NASA Prognostics Data Repository battery aging .mat files (B0005-B0007),
extracts discharge cycle data, derives state-of-charge via coulomb counting,
and exports TelemetryRecord JSONL for ingestion.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from typing import Iterator

import numpy as np

from telemetry_lake.schemas import AnomalyType, QualityStatus, TelemetryRecord

NOMINAL_CAPACITY_AH: float = 2.0


class NasaDataError(ValueError):
    """Raised when NASA .mat data cannot be loaded or parsed."""


def load_battery(path: str) -> tuple[str, np.ndarray]:
    """Load a NASA battery .mat file and return (battery_name, cycles_struct).

    Parameters
    ----------
    path : str
        Path to a NASA .mat file (e.g. B0005.mat).

    Returns
    -------
    tuple[str, np.ndarray]
        Battery name (e.g. 'B0005') and the cycles structured array of shape (1, N).

    Raises
    ------
    NasaDataError
        If scipy is unavailable, file is missing, or structure is unexpected.
    """
    try:
        from scipy.io import loadmat
    except ImportError:
        raise NasaDataError(
            "scipy is required to load NASA .mat files. "
            "Install with: pip install scipy"
        )

    try:
        data = loadmat(path)
    except Exception as exc:
        raise NasaDataError(f"Failed to load .mat file {path!r}: {exc}") from exc

    # Find the battery key (not __-prefixed)
    battery_keys = [k for k in data if not k.startswith("__")]
    if len(battery_keys) != 1:
        raise NasaDataError(
            f"Expected exactly one battery key in .mat file, got: {battery_keys}"
        )

    battery_name = battery_keys[0]
    raw = data[battery_name]

    if not isinstance(raw, np.ndarray):
        raise NasaDataError(
            f"Expected numpy array for battery data, got {type(raw)}"
        )

    # Normalize: unwrap object-dtype containers until we reach a struct-dtype array.
    # Real NASA files have struct-dtype (1,1); scipy savemat/loadmat round-trips
    # produce object-dtype wrappers.  We handle both shapes transparently.
    cycles = raw
    while isinstance(cycles, np.ndarray) and cycles.dtype == object:
        if cycles.size == 1:
            cycles = cycles.flat[0]
        else:
            break

    # Resolve the cycles struct array. Real NASA files nest it behind a
    # 'cycle' field (struct -> 'cycle' field -> object wrapper -> cycles
    # struct); scipy savemat round-trips collapse that to the cycles struct
    # directly. Handle both.
    def _unwrap_obj(a: np.ndarray) -> np.ndarray:
        while isinstance(a, np.ndarray) and a.dtype == object and a.size == 1:
            a = a.flat[0]
        return a

    cycles = _unwrap_obj(raw)
    if not isinstance(cycles, np.ndarray) or cycles.dtype.names is None:
        raise NasaDataError(
            f"Expected struct-dtype array for battery data, got "
            f"{cycles.dtype if isinstance(cycles, np.ndarray) else type(cycles)}"
        )

    if "cycle" in cycles.dtype.names:
        inner = _unwrap_obj(cycles["cycle"])
    elif "type" in cycles.dtype.names and "data" in cycles.dtype.names:
        inner = cycles  # already the per-cycle struct array
    else:
        raise NasaDataError(
            f"Unrecognized battery data structure: {cycles.dtype.names}"
        )
    if not isinstance(inner, np.ndarray) or inner.dtype.names is None:
        raise NasaDataError(
            "Battery cycles did not resolve to a struct array"
        )

    return battery_name, inner


def _unwrap_data_field(raw) -> np.void:
    """Unwrap nested object arrays to get the final numpy.void record."""
    e = raw
    while isinstance(e, np.ndarray) and e.dtype == object:
        if e.ndim == 0:
            e = e[()]
        elif e.size == 1:
            e = e.flat[0]
        else:
            e = e[0, 0] if e.ndim >= 2 else e[0]
    # MATLAB struct cells may load as a size-1 struct-dtype array wrapping
    # the actual record void.
    if isinstance(e, np.ndarray) and e.dtype.names is not None and e.size == 1:
        e = e.flat[0]
    if not isinstance(e, np.void):
        raise NasaDataError(f"Expected numpy.void after unwrapping, got {type(e)}")
    return e


def iter_discharge_cycles(cycles: np.ndarray) -> Iterator[tuple[int, np.void]]:
    """Iterate over discharge cycles in file order.

    Parameters
    ----------
    cycles : np.ndarray
        The (1, N) structured array from load_battery.

    Yields
    ------
    tuple[int, np.void]
        (0-based discharge ordinal, cycle void record).
    """
    n_cycles = cycles.shape[1]
    ordinal = 0
    for i in range(n_cycles):
        type_str = _as_cycle_type(cycles["type"][0, i])
        if type_str == "discharge":
            void = _unwrap_data_field(cycles["data"][0, i])
            yield ordinal, void
            ordinal += 1


def _as_cycle_type(elem: object) -> str:
    """Resolve a cycle-type field element to its string value.

    Real NASA files hold a 1x1 char array per cycle; scipy savemat
    round-trips may add extra object-array wrapping. Unwrap objects until
    a char array is reached, then take its scalar string.
    """
    e = elem
    while isinstance(e, np.ndarray) and e.dtype == object:
        e = e.flat[0]
    return str(np.asarray(e).flatten()[0])


def cycle_arrays(cycle_void: np.void) -> dict[str, np.ndarray]:
    """Extract discharge fields as flat float arrays.

    Parameters
    ----------
    cycle_void : np.void
        A single discharge cycle void record.

    Returns
    -------
    dict[str, np.ndarray]
        Keys: Voltage_measured, Current_measured, Temperature_measured,
        Current_load, Voltage_load, Time, Capacity.

    Raises
    ------
    NasaDataError
        If fields have mismatched lengths or are empty.
    """
    result: dict[str, np.ndarray] = {}
    expected_fields = [
        "Voltage_measured", "Current_measured", "Temperature_measured",
        "Current_load", "Voltage_load", "Time", "Capacity"
    ]

    for field in expected_fields:
        raw = cycle_void[field]
        arr = np.asarray(raw, dtype=np.float64).flatten()
        result[field] = arr

    # Validate lengths match (except Capacity which is scalar)
    time_len = len(result["Time"])
    if time_len == 0:
        raise NasaDataError("Discharge cycle has empty Time array")

    for field in ["Voltage_measured", "Current_measured", "Temperature_measured",
                  "Current_load", "Voltage_load"]:
        if len(result[field]) != time_len:
            raise NasaDataError(
                f"Field {field!r} length {len(result[field])} != Time length {time_len}"
            )

    return result


def derive_soc(current_a: np.ndarray, time_s: np.ndarray, capacity_ah: float) -> np.ndarray:
    """Derive state-of-charge via trapezoid coulomb counting.

    This is a derived estimate assuming the battery is fully charged at cycle start.
    It integrates discharge current over time to estimate consumed Ah, then computes
    SOC = 1 - discharged_ah / capacity_ah. This is an engineering approximation,
    not a direct measurement.

    Parameters
    ----------
    current_a : np.ndarray
        Current measurements in Amperes (negative = discharge).
    time_s : np.ndarray
        Time stamps in seconds.
    capacity_ah : float
        Current capacity in Ah for this cycle.

    Returns
    -------
    np.ndarray
        State of charge in [0, 1].
    """
    n = len(current_a)
    if n == 0:
        return np.array([], dtype=np.float64)

    # Compute dt: first sample gets dt=0, rest get difference from previous
    dt = np.zeros(n, dtype=np.float64)
    if n > 1:
        dt[1:] = np.diff(time_s)

    # Discharge current (negative current = discharge)
    discharge_current = np.maximum(0.0, -current_a)

    # Cumulative discharged Ah via trapezoid: sum(I * dt) / 3600
    discharged_ah = np.cumsum(discharge_current * dt) / 3600.0

    if capacity_ah <= 0:
        return np.zeros(n, dtype=np.float64)

    soc = 1.0 - discharged_ah / capacity_ah
    return np.clip(soc, 0.0, 1.0)


def map_cycle_to_records(
    battery: str,
    ordinal: int,
    arrays: dict[str, np.ndarray],
    capacity_ah: float,
    base_time: datetime,
) -> list[TelemetryRecord]:
    """Map a discharge cycle's arrays to TelemetryRecord instances.

    Parameters
    ----------
    battery : str
        Battery identifier (e.g. 'B0005').
    ordinal : int
        0-based discharge cycle ordinal.
    arrays : dict[str, np.ndarray]
        Field arrays from cycle_arrays().
    capacity_ah : float
        Discharge capacity for this cycle in Ah.
    base_time : datetime
        Base timestamp (tz-aware) for the cycle start.

    Returns
    -------
    list[TelemetryRecord]
        One record per sample in the cycle.
    """
    voltage = arrays["Voltage_measured"]
    current = arrays["Current_measured"]
    temperature = arrays["Temperature_measured"]
    time_s = arrays["Time"]

    n_samples = len(time_s)
    if n_samples == 0:
        return []

    soc = derive_soc(current, time_s, capacity_ah)
    soh = min(max(float(capacity_ah) / NOMINAL_CAPACITY_AH, 0.0), 1.0)

    records: list[TelemetryRecord] = []
    for i in range(n_samples):
        ts = base_time + timedelta(seconds=float(time_s[i]))
        event_id = hashlib.sha1(
            f"{battery}:{ordinal}:{i}".encode()
        ).hexdigest()

        record = TelemetryRecord(
            event_id=event_id,
            timestamp=ts,
            device_id=battery,
            cycle_index=ordinal,
            voltage_v=float(voltage[i]),
            current_a=float(current[i]),
            temperature_c=float(temperature[i]),
            state_of_charge=float(soc[i]),
            state_of_health=soh,
            anomaly=None,
            quality=QualityStatus.GOOD,
        )
        records.append(record)

    return records


def export_records(records: list[TelemetryRecord], out_path: str) -> int:
    """Export records as JSONL (one TelemetryRecord per line).

    Parameters
    ----------
    records : list[TelemetryRecord]
        Records to export.
    out_path : str
        Output file path.

    Returns
    -------
    int
        Number of records written.
    """
    import json

    with open(out_path, "w") as f:
        for record in records:
            f.write(json.dumps(record.to_dict()))
            f.write("\n")

    return len(records)
