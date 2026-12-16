"""Stage 3: Local Feast-style offline and online feature stores using SQLite.

Provides SQLiteOfflineStore for historical feature persistence and
SQLiteOnlineStore for low-latency latest-feature lookups, plus
materialization and parity verification utilities.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from telemetry_lake.features import FeatureRow


class SQLiteOfflineStore:
    """Offline feature store backed by SQLite for historical feature rows."""

    def __init__(self, path: str | Path) -> None:
        self._path = str(path)
        self._conn = sqlite3.connect(self._path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS feature_rows (
                entity_id TEXT NOT NULL,
                as_of TEXT NOT NULL,
                window_end TEXT NOT NULL,
                telemetry_record_count INTEGER,
                telemetry_voltage_mean REAL,
                telemetry_voltage_std REAL,
                telemetry_voltage_min REAL,
                telemetry_voltage_max REAL,
                telemetry_current_mean REAL,
                telemetry_temperature_mean REAL,
                telemetry_temperature_max REAL,
                telemetry_temperature_slope_c_per_s REAL,
                telemetry_soc_delta REAL,
                telemetry_soh_mean REAL,
                telemetry_anomaly_count INTEGER,
                telemetry_quality_bad_count INTEGER,
                telemetry_time_span_s REAL,
                label_soc REAL,
                label_soh REAL,
                label_anomaly TEXT,
                label_quality TEXT,
                PRIMARY KEY (entity_id, as_of)
            )
        """)
        self._conn.commit()

    def save(self, rows: list[FeatureRow]) -> int:
        """Save feature rows with idempotent upsert keyed on (entity_id, as_of).

        Returns the number of rows affected.
        """
        if not rows:
            return 0
        cols = [
            "entity_id", "as_of", "window_end",
            "telemetry_record_count", "telemetry_voltage_mean",
            "telemetry_voltage_std", "telemetry_voltage_min",
            "telemetry_voltage_max", "telemetry_current_mean",
            "telemetry_temperature_mean", "telemetry_temperature_max",
            "telemetry_temperature_slope_c_per_s", "telemetry_soc_delta",
            "telemetry_soh_mean", "telemetry_anomaly_count",
            "telemetry_quality_bad_count", "telemetry_time_span_s",
            "label_soc", "label_soh", "label_anomaly", "label_quality",
        ]
        placeholders = ", ".join(["?"] * len(cols))
        col_names = ", ".join(cols)
        update_clause = ", ".join(f"{c}=excluded.{c}" for c in cols[2:])

        sql = (
            f"INSERT OR REPLACE INTO feature_rows ({col_names}) "
            f"VALUES ({placeholders})"
        )
        # Use INSERT OR REPLACE for idempotent upsert
        sql = (
            f"INSERT INTO feature_rows ({col_names}) VALUES ({placeholders}) "
            f"ON CONFLICT(entity_id, as_of) DO UPDATE SET {update_clause}"
        )

        param_rows = []
        for row in rows:
            param_rows.append((
                row.entity_id,
                row.as_of.isoformat(),
                row.window_end.isoformat(),
                row.telemetry_record_count,
                row.telemetry_voltage_mean,
                row.telemetry_voltage_std,
                row.telemetry_voltage_min,
                row.telemetry_voltage_max,
                row.telemetry_current_mean,
                row.telemetry_temperature_mean,
                row.telemetry_temperature_max,
                row.telemetry_temperature_slope_c_per_s,
                row.telemetry_soc_delta,
                row.telemetry_soh_mean,
                row.telemetry_anomaly_count,
                row.telemetry_quality_bad_count,
                row.telemetry_time_span_s,
                row.label_soc,
                row.label_soh,
                row.label_anomaly,
                row.label_quality,
            ))

        self._conn.executemany(sql, param_rows)
        self._conn.commit()
        return len(rows)

    def get_features(self, entity_id: str, as_of: str) -> Optional[dict]:
        """Exact point-in-time lookup by entity_id and as_of ISO string."""
        cursor = self._conn.execute(
            "SELECT * FROM feature_rows WHERE entity_id = ? AND as_of = ?",
            (entity_id, as_of),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        col_names = [desc[0] for desc in cursor.description]
        return dict(zip(col_names, row))

    def get_history(self, entity_id: str) -> list[dict]:
        """Get all feature rows for an entity ordered by as_of."""
        cursor = self._conn.execute(
            "SELECT * FROM feature_rows WHERE entity_id = ? ORDER BY as_of",
            (entity_id,),
        )
        col_names = [desc[0] for desc in cursor.description]
        return [dict(zip(col_names, row)) for row in cursor.fetchall()]

    def close(self) -> None:
        self._conn.close()


class SQLiteOnlineStore:
    """Online feature store backed by SQLite, keyed by (entity_id, feature_name)."""

    def __init__(self, path: str | Path) -> None:
        self._path = str(path)
        self._conn = sqlite3.connect(self._path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS online_features (
                entity_id TEXT NOT NULL,
                as_of TEXT NOT NULL,
                feature_name TEXT NOT NULL,
                feature_value TEXT,
                PRIMARY KEY (entity_id, feature_name)
            )
        """)
        self._conn.commit()

    def set_features(
        self, entity_id: str, as_of: str, features: dict
    ) -> None:
        """Set feature values for an entity. Only updates if as_of is newer."""
        # Check existing as_of to prevent regression
        cursor = self._conn.execute(
            "SELECT as_of FROM online_features WHERE entity_id = ? LIMIT 1",
            (entity_id,),
        )
        existing = cursor.fetchone()
        if existing is not None and existing[0] >= as_of:
            # Do not overwrite with older or equal as_of
            return

        # Delete old entries for this entity
        self._conn.execute(
            "DELETE FROM online_features WHERE entity_id = ?", (entity_id,)
        )
        # Insert new feature values
        for feature_name, feature_value in features.items():
            self._conn.execute(
                "INSERT OR REPLACE INTO online_features "
                "(entity_id, as_of, feature_name, feature_value) "
                "VALUES (?, ?, ?, ?)",
                (entity_id, as_of, feature_name, str(feature_value)),
            )
        self._conn.commit()

    def get_latest(self, entity_id: str) -> dict:
        """Get the most recent feature values for an entity.

        Returns a dict with feature_name -> value plus '_as_of' metadata.
        """
        cursor = self._conn.execute(
            "SELECT feature_name, feature_value, as_of "
            "FROM online_features WHERE entity_id = ?",
            (entity_id,),
        )
        rows = cursor.fetchall()
        if not rows:
            return {}
        result = {}
        as_of = None
        for feature_name, feature_value, row_as_of in rows:
            result[feature_name] = feature_value
            as_of = row_as_of
        result["_as_of"] = as_of
        return result

    def close(self) -> None:
        self._conn.close()


def materialize(
    offline: SQLiteOfflineStore, online: SQLiteOnlineStore
) -> int:
    """Copy latest-as_of feature row per entity from offline to online store.

    Point-in-time correctness: never writes an online value whose as_of is
    older than what's already there.

    Returns count of entities materialized.
    """
    # Get distinct entity_ids from offline store
    cursor = offline._conn.execute(
        "SELECT DISTINCT entity_id FROM feature_rows"
    )
    entity_ids = [row[0] for row in cursor.fetchall()]

    count = 0
    for entity_id in entity_ids:
        history = offline.get_history(entity_id)
        if not history:
            continue
        # Get the latest row (last in ordered history)
        latest = history[-1]
        as_of = latest["as_of"]

        # Extract feature columns (exclude metadata columns)
        feature_cols = [
            "telemetry_record_count", "telemetry_voltage_mean",
            "telemetry_voltage_std", "telemetry_voltage_min",
            "telemetry_voltage_max", "telemetry_current_mean",
            "telemetry_temperature_mean", "telemetry_temperature_max",
            "telemetry_temperature_slope_c_per_s", "telemetry_soc_delta",
            "telemetry_soh_mean", "telemetry_anomaly_count",
            "telemetry_quality_bad_count", "telemetry_time_span_s",
            "label_soc", "label_soh", "label_anomaly", "label_quality",
        ]
        features = {col: latest[col] for col in feature_cols if col in latest}
        online.set_features(entity_id, as_of, features)
        count += 1

    return count


def verify_parity(
    offline: SQLiteOfflineStore,
    online: SQLiteOnlineStore,
    entity_ids: list[str],
) -> list[str]:
    """Verify offline/online parity for given entities.

    Returns list of mismatch descriptions. Empty list = parity confirmed.
    """
    mismatches: list[str] = []

    for entity_id in entity_ids:
        history = offline.get_history(entity_id)
        if not history:
            mismatches.append(f"Entity '{entity_id}': no offline data found")
            continue

        latest_offline = history[-1]
        online_data = online.get_latest(entity_id)

        if not online_data:
            mismatches.append(f"Entity '{entity_id}': no online data found")
            continue

        # Compare as_of
        if online_data.get("_as_of") != latest_offline["as_of"]:
            mismatches.append(
                f"Entity '{entity_id}': as_of mismatch "
                f"(offline={latest_offline['as_of']}, "
                f"online={online_data.get('_as_of')})"
            )
            continue

        # Compare feature values
        feature_cols = [
            "telemetry_record_count", "telemetry_voltage_mean",
            "telemetry_voltage_std", "telemetry_voltage_min",
            "telemetry_voltage_max", "telemetry_current_mean",
            "telemetry_temperature_mean", "telemetry_temperature_max",
            "telemetry_temperature_slope_c_per_s", "telemetry_soc_delta",
            "telemetry_soh_mean", "telemetry_anomaly_count",
            "telemetry_quality_bad_count", "telemetry_time_span_s",
            "label_soc", "label_soh", "label_anomaly", "label_quality",
        ]
        for col in feature_cols:
            offline_val = latest_offline.get(col)
            online_val = online_data.get(col)
            # Online stores as string, compare loosely
            if online_val is not None and offline_val is not None:
                if str(offline_val) != str(online_val):
                    mismatches.append(
                        f"Entity '{entity_id}', feature '{col}': "
                        f"offline={offline_val}, online={online_val}"
                    )

    return mismatches
