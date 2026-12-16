"""Streaming ingestion path for TelemetryLake + FeatureServe.

All kafka-python imports are lazy (inside functions/classes) so that
``import telemetry_lake.streaming`` works without kafka-python installed.
"""

import json
import os
import time
from typing import Any, Dict, Optional

from telemetry_lake.ingest import SQLiteSink, IngestStats
from telemetry_lake.schemas import TelemetryRecord


class StreamingError(Exception):
    """Raised when a streaming operation fails (connection, serialization, etc.)."""


def _import_kafka():
    """Lazily import kafka; raise StreamingError if not installed."""
    try:
        import kafka  # noqa: F401
        return kafka
    except ImportError:
        raise StreamingError(
            "kafka-python is not installed. Run: pip install kafka-python"
        )


def serialize_record(record_dict: Dict[str, Any]) -> bytes:
    """Serialize a record dict to UTF-8 JSON bytes."""
    return json.dumps(record_dict).encode("utf-8")


def create_topic(bootstrap: str, topic: str, partitions: int = 1) -> None:
    """Create a topic via AdminClient. Raises StreamingError on failure."""
    kafka = _import_kafka()
    from kafka.admin import NewTopic
    try:
        admin = kafka.KafkaAdminClient(bootstrap_servers=bootstrap)
        admin.create_topics([NewTopic(name=topic, num_partitions=partitions, replication_factor=1)])
        admin.close()
    except StreamingError:
        raise
    except Exception as exc:
        raise StreamingError(f"Failed to create topic '{topic}' on {bootstrap}: {exc}") from exc


class StreamProducer:
    """Wraps kafka.KafkaProducer for publishing telemetry records."""

    def __init__(self, bootstrap: str = "localhost:9092"):
        self._bootstrap = bootstrap
        kafka = _import_kafka()
        try:
            self._producer = kafka.KafkaProducer(
                bootstrap_servers=bootstrap,
                acks=1,
                retries=3,
                linger_ms=10,
                batch_size=65536,
            )
        except Exception as exc:
            raise StreamingError(
                f"Cannot connect to Kafka at {bootstrap}: {exc}"
            ) from exc

    def publish_raw(self, topic: str, key: Optional[bytes], value: bytes) -> None:
        """Publish raw bytes to a topic (for testing invalid messages)."""
        try:
            self._producer.send(topic, key=key, value=value)
            self._producer.flush()
        except Exception as exc:
            raise StreamingError(
                f"Failed to publish to '{topic}' on {self._bootstrap}: {exc}"
            ) from exc

    def publish_jsonl(
        self,
        file_path: str,
        topic: str,
        source: str = "",
        bootstrap: Optional[str] = None,
        batch_size: int = 500,
    ) -> int:
        """Read a JSONL file, publish each valid record. Returns count published."""
        count = 0
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record_dict = json.loads(line)
                except json.JSONDecodeError:
                    print(f"WARNING: skipping malformed line in {file_path}")
                    continue
                key = None
                if isinstance(record_dict, dict):
                    device_id = record_dict.get("device_id", "")
                    key = str(device_id).encode("utf-8") if device_id else None
                value = serialize_record(record_dict)
                try:
                    self._producer.send(topic, key=key, value=value)
                    count += 1
                except Exception as exc:
                    raise StreamingError(
                        f"Failed to publish to '{topic}' on {self._bootstrap}: {exc}"
                    ) from exc
        self._producer.flush()
        return count

    def close(self) -> None:
        self._producer.flush()
        self._producer.close()


class _IdentityDeserializer:
    """Minimal deserializer that passes raw bytes through unchanged.

    kafka-python 3.0.13+ emits a DeprecationWarning when *value_deserializer*
    is a plain callable, and may silently drop records.  Providing an object
    that subclasses ``kafka.serializer.Deserializer`` (when available) avoids
    both the warning and any silent-dropping behaviour.
    """

    def __init__(self):
        # Try to inherit from the real base class so that isinstance checks
        # inside kafka-python are satisfied.
        try:
            from kafka.serializer import Deserializer as _BaseDeserializer
            # Dynamically make this instance also inherit from the base.
            self.__class__.__bases__ = (_BaseDeserializer,)
        except (ImportError, AttributeError, TypeError):
            pass  # duck-typing is sufficient for older kafka-python

    def __call__(self, serialized_message_value: bytes):
        """Return the raw bytes unchanged."""
        return serialized_message_value


class StreamConsumer:
    """Wraps kafka.KafkaConsumer for consuming telemetry into SQLiteSink."""

    def __init__(self, bootstrap: str = "localhost:9092", group_id: str = "telemetry-lake-consumer"):
        self._bootstrap = bootstrap
        self._group_id = group_id
        kafka = _import_kafka()
        try:
            self._consumer = kafka.KafkaConsumer(
                group_id=group_id,
                bootstrap_servers=bootstrap,
                enable_auto_commit=True,
                auto_offset_reset="earliest",
                value_deserializer=_IdentityDeserializer(),
            )
        except Exception as exc:
            raise StreamingError(
                f"Cannot connect to Kafka at {bootstrap}: {exc}"
            ) from exc

    def consume_to_sink(
        self,
        topic: str,
        db_path: str,
        bootstrap: Optional[str] = None,
        max_records: Optional[int] = None,
        timeout_s: float = 30.0,
    ) -> Dict[str, int]:
        """Consume messages from topic, validate, write to SQLite.

        Returns dict with keys: consumed_ok, quarantined, duplicates.
        """
        sink = SQLiteSink(db_path)
        consumed_ok = 0
        quarantined = 0
        duplicates = 0
        batch: list = []
        any_record_seen = False
        start_time = time.time()
        # Hard safety-net: never loop longer than 120 s regardless of activity.
        hard_max_s = 120.0

        try:
            self._consumer.subscribe([topic])
            poll_count = 0
            while True:
                if max_records is not None and consumed_ok >= max_records:
                    break
                # Hard safety-net timeout
                if time.time() - start_time > hard_max_s:
                    break
                records = self._consumer.poll(timeout_ms=1000)
                poll_count += 1
                if os.environ.get("STREAMING_DEBUG"):
                    n_msgs = sum(len(v) for v in records.values()) if records else 0
                    print(
                        f"[streaming-debug] poll={poll_count} msgs={n_msgs} "
                        f"consumed_ok={consumed_ok} quarantined={quarantined} "
                        f"elapsed={time.time() - start_time:.1f}s",
                        flush=True,
                    )
                if not records:
                    # Only allow the empty-poll timeout exit AFTER we have
                    # seen at least one record.  During group join / rebalance
                    # the first several polls return empty; exiting on those
                    # would mean consumed_ok == 0.
                    if any_record_seen and time.time() - start_time > timeout_s:
                        break
                    continue
                any_record_seen = True
                for _tp, messages in records.items():
                    for msg in messages:
                        if max_records is not None and consumed_ok >= max_records:
                            break
                        raw_value = msg.value
                        if raw_value is None:
                            quarantined += 1
                            sink.quarantine_line(
                                "", "null message value", "stream",
                            )
                            continue
                        try:
                            if isinstance(raw_value, bytes):
                                raw_str = raw_value.decode("utf-8")
                            else:
                                raw_str = str(raw_value)
                        except UnicodeDecodeError:
                            raw_str = raw_value.decode("utf-8", errors="replace") if isinstance(raw_value, bytes) else str(raw_value)
                        try:
                            record_dict = json.loads(raw_str)
                        except (json.JSONDecodeError, ValueError):
                            quarantined += 1
                            sink.quarantine_line(
                                raw_str, "json_decode_error", "stream",
                            )
                            continue
                        try:
                            validated = TelemetryRecord.from_dict(record_dict)
                            batch.append(validated)
                            consumed_ok += 1
                        except Exception as exc:
                            quarantined += 1
                            sink.quarantine_line(
                                raw_str, str(exc), "stream",
                            )
                        if len(batch) >= 500:
                            written, dupes = sink.write_batch(batch, source="stream")
                            duplicates += dupes
                            batch = []
        except Exception as exc:
            raise StreamingError(
                f"Consumer error on {self._bootstrap}: {exc}"
            ) from exc
        finally:
            if batch:
                written, dupes = sink.write_batch(batch, source="stream")
                duplicates += dupes
            sink.close()

        return {
            "consumed_ok": consumed_ok,
            "quarantined": quarantined,
            "duplicates": duplicates,
        }

    def close(self) -> None:
        self._consumer.close()
