"""CLI for streaming ingestion: produce JSONL to Kafka, consume back to SQLite.

Usage:
    python -m telemetry_lake.cli_stream --produce data/sim.jsonl --topic telemetry --db data/stream.db [--consume]
"""

import argparse
import json
import os
import sys

from telemetry_lake.streaming import (
    StreamProducer,
    StreamConsumer,
    StreamingError,
    create_topic,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Streaming ingestion CLI")
    parser.add_argument("--produce", type=str, default=None, help="JSONL file to produce")
    parser.add_argument("--topic", type=str, default="telemetry", help="Kafka topic name")
    parser.add_argument("--db", type=str, default="data/stream.db", help="SQLite output path")
    parser.add_argument("--bootstrap", type=str, default=None, help="Kafka bootstrap servers")
    parser.add_argument("--consume", action="store_true", help="Consume after producing")
    parser.add_argument("--max-records", type=int, default=None, help="Max records to consume")
    parser.add_argument("--timeout", type=float, default=30.0, help="Consume timeout in seconds")
    args = parser.parse_args()

    bootstrap = args.bootstrap or os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092")

    if not args.produce and not args.consume:
        parser.error("Provide --produce <file> and/or --consume")

    produced = 0
    consumed_ok = 0
    quarantined = 0
    duplicates = 0

    if args.produce:
        try:
            create_topic(bootstrap, args.topic)
        except StreamingError as e:
            print(f"WARNING: create_topic: {e}", file=sys.stderr)
        try:
            producer = StreamProducer(bootstrap=bootstrap)
            produced = producer.publish_jsonl(
                file_path=args.produce,
                topic=args.topic,
                source="cli_stream",
            )
            producer.close()
        except StreamingError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            sys.exit(1)

    if args.consume:
        try:
            os.makedirs(os.path.dirname(args.db) or ".", exist_ok=True)
            consumer = StreamConsumer(bootstrap=bootstrap, group_id="cli-stream-consumer")
            stats = consumer.consume_to_sink(
                topic=args.topic,
                db_path=args.db,
                bootstrap=bootstrap,
                max_records=args.max_records,
                timeout_s=args.timeout,
            )
            consumed_ok = stats["consumed_ok"]
            quarantined = stats["quarantined"]
            duplicates = stats["duplicates"]
            consumer.close()
        except StreamingError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            sys.exit(1)

    summary = {
        "produced": produced,
        "consumed_ok": consumed_ok,
        "quarantined": quarantined,
        "duplicates": duplicates,
    }
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
