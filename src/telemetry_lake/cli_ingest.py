from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .ingest import Ingestor, SQLiteSink


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest JSONL telemetry into SQLite staging.")
    parser.add_argument("--input", required=True, help="Path to input JSONL file")
    parser.add_argument("--db", required=True, help="Path to SQLite database")
    parser.add_argument("--source", default="cli", help="Source identifier")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(json.dumps({"error": f"Input file not found: {args.input}"}), file=sys.stderr)
        sys.exit(1)

    try:
        sink = SQLiteSink(args.db)
    except Exception as e:
        print(json.dumps({"error": f"Cannot open database: {e}"}), file=sys.stderr)
        sys.exit(1)

    try:
        ingestor = Ingestor(sink)
        stats = ingestor.ingest_file(str(input_path), args.source)

        # Determine checkpoint decision
        if stats.processed_lines == 0 and stats.ingested == 0 and stats.quarantined == 0:
            decision = "skipped-unchanged"
        else:
            decision = "ingested"

        result = {
            "checkpoint_decision": decision,
            "processed_lines": stats.processed_lines,
            "ingested": stats.ingested,
            "quarantined": stats.quarantined,
            "duplicates_skipped": stats.duplicates_skipped,
        }
        print(json.dumps(result))
    finally:
        sink.close()

    sys.exit(0)


if __name__ == "__main__":
    main()
