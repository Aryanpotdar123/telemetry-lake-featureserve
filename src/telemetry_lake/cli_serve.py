"""CLI entry point for model serving."""

import argparse

import uvicorn

from telemetry_lake.serving import create_app


def main() -> None:
    """Parse args and start the serving app."""
    parser = argparse.ArgumentParser(description="TelemetryLake model serving")
    parser.add_argument("--artifact", required=True, help="Path to model.json artifact")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    args = parser.parse_args()

    app = create_app(args.artifact)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
