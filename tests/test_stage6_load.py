"""Tests for telemetry_lake.loadtest module."""
from __future__ import annotations

import json
import os
import socket
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from telemetry_lake.loadtest import percentile, run_load, write_report


class TestPercentile(unittest.TestCase):
    """percentile() nearest-rank method."""

    def test_known_values(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        self.assertEqual(percentile(values, 0), 1.0)
        self.assertEqual(percentile(values, 50), 5.0)
        self.assertEqual(percentile(values, 95), 10.0)
        self.assertEqual(percentile(values, 100), 10.0)

    def test_single_element(self):
        self.assertEqual(percentile([42.0], 50), 42.0)

    def test_p0_edge(self):
        values = [10.0, 20.0, 30.0]
        self.assertEqual(percentile(values, 0), 10.0)

    def test_p100_edge(self):
        values = [10.0, 20.0, 30.0]
        self.assertEqual(percentile(values, 100), 30.0)

    def test_empty_list_raises(self):
        with self.assertRaises(ValueError):
            percentile([], 50)


class TestRunLoadAgainstStubServer(unittest.TestCase):
    """run_load against a local stub HTTP server."""

    @classmethod
    def setUpClass(cls):
        """Start a stub HTTP server in a background thread."""

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                import time
                time.sleep(0.005)  # 5ms simulated work
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"prediction": 1.0}')

            def log_message(self, format, *args):
                pass  # suppress logging

        cls.server = HTTPServer(("127.0.0.1", 0), Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def test_all_requests_succeed(self):
        url = f"http://127.0.0.1:{self.port}/predict"
        payload = {"entity_id": "dev1", "features": {"x": 1.0}}
        report = run_load(url, payload, total_requests=50, workers=5, timeout_s=10.0)

        self.assertEqual(report["total"], 50)
        self.assertEqual(report["ok"], 50)
        self.assertEqual(report["errors"], 0)
        self.assertEqual(report["error_rate"], 0.0)
        self.assertGreater(report["throughput_rps"], 0)
        self.assertGreater(report["duration_s"], 0)

        lat = report["latency_ms"]
        self.assertGreater(lat["mean"], 0)
        self.assertLessEqual(lat["p50"], lat["p95"])
        self.assertLessEqual(lat["p95"], lat["p99"])
        self.assertGreater(lat["max"], 0)


class TestRunLoadAgainstClosedPort(unittest.TestCase):
    """run_load against a closed port -> all errors, no exception."""

    def test_all_errors_no_exception(self):
        # Bind to port 0 to get a free port, then close
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()

        url = f"http://127.0.0.1:{port}/predict"
        payload = {"entity_id": "dev1", "features": {"x": 1.0}}
        report = run_load(url, payload, total_requests=10, workers=2, timeout_s=2.0)

        self.assertEqual(report["total"], 10)
        self.assertEqual(report["ok"], 0)
        self.assertEqual(report["errors"], 10)
        self.assertEqual(report["error_rate"], 1.0)


class TestWriteReport(unittest.TestCase):
    """write_report produces valid JSON."""

    def test_write_and_read(self):
        report = {"total": 10, "ok": 8, "errors": 2, "error_rate": 0.2}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "report.json")
            write_report(report, path)
            with open(path, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            self.assertEqual(loaded, report)


if __name__ == "__main__":
    unittest.main()
