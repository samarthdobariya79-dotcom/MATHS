"""Lightweight local HTTP server for the Visit Log Analytics results dashboard."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.parse
import webbrowser
from collections import Counter
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.build_dashboard import build_dashboard
from src.cms import CountMinSketch
from src.data_gen import generate_ids, save_logs_csv
from src.hll import HyperLogLog

REPORTS_DIR = PROJECT_ROOT / "reports"
CSV_100K_PATH = PROJECT_ROOT / "data" / "visits_100000.csv"

_CMS_STATE: tuple[CountMinSketch, Counter[str]] | None = None


def _get_cms_and_exact() -> tuple[CountMinSketch, Counter[str]]:
    """Lazily load visits_100000.csv into CountMinSketch and exact Counter once."""
    global _CMS_STATE
    if _CMS_STATE is None:
        if not CSV_100K_PATH.exists():
            save_logs_csv(CSV_100K_PATH, n_events=1_000_000, n_users=100_000, zipf_a=1.3, seed=42)
        with CSV_100K_PATH.open("r", encoding="utf-8", newline="") as f:
            stream = [r["user_id"] for r in csv.DictReader(f)]
        cms = CountMinSketch.from_iterable(stream, epsilon=0.001, delta=0.01, seed=0)
        _CMS_STATE = (cms, Counter(stream))
    return _CMS_STATE


class DashboardHandler(SimpleHTTPRequestHandler):
    """Serve static files from reports/ plus /api/hll and /api/cms endpoints."""

    def log_message(self, format: str, *args: object) -> None:
        # Suppress noisy per-request logs in terminal.
        pass

    def _send_json(self, payload: dict[str, object], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/dashboard.html")
            self.end_headers()
            return

        if parsed.path == "/api/hll":
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                p = int(qs.get("p", ["14"])[0])
                n = int(qs.get("n", ["10000"])[0])
                seed = int(qs.get("seed", ["0"])[0])
                lc = qs.get("lc", ["true"])[0].lower() == "true"
                if not (1 <= n <= 200_000):
                    raise ValueError("n must be between 1 and 200,000")
                items = generate_ids(n)
                t0 = time.perf_counter()
                hll = HyperLogLog.from_iterable(items, p=p, seed=seed)
                est = hll.estimate(small_range_correction=lc)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._send_json(
                    {
                        "p": p,
                        "m": hll.m,
                        "n": n,
                        "seed": seed,
                        "lc": lc,
                        "estimate": est,
                        "rel_error_pct": abs(est - n) / n * 100.0,
                        "memory_bytes": hll.memory_bytes(),
                        "standard_error_pct": hll.standard_error() * 100.0,
                        "elapsed_ms": elapsed_ms,
                    }
                )
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/cms":
            qs = urllib.parse.parse_qs(parsed.query)
            user = qs.get("user", ["user_65363"])[0].strip()
            cms, exact = _get_cms_and_exact()
            self._send_json(
                {
                    "user": user,
                    "cms_estimate": cms.query(user),
                    "exact_count": exact.get(user, 0),
                    "bound": int(round(cms.epsilon * cms.total)),
                }
            )
            return

        super().do_GET()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the Visit Log Analytics results dashboard.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8080, help="HTTP port (default: 8080).")
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not automatically launch the default system browser.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild reports/dashboard.html before serving (runs automatically if missing).",
    )
    args = parser.parse_args()

    dashboard_path = REPORTS_DIR / "dashboard.html"
    if args.rebuild or not dashboard_path.exists():
        dashboard_path = build_dashboard()
        print(f"Dashboard built : {dashboard_path}", flush=True)
    else:
        print(f"Dashboard ready : {dashboard_path}", flush=True)

    url = f"http://{args.host}:{args.port}/dashboard.html"
    handler = partial(DashboardHandler, directory=str(REPORTS_DIR))
    server = ThreadingHTTPServer((args.host, args.port), handler)

    print(f"Serving at      : {url}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    if not args.no_open:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
