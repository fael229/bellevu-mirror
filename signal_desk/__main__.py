"""Launch the Bellevu Signal Desk web server.

Usage:
    .\\.venv\\Scripts\\python.exe -m signal_desk [--host 127.0.0.1] [--port 8787]
"""

from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Bellevu Signal Desk — BTC-USDT live signals")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()
    uvicorn.run(
        "signal_desk.server:app",
        host=args.host,
        port=args.port,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
