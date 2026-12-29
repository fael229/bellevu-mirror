"""Async OKX public market-data client (no API key required).

Only public endpoints are used:
  - GET /api/v5/market/ticker          latest price + 24h stats
  - GET /api/v5/market/candles         recent 5m candles (including forming bar)
  - GET /api/v5/market/history-candles paginated 5m history
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx

log = logging.getLogger("signal_desk.okx")

BASE_URL = "https://www.okx.com"
BAR = "5m"
BAR_MS = 300_000
DAY_MS = 86_400_000
HEADERS = {"User-Agent": "bellevu-signal-desk/1.0", "Accept": "application/json"}


class OkxError(RuntimeError):
    """Raised when OKX returns an error or cannot be reached."""


def _parse_candle(row: list[str]) -> dict[str, Any]:
    """Parse one OKX candle row into a dict.

    Row layout: [ts, open, high, low, close, vol, volCcy, volCcyQuote, confirm].
    ``confirm`` is "1" for a closed candle and "0" for the forming one.
    """
    return {
        "ts": int(row[0]),
        "o": float(row[1]),
        "h": float(row[2]),
        "l": float(row[3]),
        "c": float(row[4]),
        "v": float(row[5]),
        "confirm": (row[8] if len(row) > 8 else "1") == "1",
    }


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class OkxClient:
    """Small retrying async wrapper around OKX public market endpoints."""

    def __init__(self, symbol: str = "BTC-USDT", timeout: float = 15.0) -> None:
        self.symbol = symbol
        self._client = httpx.AsyncClient(
            base_url=BASE_URL, timeout=timeout, headers=HEADERS, follow_redirects=True
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _get(
        self, path: str, params: dict[str, str], retries: int = 3, base_delay: float = 0.4
    ) -> list[list[str]]:
        last_error: Exception | None = None
        for attempt in range(retries):
            try:
                resp = await self._client.get(path, params=params)
                resp.raise_for_status()
                payload = resp.json()
                if payload.get("code") != "0":
                    raise OkxError(f"{payload.get('code')}: {payload.get('msg')}")
                return payload.get("data") or []
            except (httpx.HTTPError, ValueError, OkxError) as exc:
                last_error = exc
                if attempt + 1 < retries:
                    await asyncio.sleep(base_delay * (attempt + 1))
        raise OkxError(f"OKX {path} failed after {retries} attempts: {last_error}")

    async def fetch_ticker(self) -> dict[str, Any]:
        data = await self._get("/api/v5/market/ticker", {"instId": self.symbol})
        if not data:
            raise OkxError("empty ticker response")
        row = data[0]
        last = _as_float(row.get("last"))
        open24h = _as_float(row.get("open24h"))
        change_pct = (last / open24h - 1.0) * 100.0 if open24h > 0 else 0.0
        return {
            "last": last,
            "open24h": open24h,
            "high24h": _as_float(row.get("high24h")),
            "low24h": _as_float(row.get("low24h")),
            "vol24h": _as_float(row.get("vol24h")),
            "change24h_pct": change_pct,
            "ts": int(row.get("ts") or int(time.time() * 1000)),
        }

    async def fetch_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        data = await self._get(
            "/api/v5/market/candles",
            {"instId": self.symbol, "bar": BAR, "limit": str(limit)},
        )
        return sorted((_parse_candle(r) for r in data), key=lambda r: r["ts"])

    async def fetch_history(self, days: int = 30, concurrency: int = 4) -> list[dict[str, Any]]:
        """Fetch closed 5m candles covering roughly ``days`` of history.

        OKX history-candles returns at most 100 rows per call and paginates with
        ``after`` (older than ts) / ``before`` (newer than ts). A window of
        101 bar-steps between ``before`` and ``after`` holds exactly 100 bars,
        which lets us fetch disjoint windows concurrently without gaps.
        """
        now_ms = int(time.time() * 1000)
        target = now_ms - days * DAY_MS

        first = await self._get(
            "/api/v5/market/history-candles",
            {"instId": self.symbol, "bar": BAR, "limit": "100"},
        )
        if not first:
            raise OkxError("empty history response")
        rows = [_parse_candle(r) for r in first]
        oldest = min(r["ts"] for r in rows)

        window_ms = 100 * BAR_MS
        n_windows = max(0, int((oldest - target + window_ms - 1) // window_ms))
        sem = asyncio.Semaphore(max(1, concurrency))

        async def fetch_window(k: int) -> list[dict[str, Any]]:
            after = oldest - k * window_ms
            before = after - 101 * BAR_MS
            async with sem:
                data = await self._get(
                    "/api/v5/market/history-candles",
                    {
                        "instId": self.symbol,
                        "bar": BAR,
                        "limit": "100",
                        "after": str(after),
                        "before": str(before),
                    },
                    retries=4,
                    base_delay=0.5,
                )
                return [_parse_candle(r) for r in data]

        results = await asyncio.gather(
            *(fetch_window(k) for k in range(n_windows)), return_exceptions=True
        )
        failures = [r for r in results if isinstance(r, Exception)]
        if failures:
            raise OkxError(f"history incomplete: {len(failures)} window(s) failed: {failures[0]}")

        by_ts: dict[int, dict[str, Any]] = {r["ts"]: r for r in rows}
        for res in results:
            for row in res:  # type: ignore[union-attr]
                by_ts[row["ts"]] = row

        closed = [r for r in sorted(by_ts.values(), key=lambda r: r["ts"]) if r["confirm"]]
        closed = [r for r in closed if r["ts"] >= target]
        if len(closed) < 3000:
            raise OkxError(f"not enough history returned ({len(closed)} bars)")

        gaps = sum(
            1 for a, b in zip(closed, closed[1:]) if b["ts"] - a["ts"] != BAR_MS
        )
        if gaps:
            log.warning("history contains %d gap(s) > 5m", gaps)
        return closed
