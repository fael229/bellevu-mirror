"""Async Yahoo Finance chart client for Forex pairs (public, no API key).

Yahoo symbols for FX use the ``EURUSD=X`` form. The chart endpoint returns
5m candles for up to 60 days. Bars are aligned on 5-minute UTC boundaries
except the last partial row (its timestamp is the last trade time), which is
treated as the forming candle. Rows with null OHLC (market closed / holidays)
are dropped.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx

log = logging.getLogger("signal_desk.yahoo")

BASE_URL = "https://query1.finance.yahoo.com"
BAR_MS = 300_000
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "application/json",
}


class YahooError(RuntimeError):
    """Raised when Yahoo returns an error or no usable data."""


def _num(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f and f not in (float("inf"), float("-inf")) else None


def parse_chart(payload: dict[str, Any], now_ms: int, bar_ms: int = BAR_MS) -> dict[str, Any]:
    """Parse a Yahoo chart response into closed bars, forming bar and quote.

    ``bar_ms`` is the candle duration in milliseconds (5m by default). Daily
    bars are not always aligned on 00:00 UTC in Yahoo's payload, so alignment
    is skipped for 1-day candles.
    """
    if bar_ms <= 0:
        bar_ms = BAR_MS
    chart = payload.get("chart") or {}
    result = chart.get("result")
    if not result:
        err = chart.get("error") or {}
        raise YahooError(f"no result: {err.get('code')} {err.get('description')}")
    res = result[0]
    meta = res.get("meta") or {}
    timestamps = res.get("timestamp") or []
    indicators = res.get("indicators") or {}
    quotes = indicators.get("quote") or [{}]
    q = quotes[0] if quotes else {}
    opens = q.get("open") or []
    highs = q.get("high") or []
    lows = q.get("low") or []
    closes = q.get("close") or []
    vols = q.get("volume") or []

    closed: list[dict[str, Any]] = []
    forming: dict[str, Any] | None = None
    last_valid_close: float | None = None
    last_valid_ts: int | None = None

    for i, ts_s in enumerate(timestamps):
        o = _num(opens[i]) if i < len(opens) else None
        h = _num(highs[i]) if i < len(highs) else None
        l = _num(lows[i]) if i < len(lows) else None
        c = _num(closes[i]) if i < len(closes) else None
        if o is None or h is None or l is None or c is None:
            continue
        if o <= 0 or h <= 0 or l <= 0 or c <= 0:
            continue
        try:
            ts_ms = int(ts_s) * 1000
        except (TypeError, ValueError):
            continue
        v = _num(vols[i]) if i < len(vols) else None
        bar = {
            "ts": ts_ms,
            "o": o,
            "h": h,
            "l": l,
            "c": c,
            "v": float(v) if v is not None else 0.0,
        }
        last_valid_close = c
        last_valid_ts = ts_ms
        aligned = True if bar_ms >= 86_400_000 else (ts_ms % bar_ms == 0)
        if aligned and ts_ms + bar_ms <= now_ms:
            closed.append(bar)
        else:
            # Partial current bar or last trade row: normalise to its bucket.
            bucket = (ts_ms // bar_ms) * bar_ms
            forming = {
                "ts": bucket,
                "o": o,
                "h": h,
                "l": l,
                "c": c,
                "v": bar["v"],
                "raw_ts": ts_ms,
            }

    # Deduplicate closed bars by ts (keep the last occurrence) and sort.
    if closed:
        by_ts: dict[int, dict[str, Any]] = {}
        for b in closed:
            by_ts[int(b["ts"])] = b
        closed = [by_ts[k] for k in sorted(by_ts)]

    last = _num(meta.get("regularMarketPrice")) or last_valid_close or (closed[-1]["c"] if closed else 0.0)
    prev = _num(meta.get("previousClose")) or _num(meta.get("chartPreviousClose")) or last
    change_pct = (last / prev - 1.0) * 100.0 if prev and prev > 0 and last else 0.0
    high24 = _num(meta.get("regularMarketDayHigh"))
    low24 = _num(meta.get("regularMarketDayLow"))
    if high24 is None and closed:
        high24 = max(b["h"] for b in closed[-288:])
    if low24 is None and closed:
        low24 = min(b["l"] for b in closed[-288:])
    quote_ts_s = _num(meta.get("regularMarketTime"))
    quote_ts_ms = int(quote_ts_s * 1000) if quote_ts_s else (last_valid_ts or now_ms)
    quote = {
        "last": float(last),
        "open24h": float(prev),
        "high24h": float(high24 or last),
        "low24h": float(low24 or last),
        "vol24h": 0.0,
        "change24h_pct": float(change_pct),
        "ts": int(quote_ts_ms),
        "currency": meta.get("currency"),
        "exchange": meta.get("exchangeName"),
    }
    return {"closed": closed, "forming": forming, "quote": quote, "meta": meta}


class YahooClient:
    """Small retrying async wrapper around the Yahoo chart endpoint."""

    def __init__(self, timeout: float = 15.0) -> None:
        self._client = httpx.AsyncClient(
            base_url=BASE_URL, timeout=timeout, headers=HEADERS, follow_redirects=True
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _chart(
        self,
        symbol: str,
        interval: str,
        range_: str,
        retries: int = 3,
        base_delay: float = 0.4,
        bar_ms: int = BAR_MS,
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        params = {"interval": interval, "range": range_, "includePrePost": "false"}
        for attempt in range(retries):
            try:
                resp = await self._client.get(
                    f"/v8/finance/chart/{symbol}", params=params
                )
                if resp.status_code == 404:
                    raise YahooError(f"symbol not found: {symbol}")
                resp.raise_for_status()
                payload = resp.json()
                return parse_chart(payload, int(time.time() * 1000), bar_ms=bar_ms)
            except YahooError:
                raise
            except (httpx.HTTPError, ValueError) as exc:
                last_error = exc
                if attempt + 1 < retries:
                    await asyncio.sleep(base_delay * (attempt + 1))
        raise YahooError(f"Yahoo chart {symbol} failed: {last_error}")

    async def fetch_history(self, symbol: str, days: int = 60) -> list[dict[str, Any]]:
        """Fetch closed 5m bars for roughly ``days`` days (Yahoo max: 60d)."""
        parsed = await self._chart(symbol, "5m", f"{min(days, 60)}d", retries=3)
        closed = parsed["closed"]
        if len(closed) < 300:
            raise YahooError(f"not enough history for {symbol} ({len(closed)} bars)")
        return closed

    async def fetch_15m_history(self, symbol: str, days: int = 60) -> list[dict[str, Any]]:
        """Closed 15m bars for roughly ``days`` days (Yahoo max range with 15m: 60d)."""
        parsed = await self._chart(
            symbol, "15m", f"{min(days, 60)}d", retries=3, bar_ms=900_000
        )
        closed = parsed["closed"]
        if len(closed) < 200:
            raise YahooError(f"not enough 15m history for {symbol} ({len(closed)} bars)")
        return closed

    async def fetch_daily(self, symbol: str, range_: str = "1y") -> list[dict[str, Any]]:
        """Closed daily bars for roughly ``range_`` (Yahoo daily range)."""
        parsed = await self._chart(
            symbol, "1d", range_, retries=3, bar_ms=86_400_000
        )
        closed = parsed["closed"]
        if len(closed) < 20:
            raise YahooError(f"not enough daily history for {symbol} ({len(closed)} bars)")
        return closed

    async def fetch_live(self, symbol: str) -> dict[str, Any]:
        """Recent closed bars + forming bar + quote (1 day of 5m data)."""
        return await self._chart(symbol, "5m", "1d", retries=2)

    async def fetch_quote(self, symbol: str) -> dict[str, Any]:
        """Lightweight quote for the watchlist (1 day of 15m data)."""
        parsed = await self._chart(symbol, "15m", "1d", retries=2)
        return parsed["quote"]

    async def fetch_5m_day(self, symbol: str) -> dict[str, Any]:
        """5-minute candles over ~24h: closed bars, forming bar and quote."""
        return await self._chart(symbol, "5m", "1d", retries=2)
