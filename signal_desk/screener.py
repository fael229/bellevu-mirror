"""Service screener multi-paires : balaye les 99 marchés en tâche de fond.

Chaque paire est analysée en 15m / 1H / 4H / 1D (8 méthodes, voir
``ta_analysis.py``). Les lignes de la liste sont mises à jour toutes les
15 minutes ; le détail complet (avec le 5m) est calculé à la demande et gardé
en cache LRU (12 entrées, TTL 120 s). Le service possède ses propres clients
Yahoo / OKX pour ne pas interférer avec le flux live du Signal Desk.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any

from . import okx, yahoo
from .pairs import ALL_PAIRS, decimals_for, get_pair
from .ta_analysis import analyze_pair, resample_bars, screener_row

log = logging.getLogger("signal_desk.screener")

SCREENER_REFRESH_S = 900.0     # rafraîchit tout le screener toutes les 15 minutes
SCREENER_CONCURRENCY = 4       # paires traitées en parallèle
DETAIL_TTL_S = 120.0           # cache du détail
DETAIL_CACHE_MAX = 12          # entrées LRU du détail
HISTORY_DAYS = 60


def _iso_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _pending_row(meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "symbol": meta["symbol"],
        "code": meta["code"],
        "label": meta["label"],
        "group": meta["group"],
        "source": meta["source"],
        "decimals": int(meta.get("decimals") or 2),
        "price": None,
        "change24h_pct": None,
        "status": "pending",
        "bias": None,
        "direction": None,
        "score": None,
        "confidence": None,
        "confidence_label": None,
        "summary": None,
        "tf": {},
        "last_bar_ts": None,
        "updated_at": None,
    }


def _error_row(meta: dict[str, Any], message: str) -> dict[str, Any]:
    row = _pending_row(meta)
    row["status"] = "error"
    row["error"] = message
    row["updated_at"] = _iso_now()
    return row


class ScreenerService:
    """Balayage périodique de toutes les paires + détail à la demande."""

    def __init__(
        self,
        refresh_s: float = SCREENER_REFRESH_S,
        concurrency: int = SCREENER_CONCURRENCY,
        detail_ttl_s: float = DETAIL_TTL_S,
        detail_cache_max: int = DETAIL_CACHE_MAX,
    ) -> None:
        self._yahoo = yahoo.YahooClient()
        self._okx = okx.OkxClient("BTC-USDT")
        self._refresh_s = float(refresh_s)
        self._concurrency = max(1, int(concurrency))
        self._detail_ttl_s = float(detail_ttl_s)
        self._detail_cache_max = max(1, int(detail_cache_max))

        self._rows: dict[str, dict[str, Any]] = {
            meta["symbol"]: _pending_row(meta) for meta in ALL_PAIRS
        }
        self._progress = 0
        self._total = len(ALL_PAIRS)
        self._refreshing = False
        self._updated_ts: float = 0.0
        self._started_ts: float = 0.0
        self._generation = 0
        self._last_cycle_errors = 0
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

        self._detail_cache: "OrderedDict[str, tuple[float, dict[str, Any]]]" = OrderedDict()
        self._detail_locks: dict[str, asyncio.Lock] = {}

    # -- lifecycle ---------------------------------------------------------
    def ensure_started(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop(), name="signal-desk-screener")

    async def aclose(self) -> None:
        task = self._task
        self._task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        await self._yahoo.aclose()
        await self._okx.aclose()

    async def _loop(self) -> None:
        while True:
            try:
                await self._run()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - le screener doit survivre à un cycle
                log.warning("screener cycle failed: %s", exc)
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=self._refresh_s)
            except asyncio.TimeoutError:
                pass
            self._wake.clear()

    # -- cycle complet -----------------------------------------------------
    async def _run(self) -> None:
        self._generation += 1
        gen = self._generation
        self._refreshing = True
        self._progress = 0
        self._total = len(ALL_PAIRS)
        self._started_ts = time.time()
        sem = asyncio.Semaphore(self._concurrency)
        errors = 0

        async def one(meta: dict[str, Any]) -> None:
            nonlocal errors
            symbol = meta["symbol"]
            async with sem:
                try:
                    row = await self._compute_row(meta)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 - une paire en erreur n'arrête pas le scan
                    errors += 1
                    row = _error_row(meta, f"{type(exc).__name__}: {exc}")
                    log.info("screener row failed %s: %s", symbol, row["error"])
                if gen != self._generation:
                    return
                self._rows[symbol] = row
                self._progress += 1

        try:
            await asyncio.gather(*(one(meta) for meta in ALL_PAIRS))
        finally:
            self._refreshing = False
            if gen == self._generation:
                self._updated_ts = time.time()
                self._last_cycle_errors = errors
                ready = sum(1 for r in self._rows.values() if r.get("status") == "ready")
                log.info(
                    "screener cycle done: %d/%d ready, %d errors",
                    ready, self._total, errors,
                )

    async def _compute_row(self, meta: dict[str, Any]) -> dict[str, Any]:
        symbol = meta["symbol"]
        if meta["source"] == "okx":
            bars5 = await self._okx.fetch_history(days=HISTORY_DAYS, concurrency=8)
            base = resample_bars(bars5, 15)
            daily = resample_bars(bars5, 1440)
            base_tf_minutes = 15
        else:
            base = await self._yahoo.fetch_15m_history(symbol, days=HISTORY_DAYS)
            try:
                daily = await self._yahoo.fetch_daily(symbol, range_="1y")
            except Exception as exc:  # noqa: BLE001 - le 15m suffit à reconstruire le daily
                log.debug("daily unavailable for %s: %s", symbol, exc)
                daily = []
            base_tf_minutes = 15
        if not base:
            raise RuntimeError("aucune bougie 15m")
        decimals = decimals_for(symbol, float(base[-1]["c"]))
        analysis = await asyncio.to_thread(
            analyze_pair,
            meta,
            base,
            daily,
            decimals,
            base_tf_minutes,
            False,
            _iso_now(),
        )
        return screener_row(analysis)

    # -- lecture -----------------------------------------------------------
    def screener_payload(self) -> dict[str, Any]:
        rows = [self._rows[meta["symbol"]] for meta in ALL_PAIRS]
        groups: list[dict[str, Any]] = []
        seen: dict[str, int] = {}
        for meta in ALL_PAIRS:
            g = meta["group"]
            if g not in seen:
                seen[g] = len(groups)
                groups.append({"name": g, "count": 0})
            groups[seen[g]]["count"] += 1
        ready = sum(1 for r in rows if r.get("status") == "ready")
        errors = sum(1 for r in rows if r.get("status") == "error")
        pending = len(rows) - ready - errors
        return {
            "ok": True,
            "count": len(rows),
            "groups": groups,
            "refreshing": self._refreshing,
            "progress": self._progress,
            "total": self._total,
            "ready": ready,
            "errors": errors,
            "pending": pending,
            "started_at": (
                datetime.fromtimestamp(self._started_ts, tz=timezone.utc)
                .isoformat(timespec="seconds")
                .replace("+00:00", "Z")
                if self._started_ts
                else None
            ),
            "updated_at": (
                datetime.fromtimestamp(self._updated_ts, tz=timezone.utc)
                .isoformat(timespec="seconds")
                .replace("+00:00", "Z")
                if self._updated_ts
                else None
            ),
            "refresh_interval_s": self._refresh_s,
            "rows": rows,
        }

    def force_refresh(self) -> bool:
        """Demande un nouveau balayage immédiat ; False si un cycle tourne déjà."""
        if self._refreshing:
            return False
        self._wake.set()
        return True

    async def detail(self, symbol: str) -> dict[str, Any]:
        meta = get_pair(symbol)
        if meta is None:
            raise KeyError(symbol)
        now = time.monotonic()
        cached = self._detail_cache.get(symbol)
        if cached is not None and (now - cached[0]) < self._detail_ttl_s:
            self._detail_cache.move_to_end(symbol)
            return cached[1]
        lock = self._detail_locks.get(symbol)
        if lock is None:
            lock = asyncio.Lock()
            self._detail_locks[symbol] = lock
        async with lock:
            cached = self._detail_cache.get(symbol)
            if cached is not None and (time.monotonic() - cached[0]) < self._detail_ttl_s:
                self._detail_cache.move_to_end(symbol)
                return cached[1]
            analysis = await self._compute_detail(meta)
            self._detail_cache[symbol] = (time.monotonic(), analysis)
            self._detail_cache.move_to_end(symbol)
            while len(self._detail_cache) > self._detail_cache_max:
                self._detail_cache.popitem(last=False)
            return analysis

    async def _compute_detail(self, meta: dict[str, Any]) -> dict[str, Any]:
        symbol = meta["symbol"]
        if meta["source"] == "okx":
            bars5 = await self._okx.fetch_history(days=HISTORY_DAYS, concurrency=8)
            daily = resample_bars(bars5, 1440)
            base_tf_minutes = 5
        else:
            bars5 = await self._yahoo.fetch_history(symbol, days=HISTORY_DAYS)
            try:
                daily = await self._yahoo.fetch_daily(symbol, range_="1y")
            except Exception as exc:  # noqa: BLE001
                log.debug("daily unavailable for %s: %s", symbol, exc)
                daily = []
            base_tf_minutes = 5
        if not bars5:
            raise RuntimeError("aucune bougie 5m")
        decimals = decimals_for(symbol, float(bars5[-1]["c"]))
        return await asyncio.to_thread(
            analyze_pair,
            meta,
            bars5,
            daily,
            decimals,
            base_tf_minutes,
            True,
            _iso_now(),
        )


screener = ScreenerService()
