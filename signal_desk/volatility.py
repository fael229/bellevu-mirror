"""Service volatilité temps réel pour les 98 paires de devises FX.

Un cycle récupère les bougies 5 min des dernières 24 h via Yahoo Finance
(concurrence 6, ~4-5 s pour les 98 paires), calcule la volatilité réalisée
1 h / 24 h, la variation 5 min / 24 h et le proxy de liquidité, puis dort
``refresh_s`` secondes avant le cycle suivant.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import Any

from . import yahoo
from .pairs import FX_PAIRS, decimals_for
from .vol_calc import compute_volatility_row, liquidity_profile

log = logging.getLogger("signal_desk.volatility")

VOLATILITY_REFRESH_S = 20.0
VOLATILITY_CONCURRENCY = 6


def _iso_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _iso_ts(ts: float | None) -> str | None:
    if not ts:
        return None
    return (
        datetime.fromtimestamp(ts, tz=timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _base_row(meta: dict[str, Any]) -> dict[str, Any]:
    liq = liquidity_profile(meta)
    return {
        "symbol": meta["symbol"],
        "code": meta["code"],
        "label": meta["label"],
        "group": meta["group"],
        "source": meta.get("source") or "yahoo",
        "decimals": int(meta.get("decimals") or 5),
        "price": None,
        "change_5m_pct": None,
        "change_1h_pct": None,
        "change_24h_pct": None,
        "vol_1h_ann_pct": None,
        "vol_24h_ann_pct": None,
        "range_24h_pct": None,
        "liquidity_label": liq["label"],
        "liquidity_rank": liq["rank"],
        "liquidity_score": liq["score"],
        "status": "pending",
        "stale": False,
        "bars": 0,
        "last_bar_ts": None,
        "updated_at": None,
        "spark": [],
    }


def _error_row(meta: dict[str, Any], message: str) -> dict[str, Any]:
    row = _base_row(meta)
    row["status"] = "error"
    row["error"] = message
    row["updated_at"] = _iso_now()
    return row


def _sort_key(row: dict[str, Any]) -> tuple:
    status = row.get("status")
    vol_1h = row.get("vol_1h_ann_pct")
    vol_24h = row.get("vol_24h_ann_pct")
    label = str(row.get("label") or "")
    if status == "ready" and vol_1h is not None:
        return (0, -float(vol_1h), -(float(vol_24h) if vol_24h is not None else -1.0), label)
    if status == "ready":
        return (1, 0.0, -(float(vol_24h) if vol_24h is not None else -1.0), label)
    if status == "pending":
        return (2, 0.0, 0.0, label)
    return (3, 0.0, 0.0, label)


class VolatilityService:
    """Balayage périodique des paires FX pour le classement de volatilité."""

    def __init__(
        self,
        refresh_s: float = VOLATILITY_REFRESH_S,
        concurrency: int = VOLATILITY_CONCURRENCY,
    ) -> None:
        self._yahoo = yahoo.YahooClient()
        self._refresh_s = float(refresh_s)
        self._concurrency = max(1, int(concurrency))
        self._metas = list(FX_PAIRS)
        self._rows: dict[str, dict[str, Any]] = {
            meta["symbol"]: _base_row(meta) for meta in self._metas
        }
        self._total = len(self._metas)
        self._progress = 0
        self._refreshing = False
        self._updated_ts = 0.0
        self._started_ts = 0.0
        self._last_errors = 0
        self._generation = 0
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    # -- lifecycle ---------------------------------------------------------
    def ensure_started(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(
                self._loop(), name="signal-desk-volatility"
            )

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

    async def _loop(self) -> None:
        while True:
            try:
                await self._run()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - le service doit survivre
                log.warning("volatility cycle failed: %s", exc)
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=self._refresh_s)
            except asyncio.TimeoutError:
                pass
            self._wake.clear()

    # -- cycle -------------------------------------------------------------
    async def _run(self) -> None:
        self._generation += 1
        gen = self._generation
        self._refreshing = True
        self._progress = 0
        self._total = len(self._metas)
        self._started_ts = time.time()
        sem = asyncio.Semaphore(self._concurrency)
        cycle_errors = 0

        async def one(meta: dict[str, Any]) -> None:
            nonlocal cycle_errors
            symbol = meta["symbol"]
            async with sem:
                try:
                    parsed = await self._yahoo.fetch_5m_day(symbol)
                    quote = parsed.get("quote") or {}
                    raw_price = quote.get("last")
                    if raw_price is None and parsed.get("closed"):
                        raw_price = parsed["closed"][-1].get("c")
                    price = float(raw_price) if raw_price is not None else None
                    decimals = (
                        decimals_for(symbol, price)
                        if price is not None and price > 0
                        else int(meta.get("decimals") or 5)
                    )
                    row = compute_volatility_row(
                        meta, parsed, decimals, updated_at=_iso_now()
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 - une paire isolée peut échouer
                    cycle_errors += 1
                    log.debug("volatility row failed %s: %s", symbol, exc)
                    previous = self._rows.get(symbol)
                    if previous and previous.get("status") == "ready":
                        row = previous
                    else:
                        row = _error_row(meta, f"{type(exc).__name__}: {exc}")
                if gen != self._generation:
                    return
                self._rows[symbol] = row
                self._progress += 1

        try:
            await asyncio.gather(*(one(meta) for meta in self._metas))
        finally:
            if gen == self._generation:
                self._refreshing = False
                self._updated_ts = time.time()
                self._last_errors = cycle_errors
                ready = sum(
                    1 for r in self._rows.values() if r.get("status") == "ready"
                )
                log.info(
                    "volatility cycle done: %d/%d ready, %d errors",
                    ready,
                    self._total,
                    cycle_errors,
                )

    # -- lecture -----------------------------------------------------------
    def payload(self) -> dict[str, Any]:
        rows = sorted(self._rows.values(), key=_sort_key)
        ready = sum(1 for r in rows if r.get("status") == "ready")
        errors = sum(1 for r in rows if r.get("status") == "error")
        pending = len(rows) - ready - errors
        return {
            "ok": True,
            "count": len(rows),
            "total": self._total,
            "ready": ready,
            "errors": errors,
            "pending": pending,
            "refreshing": self._refreshing,
            "progress": self._progress,
            "started_at": _iso_ts(self._started_ts),
            "updated_at": _iso_ts(self._updated_ts),
            "refresh_interval_s": self._refresh_s + 5.0,
            "last_cycle_errors": self._last_errors,
            "methodology": {
                "vol_1h": "Écart-type annualisé des rendements 5 min sur 60 min",
                "vol_24h": "Écart-type annualisé des rendements 5 min sur 24 h",
                "liquidity": "Proxy qualitatif BIS 2022 (EUR/USD = 100), pas un volume ferme",
            },
            "rows": rows,
        }

    def force_refresh(self) -> bool:
        if self._refreshing:
            return False
        self._wake.set()
        return True


volatility = VolatilityService()
