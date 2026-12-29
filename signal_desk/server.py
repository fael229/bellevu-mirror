"""Bellevu Signal Desk — FastAPI server (multi-pair Forex + crypto).

Endpoints
---------
GET  /                      web UI (Signal Desk)
GET  /screener              web UI (Screener multi-paires, 8 méthodes × 5 timeframes)
GET  /volatility            web UI (Volatilité FX temps réel, triée décroissante)
GET  /api/state             active pair full signal payload (closed-bar state machine + live bar)
POST /api/symbol            switch active pair  {"symbol": "EURUSD=X"}
GET  /api/pairs             all pairs with live watchlist quotes
GET  /api/screener          screener list: 99 rows (price, 24h change, bias, TF map, confidence)
POST /api/screener/refresh  trigger an immediate screener scan (returns the current payload)
GET  /api/volatility        FX volatility ranking: 98 rows sorted by 1h realized vol
POST /api/volatility/refresh trigger an immediate volatility refresh
GET  /api/analysis?symbol=  full multi-method / multi-timeframe analysis for one pair
GET  /api/health            liveness + feed diagnostics
GET  /api/events            Server-Sent Events stream pushing ``/api/state`` on each refresh

Data sources
------------
* Forex (98 pairs) : Yahoo Finance public chart API, no API key
  (5m 60d live + screener 15m 60d / daily 1y).
* BTC-USDT         : OKX public market API, 5m candles (resampled to 15m/1H/4H/1D).

Run with:
    .\\.venv\\Scripts\\python.exe -m signal_desk --host 127.0.0.1 --port 8787
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import okx, yahoo
from .pairs import ALL_PAIRS, DEFAULT_SYMBOL, FX_PAIRS, decimals_for, get_pair
from .screener import screener
from .strategy import BAR_MS, Params, analyze_closed, build_payload
from .volatility import volatility

log = logging.getLogger("signal_desk.server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)

WEB_DIR = Path(__file__).resolve().parent / "web"
HISTORY_DAYS = 60
HISTORY_REFRESH_S = 900.0       # reload full history every 15 minutes
FX_TICK_S = 4.0                 # refresh live FX price/bar every 4 seconds
CRYPTO_TICK_S = 2.0             # refresh live crypto price/bar every 2 seconds
RECENT_LIMIT = 24
QUOTE_REFRESH_S = 45.0          # refresh all watchlist quotes every 45 seconds
QUOTE_CONCURRENCY = 6
MARKET_CLOSED_AFTER_MS = 20 * 60 * 1000   # no fresh data for 20 min => market closed
CACHE_MAX = 6


def _iso(ms: int | float | None) -> str | None:
    if ms is None:
        return None
    return (
        datetime.fromtimestamp(float(ms) / 1000.0, tz=timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


class SignalEngine:
    """Multi-symbol engine: cached history per pair + live tick for the active pair."""

    def __init__(self) -> None:
        self.active_symbol = DEFAULT_SYMBOL
        self._okx = okx.OkxClient("BTC-USDT")
        self._yahoo = yahoo.YahooClient()
        self._lock = asyncio.Lock()
        self._cache: dict[str, dict[str, Any]] = {}
        self._quotes: dict[str, dict[str, Any]] = {}
        self._quotes_updated_at: float = 0.0
        self._payload: dict[str, Any] | None = None
        self._gen: int = 0
        self._loading_symbol: str | None = None
        self._last_error: str | None = None
        self._tick_ts: float = 0.0
        self._wake = asyncio.Event()
        self._sleep_wake = asyncio.Event()
        self._tasks: list[asyncio.Task[None]] = []

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if not self._tasks:
            self._tasks = [
                asyncio.create_task(self._run_loop(), name="signal-desk-live"),
                asyncio.create_task(self._quote_loop(), name="signal-desk-quotes"),
            ]

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            try:
                await t
            except asyncio.CancelledError:
                pass
        self._tasks = []
        await self._okx.aclose()
        await self._yahoo.aclose()

    # -- helpers -----------------------------------------------------------
    def _tick_interval(self) -> float:
        meta = get_pair(self.active_symbol)
        return CRYPTO_TICK_S if meta and meta["source"] == "okx" else FX_TICK_S

    async def _pause(self, seconds: float) -> None:
        self._sleep_wake.clear()
        try:
            await asyncio.wait_for(self._sleep_wake.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass

    def _merge_closed(self, entry: dict[str, Any], new_bars: list[dict[str, Any]]) -> bool:
        bars: list[dict[str, Any]] = entry["bars"]
        if not new_bars:
            return False
        last_ts = int(bars[-1]["ts"])
        adds: list[dict[str, Any]] = []
        seen: set[int] = set()
        for b in new_bars:
            ts = int(b["ts"])
            if ts > last_ts and ts not in seen:
                adds.append(b)
                seen.add(ts)
        if not adds:
            return False
        adds.sort(key=lambda b: int(b["ts"]))
        bars.extend(adds)
        return True

    # -- history loading ---------------------------------------------------
    async def _load_history(self, symbol: str, gen: int) -> None:
        meta = get_pair(symbol)
        if meta is None:
            raise ValueError(f"unknown symbol {symbol}")
        self._loading_symbol = symbol
        try:
            if meta["source"] == "okx":
                bars = await self._okx.fetch_history(days=HISTORY_DAYS, concurrency=8)
            else:
                bars = await self._yahoo.fetch_history(symbol, days=HISTORY_DAYS)
            decimals = decimals_for(symbol, float(bars[-1]["c"]))
            analysis = await asyncio.to_thread(
                analyze_closed, bars, Params, None, decimals
            )
            entry = {
                "bars": bars,
                "analysis": analysis,
                "history_ts": time.time(),
                "meta": meta,
                "decimals": decimals,
            }
            self._cache[symbol] = entry
            # LRU eviction (never evict the active pair)
            for key in list(self._cache):
                if len(self._cache) <= CACHE_MAX:
                    break
                if key != self.active_symbol:
                    self._cache.pop(key, None)
            log.info("history loaded %s: %d bars (decimals=%d)", symbol, len(bars), decimals)
        finally:
            if self._loading_symbol == symbol:
                self._loading_symbol = None

    # -- live tick ---------------------------------------------------------
    async def _refresh_live(self, symbol: str, gen: int) -> None:
        entry = self._cache.get(symbol)
        if entry is None:
            return
        meta = entry["meta"]
        now_ms = int(time.time() * 1000)
        market_closed = False

        if meta["source"] == "okx":
            ticker_res, recent_res = await asyncio.gather(
                self._okx.fetch_ticker(),
                self._okx.fetch_recent(RECENT_LIMIT),
                return_exceptions=True,
            )
            ticker = None if isinstance(ticker_res, Exception) else ticker_res
            recent = None if isinstance(recent_res, Exception) else recent_res
            if isinstance(ticker_res, Exception):
                log.debug("okx ticker failed: %s", ticker_res)
            if isinstance(recent_res, Exception):
                log.debug("okx recent failed: %s", recent_res)
            forming = None
            if recent:
                new_closed = [b for b in recent if b["confirm"]]
                if self._merge_closed(entry, new_closed):
                    entry["analysis"] = await asyncio.to_thread(
                        analyze_closed, entry["bars"], Params, None, entry["decimals"]
                    )
                forming = next((b for b in recent if not b["confirm"]), None)
                if forming is None and recent:
                    forming = recent[-1]
            if ticker is not None:
                self._quotes[symbol] = {
                    "last": ticker["last"],
                    "change24h_pct": ticker["change24h_pct"],
                    "high24h": ticker["high24h"],
                    "low24h": ticker["low24h"],
                    "vol24h": ticker.get("vol24h", 0.0),
                    "ts": ticker["ts"],
                    "decimals": entry["decimals"],
                    "stale": False,
                }
        else:
            live = await self._yahoo.fetch_live(symbol)
            ticker = live["quote"]
            forming = live["forming"]
            if self._merge_closed(entry, live["closed"]):
                entry["analysis"] = await asyncio.to_thread(
                    analyze_closed, entry["bars"], Params, None, entry["decimals"]
                )
            activity_ms = int(ticker.get("ts") or 0)
            if forming and forming.get("raw_ts"):
                activity_ms = max(activity_ms, int(forming["raw_ts"]))
            market_closed = (now_ms - activity_ms) > MARKET_CLOSED_AFTER_MS
            if market_closed:
                forming = None
            elif forming is None or int(forming["ts"]) < (now_ms // BAR_MS) * BAR_MS - BAR_MS:
                # Market open but Yahoo did not send a partial bar: synthesize it.
                last_close = float(entry["bars"][-1]["c"])
                last_price = float(ticker["last"])
                forming = {
                    "ts": (now_ms // BAR_MS) * BAR_MS,
                    "o": last_close,
                    "h": max(last_close, last_price),
                    "l": min(last_close, last_price),
                    "c": last_price,
                    "v": 0.0,
                }
            self._quotes[symbol] = {
                "last": ticker["last"],
                "change24h_pct": ticker["change24h_pct"],
                "high24h": ticker["high24h"],
                "low24h": ticker["low24h"],
                "vol24h": ticker.get("vol24h", 0.0),
                "ts": ticker["ts"],
                "decimals": entry["decimals"],
                "stale": market_closed,
            }

        if gen != self._gen or self.active_symbol != symbol:
            return

        payload = build_payload(
            entry["analysis"],
            forming,
            ticker,
            now_ms,
            Params,
            symbol=symbol,
            display=meta["label"],
            source=meta["source"],
            decimals=entry["decimals"],
            market_closed=market_closed,
        )
        payload["feed"] = {
            "symbol": symbol,
            "display": meta["label"],
            "source": meta["source"],
            "history_bars": len(entry["bars"]),
            "history_age_s": round(time.time() - entry["history_ts"], 1),
            "tick_age_s": round(time.time() - self._tick_ts, 1) if self._tick_ts else None,
            "last_error": self._last_error,
            "stale": self._last_error is not None,
            "market_closed": market_closed,
        }
        self._payload = payload
        self._tick_ts = time.time()

    # -- background loops --------------------------------------------------
    async def _run_loop(self) -> None:
        while True:
            try:
                sym = self.active_symbol
                gen = self._gen
                entry = self._cache.get(sym)
                now = time.time()
                if entry is None or (now - entry["history_ts"]) >= HISTORY_REFRESH_S:
                    await self._load_history(sym, gen)
                if gen == self._gen and self.active_symbol == sym:
                    await self._refresh_live(sym, gen)
                    self._last_error = None
                self._wake.set()
                self._wake.clear()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - keep the feed alive on any failure
                self._last_error = f"{type(exc).__name__}: {exc}"
                log.warning("live refresh failed (%s): %s", self.active_symbol, self._last_error)
                self._wake.set()
                self._wake.clear()
            await self._pause(self._tick_interval())

    async def _quote_loop(self) -> None:
        await asyncio.sleep(0.5)
        while True:
            try:
                await self._refresh_quotes()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("quote refresh failed: %s", exc)
            await asyncio.sleep(QUOTE_REFRESH_S)

    async def _refresh_quotes(self) -> None:
        sem = asyncio.Semaphore(QUOTE_CONCURRENCY)
        now_ms = int(time.time() * 1000)

        async def one(meta: dict[str, Any]) -> None:
            symbol = meta["symbol"]
            async with sem:
                try:
                    if meta["source"] == "okx":
                        t = await self._okx.fetch_ticker()
                        self._quotes[symbol] = {
                            "last": t["last"],
                            "change24h_pct": t["change24h_pct"],
                            "high24h": t["high24h"],
                            "low24h": t["low24h"],
                            "vol24h": t.get("vol24h", 0.0),
                            "ts": t["ts"],
                            "decimals": int(meta["decimals"]),
                            "stale": False,
                        }
                    else:
                        q = await self._yahoo.fetch_quote(symbol)
                        dec = decimals_for(symbol, q["last"])
                        self._quotes[symbol] = {
                            "last": q["last"],
                            "change24h_pct": q["change24h_pct"],
                            "high24h": q["high24h"],
                            "low24h": q["low24h"],
                            "vol24h": 0.0,
                            "ts": q["ts"],
                            "decimals": dec,
                            "stale": (now_ms - int(q["ts"])) > MARKET_CLOSED_AFTER_MS,
                        }
                except Exception as exc:  # noqa: BLE001 - keep previous quote
                    log.debug("quote failed %s: %s", symbol, exc)

        await asyncio.gather(*(one(m) for m in ALL_PAIRS))
        self._quotes_updated_at = time.time()

    # -- symbol switching --------------------------------------------------
    async def switch(self, symbol: str) -> dict[str, Any] | None:
        meta = get_pair(symbol)
        if meta is None:
            raise KeyError(symbol)
        if (
            symbol == self.active_symbol
            and self._payload is not None
            and self._payload.get("symbol") == symbol
        ):
            return await self.snapshot()
        async with self._lock:
            self._gen += 1
            gen = self._gen
            self.active_symbol = symbol
            self._payload = None
            self._last_error = None
            self._loading_symbol = symbol
        self._sleep_wake.set()
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            await asyncio.sleep(0.15)
            if self._gen != gen:
                return await self.snapshot()
            if (
                self._payload is not None
                and self._payload.get("symbol") == symbol
            ):
                return await self.snapshot()
            if self._last_error and self._loading_symbol is None:
                raise RuntimeError(self._last_error)
        raise TimeoutError(f"chargement trop long pour {symbol}")

    # -- reads -------------------------------------------------------------
    async def snapshot(self) -> dict[str, Any] | None:
        async with self._lock:
            if self._payload is None:
                return None
            out = dict(self._payload)
            now_ms = int(time.time() * 1000)
            out["server_time"] = _iso(now_ms)
            clock = dict(out.get("clock", {}))
            if clock.get("next_close") and not clock.get("market_closed"):
                try:
                    nc = datetime.fromisoformat(clock["next_close"].replace("Z", "+00:00"))
                    secs = max(0.0, nc.timestamp() - now_ms / 1000.0)
                    clock["seconds_to_close"] = secs
                    clock["progress_pct"] = min(100.0, max(0.0, (1.0 - secs / 300.0) * 100.0))
                except ValueError:
                    pass
            out["clock"] = clock
            return out

    def pairs_payload(self) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        for meta in ALL_PAIRS:
            q = self._quotes.get(meta["symbol"])
            rows.append(
                {
                    "symbol": meta["symbol"],
                    "label": meta["label"],
                    "base": meta["base"],
                    "quote": meta["quote"],
                    "group": meta["group"],
                    "source": meta["source"],
                    "decimals": int(q["decimals"]) if q else int(meta["decimals"]),
                    "quote": q,
                }
            )
        return {
            "ok": True,
            "active": self.active_symbol,
            "default": DEFAULT_SYMBOL,
            "count": len(ALL_PAIRS),
            "fx_count": len(FX_PAIRS),
            "updated_at": _iso(self._quotes_updated_at * 1000) if self._quotes_updated_at else None,
            "pairs": rows,
        }

    async def wait_update(self) -> None:
        await self._wake.wait()


engine = SignalEngine()


@asynccontextmanager
async def lifespan(_: FastAPI):
    engine.start()
    screener.ensure_started()
    volatility.ensure_started()
    yield
    await engine.stop()
    await screener.aclose()
    await volatility.aclose()


app = FastAPI(title="Bellevu Signal Desk", version="2.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/screener")
async def screener_page() -> FileResponse:
    return FileResponse(WEB_DIR / "screener.html")


@app.get("/volatility")
async def volatility_page() -> FileResponse:
    return FileResponse(WEB_DIR / "volatility.html")


@app.get("/api/volatility")
async def volatility_list() -> JSONResponse:
    return JSONResponse(volatility.payload())


@app.post("/api/volatility/refresh")
async def volatility_refresh() -> JSONResponse:
    started = volatility.force_refresh()
    payload = volatility.payload()
    payload["started"] = started
    return JSONResponse(payload)


@app.get("/api/screener")
async def screener_list() -> JSONResponse:
    return JSONResponse(screener.screener_payload())


@app.post("/api/screener/refresh")
async def screener_refresh() -> JSONResponse:
    started = screener.force_refresh()
    payload = screener.screener_payload()
    payload["started"] = started
    return JSONResponse(payload)


@app.get("/api/analysis")
async def analysis(symbol: str = "") -> JSONResponse:
    sym = symbol.strip()
    if not sym:
        return JSONResponse({"ok": False, "error": "paramètre symbol manquant"}, status_code=400)
    meta = get_pair(sym)
    if meta is None:
        return JSONResponse({"ok": False, "error": f"paire inconnue: {sym}"}, status_code=404)
    try:
        result = await screener.detail(sym)
    except TimeoutError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=504)
    except Exception as exc:  # noqa: BLE001
        log.warning("analysis failed %s: %s", sym, exc)
        return JSONResponse(
            {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status_code=502
        )
    return JSONResponse(result)


@app.get("/api/health")
async def health() -> JSONResponse:
    snap = await engine.snapshot()
    return JSONResponse(
        {
            "ok": snap is not None,
            "active": engine.active_symbol,
            "has_payload": snap is not None,
            "loading_symbol": engine._loading_symbol,
            "cache": list(engine._cache.keys()),
            "quotes": len(engine._quotes),
            "quotes_updated_at": _iso(engine._quotes_updated_at * 1000)
            if engine._quotes_updated_at
            else None,
            "last_error": engine._last_error,
            "params": {
                "name": Params.NAME,
                "risk_pct": Params.STOP * 100.0 * Params.MAX_W,
                "stop_pct": Params.STOP * 100.0,
                "short_tp_pct": Params.SHORT_TP * 100.0,
                "long_tp_pct": Params.LONG_TP * 100.0,
                "short_threshold_pct": Params.SHORT_THRESHOLD * 100.0,
                "long_r24_threshold_pct": Params.LONG_R24_THRESHOLD * 100.0,
                "long_r48_threshold_pct": Params.LONG_R48_THRESHOLD * 100.0,
                "cooldown_bars": Params.COOLDOWN,
                "max_hold_bars": Params.MAX_HOLD,
                "addons": {
                    "r3": {
                        "lookback_bars": Params.R3_LOOKBACK,
                        "threshold_pct": round(-Params.R3_THRESHOLD * 100.0, 2),
                        "hour_start": Params.R3_HOUR_START,
                        "hour_end": Params.R3_HOUR_END,
                        "tp_pct": round(Params.R3_TP * 100.0, 2),
                        "sl_pct": round(Params.R3_SL * 100.0, 2),
                        "hold_bars": Params.R3_HOLD,
                    },
                    "r12": {
                        "lookback_bars": Params.R12_LOOKBACK,
                        "threshold_pct": round(-Params.R12_THRESHOLD * 100.0, 2),
                        "hour_start": Params.R12_HOUR_START,
                        "hour_end": Params.R12_HOUR_END,
                        "tp_pct": round(Params.R12_TP * 100.0, 2),
                        "sl_pct": round(Params.R12_SL * 100.0, 2),
                        "hold_bars": Params.R12_HOLD,
                    },
                },
            },
        }
    )


@app.get("/api/pairs")
async def pairs() -> JSONResponse:
    return JSONResponse(engine.pairs_payload())


@app.get("/api/state")
async def state() -> JSONResponse:
    snap = await engine.snapshot()
    if snap is None:
        meta = get_pair(engine.active_symbol)
        return JSONResponse(
            {
                "ok": False,
                "loading": True,
                "symbol": engine.active_symbol,
                "display": meta["label"] if meta else engine.active_symbol,
                "message": "Chargement de l'historique…",
            },
            status_code=503,
        )
    return JSONResponse(snap)


@app.post("/api/symbol")
async def set_symbol(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": "JSON invalide"}, status_code=400)
    symbol = str(body.get("symbol") or "").strip()
    meta = get_pair(symbol)
    if meta is None:
        return JSONResponse({"ok": False, "error": f"paire inconnue: {symbol}"}, status_code=404)
    try:
        snap = await engine.switch(symbol)
    except TimeoutError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=504)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status_code=502)
    if snap is None:
        return JSONResponse({"ok": False, "loading": True}, status_code=503)
    return JSONResponse(snap)


@app.get("/api/events")
async def events(request: Request) -> StreamingResponse:
    async def stream():
        last_sent = 0.0
        while True:
            if await request.is_disconnected():
                break
            try:
                await asyncio.wait_for(engine.wait_update(), timeout=5.0)
            except asyncio.TimeoutError:
                pass
            now = time.monotonic()
            if now - last_sent < 1.0:
                continue
            snap = await engine.snapshot()
            if snap is None:
                continue
            last_sent = now
            yield f"event: state\ndata: {json.dumps(snap, separators=(',', ':'))}\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("signal_desk.server:app", host="127.0.0.1", port=8787, log_level="info")
