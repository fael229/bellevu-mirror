#!/usr/bin/env python3
"""Publieur de snapshots Bellevu vers D1 (miroir Cloudflare Free).

Le Worker Cloudflare Free ne calcule rien (10 ms de CPU, 3 MiB gzip) : il lit
simplement les snapshots déjà publiés dans D1. Ce script tourne sur la machine
de l'opérateur (ou dans GitHub Actions) et pousse :

- ``app_state['screener_snapshot']``   : payload JSON complet du screener (99 marchés) ;
- ``app_state['volatility_snapshot']`` : payload JSON complet des 98 paires FX ;
- ``app_state['health_summary']``      : résumé compact pour ``/api/health`` ;
- ``analysis_cache``                   : détail complet par paire (timeframe 5m).

Stockage :

- distant : API REST D1 (``CLOUDFLARE_API_TOKEN``, ``CLOUDFLARE_ACCOUNT_ID``,
  ``CLOUDFLARE_D1_DATABASE_ID``) ;
- local (tests) : ``--d1-local <chemin.sqlite>`` écrit directement dans la D1
  locale de Wrangler (``cloudflare-free/.wrangler/state/v3/d1/.../*.sqlite``).

Exemples :

    .\\.venv\\Scripts\\python.exe cloudflare-free/publish.py --once --no-details
    .\\.venv\\Scripts\\python.exe cloudflare-free/publish.py --once --d1-local .wrangler/state/v3/d1/miniflare-D1DatabaseObject/xxx.sqlite
    .\\.venv\\Scripts\\python.exe cloudflare-free/publish.py --loop
    .\\.venv\\Scripts\\python.exe cloudflare-free/publish.py --once --details-only --symbols EURUSD=X,BTC-USDT
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signal_desk.pairs import ALL_PAIRS  # noqa: E402
from signal_desk.screener import ScreenerService  # noqa: E402
from signal_desk.volatility import VolatilityService  # noqa: E402

log = logging.getLogger("bellevu.publish")

STATE_SCREENER = "screener_snapshot"
STATE_VOLATILITY = "volatility_snapshot"
STATE_HEALTH = "health_summary"

DEFAULT_INTERVAL_S = 300.0
DEFAULT_DETAILS_INTERVAL_S = 900.0
DETAIL_CONCURRENCY = 4
D1_REST_ATTEMPTS = 4
SERVICE_NAME = "bellevu-screener-free"

SCHEMA_STATEMENTS = (
    "CREATE TABLE IF NOT EXISTS app_state ("
    "key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS analysis_cache ("
    "symbol TEXT PRIMARY KEY, payload TEXT NOT NULL, "
    "updated_at TEXT NOT NULL, expires_at INTEGER NOT NULL)",
    "CREATE INDEX IF NOT EXISTS idx_analysis_cache_expires_at "
    "ON analysis_cache (expires_at)",
)

UPSERT_STATE_SQL = (
    "INSERT INTO app_state (key, value, updated_at) VALUES (?, ?, ?) "
    "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
    "updated_at = excluded.updated_at"
)

UPSERT_ANALYSIS_SQL = (
    "INSERT INTO analysis_cache (symbol, payload, updated_at, expires_at) "
    "VALUES (?, ?, ?, ?) "
    "ON CONFLICT(symbol) DO UPDATE SET payload = excluded.payload, "
    "updated_at = excluded.updated_at, expires_at = excluded.expires_at"
)


# ---------------------------------------------------------------- utilitaires
def iso_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def dumps_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def load_dotenv() -> None:
    """Charge cloudflare-free/.env puis .env racine sans écraser l'existant."""
    candidates = [Path(__file__).resolve().parent / ".env", ROOT / ".env"]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


# ---------------------------------------------------------------- stockage D1
class LocalSqliteStore:
    """D1 locale (fichier SQLite) pour les tests sans compte Cloudflare."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    async def execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        def run() -> None:
            conn = self._connect()
            try:
                conn.execute(sql, tuple(params))
                conn.commit()
            finally:
                conn.close()

        await asyncio.to_thread(run)

    async def query(
        self, sql: str, params: Sequence[Any] = ()
    ) -> list[dict[str, Any]]:
        def run() -> list[dict[str, Any]]:
            conn = self._connect()
            try:
                cur = conn.execute(sql, tuple(params))
                return [dict(row) for row in cur.fetchall()]
            finally:
                conn.close()

        return await asyncio.to_thread(run)

    async def aclose(self) -> None:
        return None


class D1RestStore:
    """Client minimal de l'API REST D1 (une requête SQL par appel)."""

    def __init__(
        self,
        account_id: str,
        database_id: str,
        api_token: str,
        timeout: float = 30.0,
    ) -> None:
        self.url = (
            "https://api.cloudflare.com/client/v4/accounts/"
            f"{account_id}/d1/database/{database_id}/query"
        )
        self._client = httpx.AsyncClient(
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {api_token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )

    async def _run(
        self, sql: str, params: Sequence[Any]
    ) -> list[dict[str, Any]]:
        body = {"sql": sql, "params": list(params)}
        last_error: Exception | None = None
        for attempt in range(D1_REST_ATTEMPTS):
            try:
                resp = await self._client.post(self.url, json=body)
                try:
                    payload = resp.json()
                except ValueError:
                    payload = {}
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_error = RuntimeError(
                        f"D1 HTTP {resp.status_code}: "
                        f"{payload.get('errors') or resp.text[:200]}"
                    )
                    if attempt + 1 < D1_REST_ATTEMPTS:
                        await asyncio.sleep(1.0 * (2**attempt))
                        continue
                    raise last_error
                if resp.status_code >= 400 or not payload.get("success"):
                    detail = payload.get("errors") or resp.text[:300]
                    raise RuntimeError(f"D1 HTTP {resp.status_code}: {detail}")
                result = payload.get("result") or []
                if not result:
                    return []
                first = result[0] or {}
                rows = first.get("results") or []
                return rows if isinstance(rows, list) else []
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt + 1 < D1_REST_ATTEMPTS:
                    await asyncio.sleep(1.0 * (2**attempt))
                    continue
                raise RuntimeError(f"D1 réseau: {exc}") from exc
        raise RuntimeError(f"D1 échec: {last_error}")

    async def execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        await self._run(sql, params)

    async def query(
        self, sql: str, params: Sequence[Any] = ()
    ) -> list[dict[str, Any]]:
        return await self._run(sql, params)

    async def aclose(self) -> None:
        await self._client.aclose()


# ---------------------------------------------------------------- publieur
class Publisher:
    """Calcule les snapshots avec les services locaux et les pousse vers D1."""

    def __init__(
        self,
        store: Any,
        *,
        interval: float = DEFAULT_INTERVAL_S,
        details_interval: float = DEFAULT_DETAILS_INTERVAL_S,
        details_concurrency: int = DETAIL_CONCURRENCY,
    ) -> None:
        self.store = store
        self.interval = max(30.0, float(interval))
        self.details_interval = max(60.0, float(details_interval))
        self.details_concurrency = max(1, int(details_concurrency))
        self.screener = ScreenerService()
        self.volatility = VolatilityService()
        self._last_screener_meta: dict[str, Any] | None = None
        self._last_vol_meta: dict[str, Any] | None = None

    async def ensure_schema(self) -> None:
        for statement in SCHEMA_STATEMENTS:
            await self.store.execute(statement)

    async def close(self) -> None:
        await self.screener.aclose()
        await self.volatility.aclose()
        await self.store.aclose()

    # -- snapshots ---------------------------------------------------------
    async def _build_screener(self) -> tuple[dict[str, Any], int]:
        started = time.perf_counter()
        await self.screener._run()
        payload = self.screener.screener_payload()
        payload["refresh_interval_s"] = self.interval
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        return payload, elapsed_ms

    async def _build_volatility(self) -> tuple[dict[str, Any], int]:
        started = time.perf_counter()
        await self.volatility._run()
        payload = self.volatility.payload()
        payload["refresh_interval_s"] = self.interval
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        return payload, elapsed_ms

    async def publish_snapshots(self) -> dict[str, Any]:
        # Les deux scans sont indépendants (clients Yahoo/OKX séparés).
        safe_s = self._build_screener()
        safe_v = self._build_volatility()
        results = await asyncio.gather(safe_s, safe_v, return_exceptions=True)
        if isinstance(results[0], BaseException):
            raise results[0]
        if isinstance(results[1], BaseException):
            raise results[1]
        (screener_payload, s_ms) = results[0]
        (vol_payload, v_ms) = results[1]

        s_text = dumps_compact(screener_payload)
        v_text = dumps_compact(vol_payload)
        now = iso_now()
        await asyncio.gather(
            self.store.execute(
                UPSERT_STATE_SQL, (STATE_SCREENER, s_text, now)
            ),
            self.store.execute(
                UPSERT_STATE_SQL, (STATE_VOLATILITY, v_text, now)
            ),
        )

        self._last_screener_meta = {
            "count": int(screener_payload.get("count") or 0),
            "ready": int(screener_payload.get("ready") or 0),
            "errors": int(screener_payload.get("errors") or 0),
            "pending": int(screener_payload.get("pending") or 0),
            "refreshing": False,
            "updated_at": screener_payload.get("updated_at"),
            "snapshot_bytes": len(s_text.encode("utf-8")),
            "scan_ms": s_ms,
        }
        self._last_vol_meta = {
            "count": int(vol_payload.get("count") or 0),
            "ready": int(vol_payload.get("ready") or 0),
            "errors": int(vol_payload.get("errors") or 0),
            "pending": int(vol_payload.get("pending") or 0),
            "updated_at": vol_payload.get("updated_at"),
            "snapshot_bytes": len(v_text.encode("utf-8")),
            "scan_ms": v_ms,
        }
        health = await self._write_health()
        return {
            "screener": self._last_screener_meta,
            "volatility": self._last_vol_meta,
            "health": health.get("details"),
        }

    # -- santé -------------------------------------------------------------
    async def _details_stats(self) -> dict[str, Any]:
        try:
            rows = await self.store.query(
                "SELECT COUNT(*) AS n, MAX(updated_at) AS updated_at "
                "FROM analysis_cache"
            )
        except Exception as exc:  # noqa: BLE001 - le résumé reste optionnel
            log.warning("stats détails indisponibles: %s", exc)
            return {"count": 0, "updated_at": None}
        row = rows[0] if rows else {}
        try:
            count = int(row.get("n") or 0)
        except (TypeError, ValueError):
            count = 0
        updated = row.get("updated_at")
        return {
            "count": count,
            "updated_at": str(updated) if updated else None,
        }

    async def _write_health(self) -> dict[str, Any]:
        health: dict[str, Any] = {}
        try:
            rows = await self.store.query(
                "SELECT value FROM app_state WHERE key = ?", (STATE_HEALTH,)
            )
            if rows and isinstance(rows[0].get("value"), str):
                current = json.loads(rows[0]["value"])
                if isinstance(current, dict):
                    health = current
        except Exception:  # noqa: BLE001 - premier passage ou valeur illisible
            health = {}
        now = iso_now()
        health.update(
            {
                "ok": True,
                "service": SERVICE_NAME,
                "mode": "mirror",
                "published_at": now,
                "interval_s": self.interval,
                "details_interval_s": self.details_interval,
                "details": await self._details_stats(),
            }
        )
        if self._last_screener_meta is not None:
            health["screener"] = self._last_screener_meta
        if self._last_vol_meta is not None:
            health["volatility"] = self._last_vol_meta
        await self.store.execute(
            UPSERT_STATE_SQL, (STATE_HEALTH, dumps_compact(health), now)
        )
        return health

    async def refresh_health(self) -> dict[str, Any]:
        return await self._write_health()

    # -- détails -----------------------------------------------------------
    async def publish_details(
        self, symbols: Sequence[str] | None = None
    ) -> dict[str, Any]:
        metas = list(ALL_PAIRS)
        if symbols:
            wanted = {s.strip() for s in symbols if s and s.strip()}
            known = {meta["symbol"] for meta in ALL_PAIRS}
            unknown = sorted(wanted - known)
            if unknown:
                raise ValueError(f"symboles inconnus: {', '.join(unknown)}")
            metas = [meta for meta in ALL_PAIRS if meta["symbol"] in wanted]

        started = time.perf_counter()
        sem = asyncio.Semaphore(self.details_concurrency)
        expires_at = int(time.time() * 1000) + int(
            max(self.details_interval * 4.0, 3600.0) * 1000
        )
        ok = 0
        errors: list[str] = []

        async def one(meta: dict[str, Any]) -> None:
            nonlocal ok
            symbol = meta["symbol"]
            async with sem:
                try:
                    detail = await self.screener._compute_detail(meta)
                    text = dumps_compact(detail)
                    await self.store.execute(
                        UPSERT_ANALYSIS_SQL,
                        (symbol, text, iso_now(), expires_at),
                    )
                    ok += 1
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 - une paire n'arrête pas le lot
                    errors.append(f"{symbol}: {type(exc).__name__}: {exc}")
                    log.warning("détail %s échoué: %s", symbol, exc)

        try:
            await asyncio.gather(*(one(meta) for meta in metas))
        finally:
            elapsed_s = round(time.perf_counter() - started, 1)
            log.info(
                "détails: %d/%d publiés, %d erreur(s) en %.1f s",
                ok,
                len(metas),
                len(errors),
                elapsed_s,
            )
        return {
            "requested": len(metas),
            "ok": ok,
            "errors": len(errors),
            "first_errors": errors[:5],
            "elapsed_s": elapsed_s,
        }


# ---------------------------------------------------------------- boucles
async def snapshot_loop(
    publisher: Publisher,
    stop: asyncio.Event,
    first_done: asyncio.Event,
) -> None:
    next_at = time.monotonic()
    try:
        while not stop.is_set():
            delay = next_at - time.monotonic()
            if delay > 0:
                try:
                    await asyncio.wait_for(stop.wait(), timeout=delay)
                except asyncio.TimeoutError:
                    pass
                if stop.is_set():
                    break
            started_at = time.monotonic()
            try:
                result = await publisher.publish_snapshots()
                s = result["screener"]
                v = result["volatility"]
                log.info(
                    "snapshots publiés: screener %d/%d (%d o, %.1f s) · "
                    "volatilité %d/%d (%d o, %.1f s)",
                    s["ready"],
                    s["count"],
                    s["snapshot_bytes"],
                    s["scan_ms"] / 1000.0,
                    v["ready"],
                    v["count"],
                    v["snapshot_bytes"],
                    v["scan_ms"] / 1000.0,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("cycle snapshots échoué")
            finally:
                first_done.set()
            next_at = started_at + publisher.interval
            if next_at <= time.monotonic():
                next_at = time.monotonic() + 1.0
        log.info("boucle snapshots arrêtée")
    finally:
        first_done.set()


async def details_loop(
    publisher: Publisher,
    stop: asyncio.Event,
    first_done: asyncio.Event,
    symbols: Sequence[str] | None,
) -> None:
    try:
        await first_done.wait()
    except asyncio.CancelledError:
        raise
    next_at = time.monotonic()
    while not stop.is_set():
        delay = next_at - time.monotonic()
        if delay > 0:
            try:
                await asyncio.wait_for(stop.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass
            if stop.is_set():
                break
        started_at = time.monotonic()
        try:
            await publisher.publish_details(symbols)
            await publisher.refresh_health()
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("cycle détails échoué")
        next_at = max(started_at + publisher.details_interval, time.monotonic() + 30.0)
    log.info("boucle détails arrêtée")


async def run_loop(
    publisher: Publisher,
    *,
    details_enabled: bool,
    symbols: Sequence[str] | None,
) -> None:
    stop = asyncio.Event()
    first_done = asyncio.Event()
    tasks = [asyncio.create_task(snapshot_loop(publisher, stop, first_done))]
    if details_enabled:
        tasks.append(
            asyncio.create_task(
                details_loop(publisher, stop, first_done, symbols)
            )
        )
    try:
        await asyncio.gather(*tasks)
    finally:
        stop.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


# ---------------------------------------------------------------- CLI
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Publie les snapshots Bellevu (screener, volatilité, détails) "
            "dans D1 pour le Worker Cloudflare Free."
        )
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--once",
        action="store_true",
        help="un seul cycle puis sortie (comportement par défaut)",
    )
    mode.add_argument(
        "--loop",
        action="store_true",
        help="boucle continue (snapshots + détails en tâche de fond)",
    )
    parser.add_argument(
        "--details-only",
        action="store_true",
        help="avec --once : ne publie que les détails (analysis_cache)",
    )
    parser.add_argument(
        "--no-details",
        action="store_true",
        help="ne pas calculer/publier les détails par paire",
    )
    parser.add_argument(
        "--symbols",
        default="",
        help="détails limités à ces symboles (séparés par des virgules)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_INTERVAL_S,
        help="intervalle des snapshots en secondes (défaut 300)",
    )
    parser.add_argument(
        "--details-interval",
        type=float,
        default=DEFAULT_DETAILS_INTERVAL_S,
        help="intervalle des détails en secondes (défaut 900)",
    )
    parser.add_argument(
        "--details-concurrency",
        type=int,
        default=DETAIL_CONCURRENCY,
        help="paires traitées en parallèle pour les détails (défaut 4)",
    )
    parser.add_argument(
        "--d1-local",
        default="",
        help="chemin d'un fichier SQLite D1 local (tests, sans token)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="imprime le résultat de --once en JSON compact",
    )
    return parser.parse_args(argv)


def build_store(args: argparse.Namespace) -> tuple[Any, str]:
    if args.d1_local:
        path = Path(args.d1_local).expanduser().resolve()
        return LocalSqliteStore(path), f"sqlite:{path}"
    token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    account = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    database = (
        os.environ.get("CLOUDFLARE_D1_DATABASE_ID")
        or os.environ.get("CLOUDFLARE_DATABASE_ID")
        or ""
    ).strip()
    missing = [
        name
        for name, value in (
            ("CLOUDFLARE_API_TOKEN", token),
            ("CLOUDFLARE_ACCOUNT_ID", account),
            ("CLOUDFLARE_D1_DATABASE_ID", database),
        )
        if not value
    ]
    if missing:
        raise SystemExit(
            "Variables manquantes: "
            + ", ".join(missing)
            + " (ou passer --d1-local <fichier.sqlite>)"
        )
    return (
        D1RestStore(account, database, token),
        f"d1-rest (compte {account}, base {database})",
    )


def parse_symbols(raw: str) -> list[str] | None:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return items or None


async def run_once(
    publisher: Publisher,
    *,
    details_enabled: bool,
    details_only: bool,
    symbols: Sequence[str] | None,
) -> dict[str, Any]:
    result: dict[str, Any] = {"mode": "once"}
    if not details_only:
        snap = await publisher.publish_snapshots()
        result["snapshots"] = snap
    if details_enabled or details_only:
        result["details"] = await publisher.publish_details(symbols)
        result["health_details"] = (await publisher.refresh_health()).get("details")
    return result


async def amain(args: argparse.Namespace) -> int:
    load_dotenv()
    store, target = build_store(args)
    symbols = parse_symbols(args.symbols)
    publisher = Publisher(
        store,
        interval=args.interval,
        details_interval=args.details_interval,
        details_concurrency=args.details_concurrency,
    )
    log.info("cible D1: %s", target)
    try:
        await publisher.ensure_schema()
        if args.loop:
            if args.details_only:
                raise SystemExit("--details-only n'est pas compatible avec --loop")
            log.info(
                "boucle démarrée: snapshots toutes les %.0f s, détails toutes les %.0f s%s",
                publisher.interval,
                publisher.details_interval,
                " (désactivés)" if args.no_details else "",
            )
            await run_loop(
                publisher,
                details_enabled=not args.no_details,
                symbols=symbols,
            )
            return 0
        result = await run_once(
            publisher,
            details_enabled=not args.no_details,
            details_only=args.details_only,
            symbols=symbols,
        )
        if args.json:
            print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
        else:
            snap = result.get("snapshots")
            if snap:
                s = snap["screener"]
                v = snap["volatility"]
                print(
                    f"screener: {s['ready']}/{s['count']} prêtes, "
                    f"{s['errors']} erreur(s), {s['snapshot_bytes']} o, "
                    f"{s['scan_ms'] / 1000.0:.1f} s"
                )
                print(
                    f"volatilité: {v['ready']}/{v['count']} prêtes, "
                    f"{v['errors']} erreur(s), {v['snapshot_bytes']} o, "
                    f"{v['scan_ms'] / 1000.0:.1f} s"
                )
            det = result.get("details")
            if det:
                print(
                    f"détails: {det['ok']}/{det['requested']} publiés, "
                    f"{det['errors']} erreur(s), {det['elapsed_s']} s"
                )
            health = result.get("health_details")
            if health:
                print(
                    f"analysis_cache: {health.get('count')} ligne(s), "
                    f"maj {health.get('updated_at')}"
                )
            print("terminé.")
        return 0
    finally:
        await publisher.close()


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = parse_args(argv)
    try:
        return asyncio.run(amain(args))
    except KeyboardInterrupt:
        log.info("interrompu par l'opérateur")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
