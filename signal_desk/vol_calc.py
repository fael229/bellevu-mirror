"""Calculs purs de volatilité réalisée et de liquidité (paires FX).

Partagé entre le serveur local ``signal_desk`` et le Worker Cloudflare :
uniquement la bibliothèque standard, aucun accès réseau.

Définitions
-----------
* Volatilité 1 h : écart-type des rendements logarithmiques 5 min sur la
  dernière heure, annualisé par ``sqrt(365 * 24 * 12)``.
* Volatilité 24 h : même calcul sur les bougies 5 min des dernières 24 h.
* Les rendements ne sont calculés qu'entre bougies 5 min adjacentes : les
  trous (week-end, marchés fermés, paires peu liquides) sont ignorés.
* Liquidité : indice qualitatif construit à partir des parts de turnover par
  devise (BIS 2022, moyenne géométrique des deux jambes, EUR/USD = 100).
  C'est un proxy de profondeur relative, pas un volume ferme.
"""

from __future__ import annotations

import math
import statistics
import time
from datetime import datetime, timezone
from typing import Any

BAR_MS = 300_000
ANNUALIZATION = math.sqrt(365 * 24 * 12)
STALE_AFTER_MS = 20 * 60 * 1000
MAX_RETURN_GAP_MS = 30 * 60 * 1000
MIN_RETURNS_1H = 4
MIN_RETURNS_24H = 12
SPARK_POINTS = 24
EURUSD_RAW = math.sqrt(88.0 * 31.0)

# Parts approximatives du turnover FX par devise (% du total BIS 2022).
# Une paire compte deux devises ; on utilise la moyenne géométrique des deux.
CURRENCY_TURNOVER: dict[str, float] = {
    "USD": 88.0,
    "EUR": 31.0,
    "JPY": 17.0,
    "GBP": 13.0,
    "CNH": 7.0,
    "CNY": 7.0,
    "AUD": 7.0,
    "CAD": 6.0,
    "CHF": 5.0,
    "HKD": 3.0,
    "SGD": 2.0,
    "NZD": 2.0,
    "SEK": 2.0,
    "KRW": 1.9,
    "NOK": 1.8,
    "INR": 1.6,
    "MXN": 1.6,
    "TWD": 1.1,
    "ZAR": 1.1,
    "BRL": 0.9,
    "PLN": 0.8,
    "THB": 0.8,
    "DKK": 0.7,
    "TRY": 0.7,
    "CZK": 0.5,
    "HUF": 0.4,
    "ILS": 0.4,
    "IDR": 0.4,
    "PHP": 0.3,
    "COP": 0.3,
    "SAR": 0.3,
    "RUB": 0.1,
    "EGP": 0.1,
    "DZD": 0.1,
    "BDT": 0.1,
    "PKR": 0.1,
    "PEN": 0.1,
}

LIQUIDITY_LABELS = {
    4: "Très élevée",
    3: "Élevée",
    2: "Moyenne",
    1: "Faible",
}


def _num(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _iso_ms(ms: int | float | None) -> str | None:
    if ms is None:
        return None
    try:
        return (
            datetime.fromtimestamp(float(ms) / 1000.0, tz=timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z")
        )
    except (OverflowError, OSError, ValueError):
        return None


def liquidity_profile(meta: dict[str, Any]) -> dict[str, Any]:
    """Retourne label, rang (1-4) et score 0-100 de liquidité d'une paire."""
    base = CURRENCY_TURNOVER.get(str(meta.get("base") or "").upper(), 0.1)
    quote = CURRENCY_TURNOVER.get(str(meta.get("quote") or "").upper(), 0.1)
    raw = math.sqrt(max(base, 0.01) * max(quote, 0.01))
    if raw >= 25.0:
        rank = 4
    elif raw >= 10.0:
        rank = 3
    elif raw >= 3.0:
        rank = 2
    else:
        rank = 1
    score = round(min(100.0, raw / EURUSD_RAW * 100.0), 1)
    return {
        "rank": rank,
        "label": LIQUIDITY_LABELS[rank],
        "score": score,
    }


def _valid_bar(bar: Any) -> bool:
    if not isinstance(bar, dict):
        return False
    try:
        ts = int(bar["ts"])
        c = float(bar["c"])
    except (KeyError, TypeError, ValueError):
        return False
    return ts > 0 and c > 0 and math.isfinite(c)


def _realized_vol(returns: list[float], minimum: int) -> float | None:
    if len(returns) < minimum:
        return None
    sd = statistics.pstdev(returns)
    if not math.isfinite(sd):
        return None
    return round(sd * ANNUALIZATION * 100.0, 2)


def _sparkline(bars: list[dict[str, Any]]) -> list[float]:
    closes = [float(b["c"]) for b in bars]
    if len(closes) <= SPARK_POINTS:
        picked = closes
    else:
        last = len(closes) - 1
        picked = [
            closes[round(i * last / (SPARK_POINTS - 1))]
            for i in range(SPARK_POINTS)
        ]
    return [float(f"{v:.7g}") for v in picked]


def compute_volatility_row(
    meta: dict[str, Any],
    parsed: dict[str, Any],
    decimals: int,
    now_ms: int | None = None,
    updated_at: str | None = None,
) -> dict[str, Any]:
    """Construit une ligne de volatilité à partir d'un payload chart 5m/1d."""
    closed = [b for b in (parsed.get("closed") or []) if _valid_bar(b)]
    forming = parsed.get("forming")
    bars: list[dict[str, Any]] = list(closed)
    if _valid_bar(forming):
        f_ts = int(forming["ts"])
        if not bars or f_ts - int(bars[-1]["ts"]) <= 900_000:
            # Même bucket que la dernière bougie clôturée ou bucket suivant :
            # on remplace alors la dernière entrée par la bougie en formation.
            if bars and f_ts == int(bars[-1]["ts"]):
                bars[-1] = forming
            else:
                bars.append(forming)

    if not bars:
        raise ValueError("aucune bougie 5m exploitable")

    by_ts: dict[int, dict[str, Any]] = {}
    for b in bars:
        by_ts[int(b["ts"])] = b
    bars = [by_ts[k] for k in sorted(by_ts)]
    if len(bars) < 2:
        raise ValueError("historique 5m insuffisant")

    quote = parsed.get("quote") or {}
    price = _num(quote.get("last"))
    if price is None or price <= 0:
        price = float(bars[-1]["c"])
    if price <= 0:
        raise ValueError("prix invalide")

    now = int(now_ms) if now_ms is not None else int(time.time() * 1000)
    quote_ts = _num(quote.get("ts"))
    quote_ts_ms = int(quote_ts) if quote_ts and quote_ts > 0 else int(bars[-1]["ts"])
    stale = (now - quote_ts_ms) > STALE_AFTER_MS

    returns: list[tuple[int, float]] = []
    for prev, cur in zip(bars, bars[1:]):
        prev_ts = int(prev["ts"])
        cur_ts = int(cur["ts"])
        dt = cur_ts - prev_ts
        if dt != BAR_MS and not (BAR_MS < dt <= MAX_RETURN_GAP_MS):
            continue
        pc = float(prev["c"])
        cc = float(cur["c"])
        if pc <= 0 or cc <= 0:
            continue
        # Rendement ramené à un pas de 5 min quand la paire cote par
        # intervalles irréguliers (paires exotiques peu liquides).
        ret = math.log(cc / pc) * math.sqrt(BAR_MS / dt)
        if math.isfinite(ret):
            returns.append((cur_ts, ret))

    last_ts = int(bars[-1]["ts"])
    r1h = [r for ts, r in returns if ts > last_ts - 3_600_000]
    r24h = [r for ts, r in returns if ts > last_ts - 86_400_000]
    vol_1h = _realized_vol(r1h, MIN_RETURNS_1H)
    vol_24h = _realized_vol(r24h, MIN_RETURNS_24H)

    def _change_since(target_ts: int) -> float | None:
        prev_close: float | None = None
        for bar in bars:
            if int(bar["ts"]) <= target_ts:
                prev_close = float(bar["c"])
            else:
                break
        if prev_close is None or prev_close <= 0:
            return None
        return round((price / prev_close - 1.0) * 100.0, 3)

    change_5m = _change_since(last_ts - BAR_MS)
    if change_5m is None and len(bars) >= 2:
        prev_ts = int(bars[-2]["ts"])
        if last_ts - prev_ts <= 900_000:
            prev_close = float(bars[-2]["c"])
            if prev_close > 0:
                change_5m = round((price / prev_close - 1.0) * 100.0, 3)
    change_1h = _change_since(last_ts - 3_600_000)

    change_24h = _num(quote.get("change24h_pct"))
    if change_24h is not None:
        change_24h = round(change_24h, 3)

    high24 = _num(quote.get("high24h"))
    low24 = _num(quote.get("low24h"))
    if high24 is None or high24 <= 0:
        high24 = max(float(b["h"]) for b in bars if _num(b.get("h")) is not None)
    if low24 is None or low24 <= 0:
        low24 = min(float(b["l"]) for b in bars if _num(b.get("l")) is not None)
    range_24h = (
        round((high24 - low24) / price * 100.0, 3)
        if high24 and low24 and high24 >= low24
        else None
    )

    liq = liquidity_profile(meta)
    row: dict[str, Any] = {
        "symbol": meta["symbol"],
        "code": meta["code"],
        "label": meta["label"],
        "group": meta["group"],
        "source": meta.get("source") or "yahoo",
        "decimals": int(decimals),
        "price": round(price, 10),
        "change_5m_pct": change_5m,
        "change_1h_pct": change_1h,
        "change_24h_pct": change_24h,
        "vol_1h_ann_pct": vol_1h,
        "vol_24h_ann_pct": vol_24h,
        "range_24h_pct": range_24h,
        "liquidity_label": liq["label"],
        "liquidity_rank": liq["rank"],
        "liquidity_score": liq["score"],
        "status": "ready",
        "stale": bool(stale),
        "bars": len(bars),
        "last_bar_ts": _iso_ms(last_ts),
        "updated_at": updated_at or _iso_ms(now),
        "spark": _sparkline(bars),
    }
    return row
