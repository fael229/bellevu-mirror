"""Analyse technique multi-méthodes et multi-timeframes (moteur pur, sans LLM).

Chaque timeframe est lu par 8 méthodes indépendantes, uniquement à partir des
prix OHLC :
  - Moyennes mobiles (EMA 20 / 50 / 200)
  - RSI 14 (surachat / survente / momentum)
  - MACD 12 / 26 / 9
  - Bandes de Bollinger 20 / 2
  - Structure de marché (sommets / creux, HH-HL / LH-LL, cassures)
  - ICT (FVG, balayage de liquidité, OTE, order block)
  - Points pivots classiques (veille)
  - Cassure Donchian 20 bougies

Les signaux (-1 / 0 / +1), pondérés par leur force, sont agrégés par timeframe
puis entre timeframes (1D = 4H = 1.0, 1H = 0.8, 15m = 0.5, 5m = 0.35) pour
produire une confiance multi-timeframe, un plan d'action chiffré et des
scénarios alternatifs.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np

TF_ORDER = ["1D", "4H", "1H", "15m", "5m"]
TF_LABELS = {
    "1D": "1 jour",
    "4H": "4 heures",
    "1H": "1 heure",
    "15m": "15 minutes",
    "5m": "5 minutes",
}
TF_MINUTES = {"1D": 1440, "4H": 240, "1H": 60, "15m": 15, "5m": 5}
TF_WEIGHTS = {"1D": 1.0, "4H": 1.0, "1H": 0.8, "15m": 0.5, "5m": 0.35}

METHOD_WEIGHTS = {
    "moving_averages": 1.0,
    "rsi": 0.7,
    "macd": 0.8,
    "bollinger": 0.6,
    "structure": 1.2,
    "ict": 0.8,
    "pivots": 0.7,
    "breakout": 0.8,
}

METHOD_ORDER = [
    ("moving_averages", "Moyennes mobiles", "EMA 20 / 50 / 200"),
    ("rsi", "RSI", "RSI 14 · surachat / survente / momentum"),
    ("macd", "MACD", "12 / 26 / 9"),
    ("bollinger", "Bandes de Bollinger", "20 périodes · 2 écarts-types"),
    ("structure", "Structure de marché", "Sommets / creux · HH-HL / LH-LL"),
    ("ict", "ICT", "FVG · liquidité (sweep) · OTE · order block"),
    ("pivots", "Points pivots", "P · R1/R2 · S1/S2 (veille)"),
    ("breakout", "Cassure Donchian", "Plus haut / plus bas 20 bougies"),
]


# ------------------------------------------------------------------ helpers
def _iso(ms: int | float | None) -> str | None:
    if ms is None:
        return None
    return (
        datetime.fromtimestamp(float(ms) / 1000.0, tz=timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _p(x: float, dec: int) -> str:
    try:
        return f"{float(x):.{int(dec)}f}"
    except (TypeError, ValueError):
        return "—"


def _f(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if v != v or v in (float("inf"), float("-inf")):
        return None
    return v


def resample_bars(bars: list[dict[str, Any]], tf_minutes: int) -> list[dict[str, Any]]:
    """Agrège des bougies OHLCV fermées vers un timeframe supérieur (UTC)."""
    if not bars or tf_minutes <= 0:
        return []
    tf_ms = tf_minutes * 60_000
    out: list[dict[str, Any]] = []
    cur_bucket: int | None = None
    o = h = l = c = 0.0
    v = 0.0
    cnt = 0
    for b in bars:
        try:
            ts = int(b["ts"])
            bo = float(b["o"])
            bh = float(b["h"])
            bl = float(b["l"])
            bc = float(b["c"])
        except (KeyError, TypeError, ValueError):
            continue
        bucket = (ts // tf_ms) * tf_ms
        if bucket != cur_bucket:
            if cur_bucket is not None and cnt > 0:
                out.append({"ts": cur_bucket, "o": o, "h": h, "l": l, "c": c, "v": v})
            cur_bucket = bucket
            o, h, l, c = bo, bh, bl, bc
            v = float(b.get("v") or 0.0)
            cnt = 1
        else:
            if bh > h:
                h = bh
            if bl < l:
                l = bl
            c = bc
            v += float(b.get("v") or 0.0)
            cnt += 1
    if cur_bucket is not None and cnt > 0:
        out.append({"ts": cur_bucket, "o": o, "h": h, "l": l, "c": c, "v": v})
    return out


def _arrays(bars: list[dict[str, Any]]):
    n = len(bars)
    O = np.empty(n)
    H = np.empty(n)
    L = np.empty(n)
    C = np.empty(n)
    V = np.empty(n)
    ts = np.empty(n, dtype=np.int64)
    for i, b in enumerate(bars):
        O[i] = float(b["o"])
        H[i] = float(b["h"])
        L[i] = float(b["l"])
        C[i] = float(b["c"])
        V[i] = float(b.get("v") or 0.0)
        ts[i] = int(b["ts"])
    return O, H, L, C, V, ts


def _ema(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return x
    alpha = 2.0 / (n + 1.0)
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1.0 - alpha) * out[i - 1]
    return out


def _rsi_last(x: np.ndarray, n: int = 14) -> float | None:
    x = np.asarray(x, dtype=float)
    if len(x) <= n:
        return None
    diff = np.diff(x)
    gain = np.where(diff > 0, diff, 0.0)
    loss = np.where(diff < 0, -diff, 0.0)
    ag = float(gain[:n].mean())
    al = float(loss[:n].mean())
    for i in range(n, len(diff)):
        ag = (ag * (n - 1) + gain[i]) / n
        al = (al * (n - 1) + loss[i]) / n
    if al == 0:
        return 100.0 if ag > 0 else 50.0
    rs = ag / al
    return 100.0 - 100.0 / (1.0 + rs)


def _atr_last(H: np.ndarray, L: np.ndarray, C: np.ndarray, n: int = 14) -> float | None:
    if len(C) < n + 1:
        return None
    tr = np.maximum(
        H[1:] - L[1:],
        np.maximum(np.abs(H[1:] - C[:-1]), np.abs(L[1:] - C[:-1])),
    )
    if len(tr) < n:
        return None
    atr = float(tr[:n].mean())
    for i in range(n, len(tr)):
        atr = (atr * (n - 1) + tr[i]) / n
    return atr


def _swings(H: np.ndarray, L: np.ndarray, k: int = 2):
    """Sommets / creux fractals (k bougies de chaque côté)."""
    n = len(H)
    highs: list[tuple[int, float]] = []
    lows: list[tuple[int, float]] = []
    for i in range(k, n - k):
        h = float(H[i])
        l = float(L[i])
        if h >= float(H[i - k:i].max()) and h > float(H[i + 1:i + k + 1].max()):
            highs.append((i, h))
        if l <= float(L[i - k:i].min()) and l < float(L[i + 1:i + k + 1].min()):
            lows.append((i, l))
    return highs, lows


def _sig_label(sig: int, strength: float) -> str:
    if sig > 0:
        return "Achat" if strength >= 0.5 else "Achat faible"
    if sig < 0:
        return "Vente" if strength >= 0.5 else "Vente faible"
    return "Neutre"


def _result(
    mid: str,
    name: str,
    tag: str,
    sig: int,
    strength: float,
    details: list[str],
    *,
    available: bool = True,
    levels: dict[str, float] | None = None,
    zones: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    sig = int(max(-1, min(1, sig)))
    strength = float(max(0.0, min(1.0, strength))) if sig != 0 else 0.0
    return {
        "id": mid,
        "name": name,
        "tag": tag,
        "signal": sig,
        "label": _sig_label(sig, strength) if available else "—",
        "strength": round(strength, 3),
        "available": bool(available),
        "details": details,
        "levels": levels or {},
        "zones": zones or [],
    }


def _unavailable(mid: str, name: str, tag: str, why: str = "Historique insuffisant") -> dict[str, Any]:
    return _result(mid, name, tag, 0, 0.0, [why], available=False)


# ------------------------------------------------------------------ methods
def m_moving_averages(d: dict[str, np.ndarray], dec: int, ctx: dict[str, Any]) -> dict[str, Any]:
    mid, name, tag = "moving_averages", "Moyennes mobiles", "EMA 20 / 50 / 200"
    C = d["c"]
    n = len(C)
    if n < 25:
        return _unavailable(mid, name, tag)
    close = float(C[-1])
    periods = [20]
    if n >= 60:
        periods.append(50)
    if n >= 210:
        periods.append(200)
    emas = {p: _ema(C, p) for p in periods}
    vals = [float(emas[p][-1]) for p in periods]
    slope = float(emas[20][-1] - emas[20][-6]) if n > 26 else 0.0
    base = float(emas[20][-6]) if n > 26 else 0.0
    slope_pct = (slope / base * 100.0) if base else 0.0
    above = [close > v for v in vals]
    stack_up = all(above) and all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1))
    stack_dn = (not any(above)) and all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))
    if stack_up:
        sig, st = 1, 0.85
        state = "Empilement haussier : prix au-dessus de toutes les EMA, EMA courtes au-dessus des longues"
    elif stack_dn:
        sig, st = -1, 0.85
        state = "Empilement baissier : prix sous toutes les EMA, EMA courtes sous les longues"
    elif close > vals[0] and slope > 0:
        sig, st = 1, 0.4
        state = "Prix au-dessus d'EMA20 avec pente positive (tendance courte haussière)"
    elif close < vals[0] and slope < 0:
        sig, st = -1, 0.4
        state = "Prix sous EMA20 avec pente négative (tendance courte baissière)"
    else:
        sig, st = 0, 0.0
        state = "EMA entremêlées — pas de tendance directionnelle nette"
    details = [
        "Prix " + _p(close, dec) + " · " + " · ".join(f"EMA{p} {_p(v, dec)}" for p, v in zip(periods, vals)),
        f"Pente EMA20 (5 bougies) {slope_pct:+.2f}%",
        state,
    ]
    levels = {f"ema{p}": v for p, v in zip(periods, vals)}
    return _result(mid, name, tag, sig, st, details, levels=levels)


def m_rsi(d: dict[str, np.ndarray], dec: int, ctx: dict[str, Any]) -> dict[str, Any]:
    mid, name, tag = "rsi", "RSI", "RSI 14 · surachat / survente / momentum"
    C = d["c"]
    if len(C) < 16:
        return _unavailable(mid, name, tag)
    r = _rsi_last(C, 14)
    if r is None:
        return _unavailable(mid, name, tag)
    r_prev = _rsi_last(C[:-1], 14)
    if r >= 70:
        sig, st, zone = -1, 0.8, "Surachat (≥ 70) — risque de repli"
    elif r <= 30:
        sig, st, zone = 1, 0.8, "Survente (≤ 30) — rebond potentiel"
    elif r > 55:
        sig, st, zone = 1, 0.4, "Momentum haussier (55–70)"
    elif r < 45:
        sig, st, zone = -1, 0.4, "Momentum baissier (30–45)"
    else:
        sig, st, zone = 0, 0.0, "Zone neutre (45–55)"
    delta = (r - r_prev) if r_prev is not None else 0.0
    details = [
        f"RSI14 = {r:.1f} ({delta:+.1f} sur la dernière bougie)",
        zone,
    ]
    return _result(mid, name, tag, sig, st, details)


def m_macd(d: dict[str, np.ndarray], dec: int, ctx: dict[str, Any]) -> dict[str, Any]:
    mid, name, tag = "macd", "MACD", "12 / 26 / 9"
    C = d["c"]
    if len(C) < 36:
        return _unavailable(mid, name, tag)
    line = _ema(C, 12) - _ema(C, 26)
    sigl = _ema(line, 9)
    hist = line - sigl
    l0 = float(line[-1])
    s0 = float(sigl[-1])
    h0 = float(hist[-1])
    h1 = float(hist[-2])
    up = h0 > h1
    if l0 > s0 and up:
        sig, st = 1, 0.7
        state = "MACD au-dessus de sa ligne de signal, histogramme croissant"
    elif l0 < s0 and not up:
        sig, st = -1, 0.7
        state = "MACD sous sa ligne de signal, histogramme décroissant"
    elif l0 > s0:
        sig, st = 1, 0.4
        state = "MACD au-dessus de sa ligne de signal, mais histogramme en repli"
    elif l0 < s0:
        sig, st = -1, 0.4
        state = "MACD sous sa ligne de signal, mais histogramme en reprise"
    else:
        sig, st = 0, 0.0
        state = "MACD sur sa ligne de signal"
    w = dec + 2
    details = [
        f"MACD {l0:+.{w}f} · signal {s0:+.{w}f} · histogramme {h0:+.{w}f} ({'en hausse' if up else 'en baisse'})",
        state,
    ]
    return _result(mid, name, tag, sig, st, details)


def m_bollinger(d: dict[str, np.ndarray], dec: int, ctx: dict[str, Any]) -> dict[str, Any]:
    mid, name, tag = "bollinger", "Bandes de Bollinger", "20 périodes · 2 écarts-types"
    C = d["c"]
    if len(C) < 21:
        return _unavailable(mid, name, tag)
    win = C[-20:]
    center = float(win.mean())
    sd = float(win.std())
    up = center + 2.0 * sd
    lo = center - 2.0 * sd
    close = float(C[-1])
    if up <= lo:
        return _unavailable(mid, name, tag, "Bandes dégénérées")
    pctb = (close - lo) / (up - lo)
    width_pct = (up - lo) / center * 100.0 if center else 0.0
    if pctb >= 0.98:
        sig, st, state = -1, 0.75, "Clôture sur la bande supérieure (excès haussier)"
    elif pctb <= 0.02:
        sig, st, state = 1, 0.75, "Clôture sur la bande inférieure (excès baissier)"
    elif pctb > 0.5:
        sig, st, state = 1, 0.3, "Prix au-dessus de la médiane (biais haussier)"
    elif pctb < 0.5:
        sig, st, state = -1, 0.3, "Prix sous la médiane (biais baissier)"
    else:
        sig, st, state = 0, 0.0, "Prix sur la médiane"
    details = [
        f"Bande sup {_p(up, dec)} · médiane {_p(center, dec)} · inf {_p(lo, dec)}",
        f"%B {pctb * 100:.0f}% · largeur {width_pct:.2f}%",
        state,
    ]
    return _result(
        mid, name, tag, sig, st, details,
        levels={"bb_upper": up, "bb_mid": center, "bb_lower": lo},
    )


def m_structure(d: dict[str, np.ndarray], dec: int, ctx: dict[str, Any]) -> dict[str, Any]:
    mid, name, tag = "structure", "Structure de marché", "Sommets / creux · HH-HL / LH-LL"
    H, L, C = d["h"], d["l"], d["c"]
    n = len(C)
    if n < 30:
        return _unavailable(mid, name, tag)
    m = min(n, 400)
    off = n - m
    hs, ls = _swings(H[off:], L[off:], k=2)
    if len(hs) < 2 or len(ls) < 2:
        return _unavailable(mid, name, tag, "Pas assez de sommets/creux identifiés")
    highs = [v for _, v in hs[-3:]]
    lows = [v for _, v in ls[-3:]]
    last_sh = float(hs[-1][1])
    last_sl = float(ls[-1][1])
    close = float(C[-1])
    hh = highs[-1] > highs[-2]
    hl = lows[-1] > lows[-2]
    lh = highs[-1] < highs[-2]
    ll = lows[-1] < lows[-2]
    if hh and hl:
        sig, st = 1, 0.8
        state = "Structure haussière (sommets et creux ascendants HH/HL)"
    elif lh and ll:
        sig, st = -1, 0.8
        state = "Structure baissière (sommets et creux descendants LH/LL)"
    elif close > last_sh:
        sig, st = 1, 0.65
        state = "Cassure haussière du dernier sommet confirmé"
    elif close < last_sl:
        sig, st = -1, 0.65
        state = "Cassure baissière du dernier creux confirmé"
    else:
        sig, st = 0, 0.0
        state = "Range — pas de structure directionnelle claire"
    details = [
        "Sommets : " + " → ".join(_p(v, dec) for v in highs),
        "Creux : " + " → ".join(_p(v, dec) for v in lows),
        f"Dernier sommet {_p(last_sh, dec)} · dernier creux {_p(last_sl, dec)}",
        state,
    ]
    return _result(mid, name, tag, sig, st, details,
                   levels={"resistance": last_sh, "support": last_sl})


def m_ict(d: dict[str, np.ndarray], dec: int, ctx: dict[str, Any]) -> dict[str, Any]:
    mid, name, tag = "ict", "ICT", "FVG · liquidité (sweep) · OTE · order block"
    O, H, L, C = d["o"], d["h"], d["l"], d["c"]
    n = len(C)
    if n < 40:
        return _unavailable(mid, name, tag)
    m = min(n, 400)
    off = n - m
    O2, H2, L2, C2 = O[off:], H[off:], L[off:], C[off:]
    close = float(C2[-1])
    votes = 0.0
    details: list[str] = []
    zones: list[dict[str, Any]] = []

    # --- Fair Value Gaps (3 bougies) sur les 150 dernières
    start = max(2, m - 150)
    last_bull: tuple[int, float, float] | None = None
    last_bear: tuple[int, float, float] | None = None
    for i in range(start, m):
        if L2[i] > H2[i - 2]:
            last_bull = (i, float(H2[i - 2]), float(L2[i]))
        if H2[i] < L2[i - 2]:
            last_bear = (i, float(H2[i]), float(L2[i - 2]))

    if last_bull is not None:
        i, lo, hi = last_bull
        later_low = float(L2[i + 1:].min()) if i + 1 < m else hi
        if close < lo:
            details.append(f"FVG haussier {_p(lo, dec)}–{_p(hi, dec)} invalidé (clôture sous la zone)")
        elif lo <= close <= hi:
            votes += 1.2
            details.append(f"Prix dans un FVG haussier {_p(lo, dec)}–{_p(hi, dec)} — zone d'achat potentielle")
            zones.append({"kind": "FVG haussier", "low": lo, "high": hi, "why": "prix dans la zone"})
        elif later_low > lo:
            votes += 0.5
            why = "non comblé" if later_low > hi else "partiellement comblé"
            details.append(f"FVG haussier {_p(lo, dec)}–{_p(hi, dec)} ({why}) sous le prix — support")
            zones.append({"kind": "FVG haussier", "low": lo, "high": hi, "why": why})

    if last_bear is not None:
        i, lo, hi = last_bear
        later_high = float(H2[i + 1:].max()) if i + 1 < m else lo
        if close > hi:
            details.append(f"FVG baissier {_p(lo, dec)}–{_p(hi, dec)} invalidé (clôture au-dessus)")
        elif lo <= close <= hi:
            votes -= 1.2
            details.append(f"Prix dans un FVG baissier {_p(lo, dec)}–{_p(hi, dec)} — zone de vente potentielle")
            zones.append({"kind": "FVG baissier", "low": lo, "high": hi, "why": "prix dans la zone"})
        elif later_high < hi:
            votes -= 0.5
            why = "non comblé" if later_high < lo else "partiellement comblé"
            details.append(f"FVG baissier {_p(lo, dec)}–{_p(hi, dec)} ({why}) au-dessus du prix — résistance")
            zones.append({"kind": "FVG baissier", "low": lo, "high": hi, "why": why})

    # --- Balayages de liquidité (20 dernières bougies max)
    hi_sweep: tuple[float, float] | None = None
    lo_sweep: tuple[float, float] | None = None
    for i in range(max(20, m - 24), m):
        prior_h = float(H2[i - 20:i].max())
        prior_l = float(L2[i - 20:i].min())
        if H2[i] > prior_h and C2[i] < prior_h:
            hi_sweep = (prior_h, float(H2[i]))
        if L2[i] < prior_l and C2[i] > prior_l:
            lo_sweep = (prior_l, float(L2[i]))
    if lo_sweep is not None:
        votes += 0.9
        details.append(
            f"Balayage des plus bas {_p(lo_sweep[0], dec)} (mèche jusqu'à {_p(lo_sweep[1], dec)}) "
            "puis clôture au-dessus — liquidité prise côté vendeurs"
        )
    if hi_sweep is not None:
        votes -= 0.9
        details.append(
            f"Balayage des plus hauts {_p(hi_sweep[0], dec)} (mèche jusqu'à {_p(hi_sweep[1], dec)}) "
            "puis clôture en dessous — liquidité prise côté acheteurs"
        )

    # --- OTE (retracement 62–79 % de la dernière jambe) + order block
    hs, ls = _swings(H2, L2, k=3)
    if hs and ls:
        last_h = hs[-1]
        last_l = ls[-1]
        hi = float(last_h[1])
        lo = float(last_l[1])
        if hi > lo:
            rng = hi - lo
            if last_h[0] > last_l[0]:
                retr = (hi - close) / rng
                if 0.62 <= retr <= 0.79:
                    votes += 0.9
                    zlo = hi - 0.79 * rng
                    zhi = hi - 0.62 * rng
                    details.append(
                        f"Prix en zone OTE 62–79 % de la jambe haussière {_p(lo, dec)} → {_p(hi, dec)} "
                        f"(retracement {retr * 100:.0f} %)"
                    )
                    zones.append({"kind": "OTE haussière", "low": zlo, "high": zhi,
                                  "why": f"retracement {retr * 100:.0f} %"})
                # order block haussier : dernière bougie baissière avant le sommet
                ob_idx = None
                for i in range(last_h[0] - 1, last_l[0], -1):
                    if C2[i] < O2[i]:
                        ob_idx = i
                        break
                if ob_idx is not None:
                    ob_lo = float(L2[ob_idx])
                    ob_hi = float(max(O2[ob_idx], C2[ob_idx]))
                    if ob_lo <= close <= ob_hi:
                        votes += 0.7
                        details.append(f"Prix dans l'order block haussier {_p(ob_lo, dec)}–{_p(ob_hi, dec)}")
                        zones.append({"kind": "Order block haussier", "low": ob_lo, "high": ob_hi,
                                      "why": "prix dans la zone"})
            else:
                retr = (close - lo) / rng
                if 0.62 <= retr <= 0.79:
                    votes -= 0.9
                    zlo = lo + 0.62 * rng
                    zhi = lo + 0.79 * rng
                    details.append(
                        f"Prix en zone OTE 62–79 % de la jambe baissière {_p(hi, dec)} → {_p(lo, dec)} "
                        f"(retracement {retr * 100:.0f} %)"
                    )
                    zones.append({"kind": "OTE baissière", "low": zlo, "high": zhi,
                                  "why": f"retracement {retr * 100:.0f} %"})
                ob_idx = None
                for i in range(last_l[0] - 1, last_h[0], -1):
                    if C2[i] > O2[i]:
                        ob_idx = i
                        break
                if ob_idx is not None:
                    ob_lo = float(min(O2[ob_idx], C2[ob_idx]))
                    ob_hi = float(H2[ob_idx])
                    if ob_lo <= close <= ob_hi:
                        votes -= 0.7
                        details.append(f"Prix dans l'order block baissier {_p(ob_lo, dec)}–{_p(ob_hi, dec)}")
                        zones.append({"kind": "Order block baissier", "low": ob_lo, "high": ob_hi,
                                      "why": "prix dans la zone"})

    if not details:
        details.append("Aucun setup ICT actif (pas de FVG non comblé, sweep ni OTE récents)")
    if votes >= 0.4:
        sig = 1
    elif votes <= -0.4:
        sig = -1
    else:
        sig = 0
    strength = min(0.9, abs(votes) / 2.0) if sig != 0 else 0.0
    return _result(mid, name, tag, sig, strength, details, zones=zones)


def m_pivots(d: dict[str, np.ndarray], dec: int, ctx: dict[str, Any]) -> dict[str, Any]:
    mid, name, tag = "pivots", "Points pivots", "P · R1/R2 · S1/S2 (veille)"
    C = d["c"]
    if len(C) < 5:
        return _unavailable(mid, name, tag)
    pdh = _f(ctx.get("pdh"))
    pdl = _f(ctx.get("pdl"))
    pdc = _f(ctx.get("pdc"))
    if not (pdh and pdl and pdc) or pdh <= pdl:
        return _unavailable(mid, name, tag, "Données de la veille indisponibles")
    P = (pdh + pdl + pdc) / 3.0
    r1 = 2.0 * P - pdl
    s1 = 2.0 * P - pdh
    r2 = P + (pdh - pdl)
    s2 = P - (pdh - pdl)
    close = float(C[-1])
    atr = _atr_last(d["h"], d["l"], C, 14) or 0.0
    tol = 0.15 * atr if atr > 0 else 0.0
    if abs(close - P) <= tol:
        sig, st, state = 0, 0.0, "Prix sur le pivot central — indécis"
    elif close > P:
        sig, st, state = 1, 0.55, f"Prix au-dessus du pivot central ({(close / P - 1) * 100:+.2f} %)"
    else:
        sig, st, state = -1, 0.55, f"Prix sous le pivot central ({(close / P - 1) * 100:+.2f} %)"
    details = [
        f"Veille H {_p(pdh, dec)} · L {_p(pdl, dec)} · C {_p(pdc, dec)}",
        f"Pivot P {_p(P, dec)} · R1 {_p(r1, dec)} · R2 {_p(r2, dec)} · S1 {_p(s1, dec)} · S2 {_p(s2, dec)}",
        state,
    ]
    return _result(
        mid, name, tag, sig, st, details,
        levels={"pivot": P, "r1": r1, "r2": r2, "s1": s1, "s2": s2},
    )


def m_breakout(d: dict[str, np.ndarray], dec: int, ctx: dict[str, Any]) -> dict[str, Any]:
    mid, name, tag = "breakout", "Cassure Donchian", "Plus haut / plus bas 20 bougies"
    H, L, C = d["h"], d["l"], d["c"]
    if len(C) < 22:
        return _unavailable(mid, name, tag)
    hh = float(H[-21:-1].max())
    ll = float(L[-21:-1].min())
    close = float(C[-1])
    if hh <= ll:
        return _unavailable(mid, name, tag, "Canal dégénéré")
    if close > hh:
        sig, st = 1, 0.7
        state = f"Cassure au-dessus du plus haut 20 bougies ({_p(hh, dec)})"
    elif close < ll:
        sig, st = -1, 0.7
        state = f"Cassure sous le plus bas 20 bougies ({_p(ll, dec)})"
    else:
        sig, st = 0, 0.0
        state = "Prix dans le canal 20 bougies — pas de cassure"
    pos = (close - ll) / (hh - ll) * 100.0
    details = [
        f"Canal 20 bougies {_p(ll, dec)} – {_p(hh, dec)} · position {pos:.0f} %",
        state,
    ]
    return _result(mid, name, tag, sig, st, details,
                   levels={"resistance": hh, "support": ll})


METHOD_FUNCS = {
    "moving_averages": m_moving_averages,
    "rsi": m_rsi,
    "macd": m_macd,
    "bollinger": m_bollinger,
    "structure": m_structure,
    "ict": m_ict,
    "pivots": m_pivots,
    "breakout": m_breakout,
}


# ------------------------------------------------------------------ timeframe
def analyze_timeframe(
    bars: list[dict[str, Any]],
    tf_key: str,
    decimals: int,
    ctx: dict[str, Any],
) -> dict[str, Any]:
    base = {
        "tf": tf_key,
        "label": TF_LABELS.get(tf_key, tf_key),
        "bars": len(bars) if bars else 0,
        "ok": False,
        "close": None,
        "last_ts": None,
        "atr": None,
        "methods": [],
        "score": 0.0,
        "confidence": 0,
        "bias": "ATTENDRE",
        "direction": "Neutre",
        "counts": {"bull": 0, "bear": 0, "neutral": 0},
        "note": "Historique insuffisant",
    }
    if not bars or len(bars) < 21:
        return base
    O, H, L, C, V, ts = _arrays(bars)
    d = {"o": O, "h": H, "l": L, "c": C, "v": V, "ts": ts}
    methods: list[dict[str, Any]] = []
    num = 0.0
    den = 0.0
    bull = bear = neutral = 0
    for mid, name, tag in METHOD_ORDER:
        fn = METHOD_FUNCS[mid]
        try:
            res = fn(d, decimals, ctx)
        except Exception as exc:  # noqa: BLE001 - une méthode ne tue pas le scan
            res = _unavailable(mid, name, tag, f"Erreur de calcul ({type(exc).__name__})")
        methods.append(res)
        if res.get("available"):
            w = METHOD_WEIGHTS[mid]
            num += res["signal"] * res["strength"] * w
            den += w
            if res["signal"] > 0:
                bull += 1
            elif res["signal"] < 0:
                bear += 1
            else:
                neutral += 1
    score = (num / den) if den > 0 else 0.0
    score = max(-1.0, min(1.0, score))
    conf = int(round(100.0 * min(1.0, abs(score) / 0.8))) if den > 0 else 0
    if den == 0:
        bias, direction = "ATTENDRE", "Neutre"
    elif score >= 0.15:
        bias, direction = "ACHAT", "Haussier"
    elif score <= -0.15:
        bias, direction = "VENTE", "Baissier"
    else:
        bias, direction = "ATTENDRE", "Neutre"
    base.update({
        "ok": True,
        "close": float(C[-1]),
        "last_ts": _iso(int(ts[-1])),
        "atr": _atr_last(H, L, C, 14),
        "methods": methods,
        "score": round(float(score), 3),
        "confidence": conf,
        "bias": bias,
        "direction": direction,
        "counts": {"bull": bull, "bear": bear, "neutral": neutral},
    })
    base.pop("note", None)
    return base


# ------------------------------------------------------------------ aggregate
def aggregate_timeframes(tfs: list[dict[str, Any]]) -> dict[str, Any]:
    num = 0.0
    den = 0.0
    used: list[dict[str, Any]] = []
    bull = bear = neutral = 0
    for tf in tfs:
        if not tf.get("ok"):
            continue
        w = TF_WEIGHTS.get(tf["tf"], 0.5)
        num += float(tf["score"]) * w
        den += w
        used.append(tf)
        bull += int(tf["counts"]["bull"])
        bear += int(tf["counts"]["bear"])
        neutral += int(tf["counts"]["neutral"])
    score = (num / den) if den > 0 else 0.0
    score = max(-1.0, min(1.0, score))
    conf = int(round(100.0 * min(1.0, abs(score) / 0.8))) if den > 0 else 0
    if den == 0 or abs(score) < 0.16:
        bias, direction = "ATTENDRE", "Neutre"
    elif score > 0:
        bias, direction = "ACHAT", "Haussier"
    else:
        bias, direction = "VENTE", "Baissier"
    if bias == "ATTENDRE":
        aligned = 0
    else:
        target = 1 if bias == "ACHAT" else -1
        aligned = sum(
            1 for tf in used
            if tf["score"] * target > 0 and abs(tf["score"]) >= 0.15
        )
    label = "Élevée" if conf >= 60 else ("Moyenne" if conf >= 35 else "Faible")
    return {
        "bias": bias,
        "direction": direction,
        "score": round(float(score), 3),
        "confidence": conf,
        "confidence_label": label,
        "tfs_aligned": aligned,
        "tfs_used": len(used),
        "methods_bull": bull,
        "methods_bear": bear,
        "methods_neutral": neutral,
        "methods_total": bull + bear + neutral,
    }


# ------------------------------------------------------------------ context
def daily_context(daily_bars: list[dict[str, Any]], last_ts_ms: int) -> dict[str, float]:
    if not daily_bars:
        return {}
    last_day = datetime.fromtimestamp(last_ts_ms / 1000.0, tz=timezone.utc).date()
    prior = None
    for b in reversed(daily_bars):
        try:
            d = datetime.fromtimestamp(int(b["ts"]) / 1000.0, tz=timezone.utc).date()
        except (KeyError, TypeError, ValueError):
            continue
        if d < last_day:
            prior = b
            break
    if prior is None:
        prior = daily_bars[-1]
    try:
        return {
            "pdh": float(prior["h"]),
            "pdl": float(prior["l"]),
            "pdc": float(prior["c"]),
        }
    except (KeyError, TypeError, ValueError):
        return {}


def _change_24h(base_bars: list[dict[str, Any]], last_ts: int, last_close: float) -> float:
    target = last_ts - 86_400_000
    past = None
    for b in reversed(base_bars):
        try:
            if int(b["ts"]) <= target:
                past = float(b["c"])
                break
        except (KeyError, TypeError, ValueError):
            continue
    if past is None and base_bars:
        past = float(base_bars[0]["c"])
    if not past:
        return 0.0
    return (last_close / past - 1.0) * 100.0


def build_timeframes(
    base_bars: list[dict[str, Any]],
    base_tf_minutes: int,
    daily_bars: list[dict[str, Any]],
    decimals: int,
    include_5m: bool,
) -> list[dict[str, Any]]:
    last_ts = int(base_bars[-1]["ts"])
    daily = daily_bars if (daily_bars and len(daily_bars) >= 20) else resample_bars(base_bars, 1440)
    ctx = daily_context(daily, last_ts)
    out: list[dict[str, Any]] = []
    for key in TF_ORDER:
        if key == "5m" and not include_5m:
            continue
        if key == "1D":
            bars = daily
        elif key == "15m":
            bars = base_bars if base_tf_minutes == 15 else resample_bars(base_bars, 15)
        elif key == "1H":
            bars = base_bars if base_tf_minutes == 60 else resample_bars(base_bars, 60)
        elif key == "4H":
            bars = base_bars if base_tf_minutes == 240 else resample_bars(base_bars, 240)
        else:  # 5m
            bars = base_bars if base_tf_minutes == 5 else resample_bars(base_bars, 5)
        out.append(analyze_timeframe(bars, key, decimals, ctx))
    return out


# ------------------------------------------------------------------ plan
def _collect_level_items(timeframes: list[dict[str, Any]], price: float) -> dict[str, Any]:
    supports: list[tuple[float, dict[str, Any]]] = []
    resistances: list[tuple[float, dict[str, Any]]] = []
    zones: list[dict[str, Any]] = []
    for tf in timeframes:
        if not tf.get("ok"):
            continue
        for m in tf.get("methods", []):
            lv = m.get("levels") or {}
            for name, raw in lv.items():
                try:
                    v = float(raw)
                except (TypeError, ValueError):
                    continue
                if v <= 0 or not np.isfinite(v):
                    continue
                item = {
                    "tf": tf["tf"],
                    "name": name,
                    "method": m["name"],
                    "price": round(v, 10),
                    "distance_pct": round((v / price - 1.0) * 100.0, 2) if price else 0.0,
                }
                if v < price:
                    supports.append((price - v, item))
                elif v > price:
                    resistances.append((v - price, item))
            for z in m.get("zones") or []:
                try:
                    lo = float(z.get("low"))
                    hi = float(z.get("high"))
                except (TypeError, ValueError):
                    continue
                if lo > hi:
                    lo, hi = hi, lo
                if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= 0:
                    continue
                zones.append({
                    "tf": tf["tf"],
                    "kind": z.get("kind", "Zone"),
                    "low": round(lo, 10),
                    "high": round(hi, 10),
                    "why": z.get("why", ""),
                    "distance_pct": round(((lo + hi) / 2.0 / price - 1.0) * 100.0, 2) if price else 0.0,
                })
    # déduplication par prix (tolérance 1e-7 relatif) en gardant l'entrée la plus proche
    def dedupe(items: list[tuple[float, dict[str, Any]]], limit: int = 6) -> list[dict[str, Any]]:
        seen: list[float] = []
        out: list[dict[str, Any]] = []
        for _, it in sorted(items, key=lambda x: x[0]):
            p = it["price"]
            if any(abs(p - s) <= max(abs(p), abs(s), 1e-12) * 1e-7 for s in seen):
                continue
            seen.append(p)
            out.append(it)
            if len(out) >= limit:
                break
        return out

    sup = dedupe(supports)
    sup.sort(key=lambda x: x["price"], reverse=True)
    res = dedupe(resistances)
    res.sort(key=lambda x: x["price"])
    return {"supports": sup, "resistances": res, "zones": zones[:8]}


def build_plan(
    timeframes: list[dict[str, Any]],
    summary: dict[str, Any],
    price: float,
    decimals: int,
) -> dict[str, Any]:
    by = {t["tf"]: t for t in timeframes if t.get("ok")}
    base = by.get("1H") or by.get("4H") or by.get("15m") or by.get("1D")
    atr = float(base.get("atr") or 0.0) if base else 0.0
    if atr <= 0:
        atr = price * 0.004
    lv = _collect_level_items(timeframes, price)
    sups = lv["supports"]
    ress = lv["resistances"]
    nearest_sup = float(sups[0]["price"]) if sups else None
    nearest_res = float(ress[0]["price"]) if ress else None
    bias = summary["bias"]
    p = lambda x: _p(x, decimals)  # noqa: E731
    scenarios: list[dict[str, Any]] = []

    if bias == "ACHAT":
        entry = price
        sl_struct = None
        if nearest_sup is not None:
            dist = entry - nearest_sup
            if 0.25 * atr <= dist <= 3.0 * atr:
                sl_struct = nearest_sup - 0.25 * atr
        stop = min(entry - 1.5 * atr, sl_struct) if sl_struct is not None else entry - 1.5 * atr
        risk = max(entry - stop, 0.25 * atr)
        tp1 = entry + 1.5 * risk
        tp2 = entry + 2.5 * risk
        inval = stop
        scenarios.append({
            "action": "ACHAT",
            "title": "Achat au prix — biais principal",
            "text": (
                f"Entrée ~{p(entry)} · stop {p(stop)} · TP1 {p(tp1)} · TP2 {p(tp2)} · "
                f"R/R 1,5 à 2,5. Scénario valide tant que le prix tient au-dessus de {p(stop)}."
            ),
            "entry": entry, "stop": stop, "target": tp1,
        })
        if nearest_sup is not None and nearest_sup < entry:
            scenarios.append({
                "action": "ACHAT",
                "title": "Achat sur repli vers le support",
                "text": (
                    f"Zone de repli {p(nearest_sup)} → {p(entry)} (support le plus proche) ; "
                    f"stop sous {p(stop)} ; objectifs {p(tp1)} puis {p(tp2)}."
                ),
                "entry": nearest_sup, "stop": stop, "target": tp1,
            })
        scenarios.append({
            "action": "VENTE",
            "title": "Alternative vendeuse (invalidation)",
            "text": (
                f"Une clôture sous {p(inval)} invalide le biais haussier ; "
                f"retournement possible vers {p(entry - 3.0 * atr)} avec stop au-dessus de {p(inval + 1.5 * atr)}."
            ),
            "entry": inval, "stop": inval + 1.5 * atr, "target": entry - 3.0 * atr,
        })
        plan = {
            "direction": "ACHAT", "entry": entry, "stop": stop,
            "tp1": tp1, "tp2": tp2, "rr": 1.5, "rr_max": 2.5,
            "risk": risk, "atr": atr,
            "support": nearest_sup, "resistance": nearest_res,
        }
    elif bias == "VENTE":
        entry = price
        sl_struct = None
        if nearest_res is not None:
            dist = nearest_res - entry
            if 0.25 * atr <= dist <= 3.0 * atr:
                sl_struct = nearest_res + 0.25 * atr
        stop = max(entry + 1.5 * atr, sl_struct) if sl_struct is not None else entry + 1.5 * atr
        risk = max(stop - entry, 0.25 * atr)
        tp1 = entry - 1.5 * risk
        tp2 = entry - 2.5 * risk
        inval = stop
        scenarios.append({
            "action": "VENTE",
            "title": "Vente au prix — biais principal",
            "text": (
                f"Entrée ~{p(entry)} · stop {p(stop)} · TP1 {p(tp1)} · TP2 {p(tp2)} · "
                f"R/R 1,5 à 2,5. Scénario valide tant que le prix reste sous {p(stop)}."
            ),
            "entry": entry, "stop": stop, "target": tp1,
        })
        if nearest_res is not None and nearest_res > entry:
            scenarios.append({
                "action": "VENTE",
                "title": "Vente sur rebond vers la résistance",
                "text": (
                    f"Zone de rebond {p(entry)} → {p(nearest_res)} (résistance la plus proche) ; "
                    f"stop au-dessus de {p(stop)} ; objectifs {p(tp1)} puis {p(tp2)}."
                ),
                "entry": nearest_res, "stop": stop, "target": tp1,
            })
        scenarios.append({
            "action": "ACHAT",
            "title": "Alternative haussière (invalidation)",
            "text": (
                f"Une clôture au-dessus de {p(inval)} invalide le biais baissier ; "
                f"retournement possible vers {p(entry + 3.0 * atr)} avec stop sous {p(inval - 1.5 * atr)}."
            ),
            "entry": inval, "stop": inval - 1.5 * atr, "target": entry + 3.0 * atr,
        })
        plan = {
            "direction": "VENTE", "entry": entry, "stop": stop,
            "tp1": tp1, "tp2": tp2, "rr": 1.5, "rr_max": 2.5,
            "risk": risk, "atr": atr,
            "support": nearest_sup, "resistance": nearest_res,
        }
    else:
        sup = nearest_sup if nearest_sup is not None else price - 1.5 * atr
        res = nearest_res if nearest_res is not None else price + 1.5 * atr
        if res <= sup:
            res = sup + 1.5 * atr
        step = 1.2 * atr
        scenarios.append({
            "action": "ACHAT",
            "title": f"Cassure haussière au-dessus de {p(res)}",
            "text": (
                f"Attendre une clôture 1H au-dessus de {p(res)}. Entrée {p(res)} · stop {p(res - step)} · "
                f"TP1 {p(res + 1.5 * step)} · TP2 {p(res + 2.5 * step)}."
            ),
            "entry": res, "stop": res - step, "target": res + 1.5 * step,
        })
        scenarios.append({
            "action": "VENTE",
            "title": f"Cassure baissière sous {p(sup)}",
            "text": (
                f"Attendre une clôture 1H sous {p(sup)}. Entrée {p(sup)} · stop {p(sup + step)} · "
                f"TP1 {p(sup - 1.5 * step)} · TP2 {p(sup - 2.5 * step)}."
            ),
            "entry": sup, "stop": sup + step, "target": sup - 1.5 * step,
        })
        scenarios.append({
            "action": "ATTENDRE",
            "title": "Rester à l'écart dans le range",
            "text": (
                f"Entre support {p(sup)} et résistance {p(res)} : confluence insuffisante "
                f"({summary['confidence']} %, {summary['confidence_label'].lower()})."
            ),
        })
        plan = {
            "direction": "ATTENDRE", "entry": None, "stop": None,
            "tp1": None, "tp2": None, "rr": None, "rr_max": None,
            "risk": None, "atr": atr,
            "support": sup, "resistance": res,
        }
    plan["scenarios"] = scenarios
    return plan


# ------------------------------------------------------------------ public
def analyze_pair(
    meta: dict[str, Any],
    base_bars: list[dict[str, Any]],
    daily_bars: list[dict[str, Any]],
    decimals: int,
    base_tf_minutes: int = 5,
    include_5m: bool = True,
    updated_at: str | None = None,
) -> dict[str, Any]:
    """Analyse complète d'une paire (multi-méthodes + multi-timeframes)."""
    if not base_bars:
        raise ValueError("aucune bougie disponible")
    price = float(base_bars[-1]["c"])
    last_ts = int(base_bars[-1]["ts"])
    change = _change_24h(base_bars, last_ts, price)
    tfs = build_timeframes(base_bars, base_tf_minutes, daily_bars or [], decimals, include_5m)
    summary = aggregate_timeframes(tfs)
    plan = build_plan(tfs, summary, price, decimals)
    levels = _collect_level_items(tfs, price)
    return {
        "ok": True,
        "symbol": meta["symbol"],
        "code": meta["code"],
        "label": meta["label"],
        "group": meta["group"],
        "source": meta["source"],
        "decimals": int(decimals),
        "price": price,
        "change24h_pct": round(float(change), 2),
        "last_bar_ts": _iso(last_ts),
        "updated_at": updated_at,
        "summary": summary,
        "timeframes": tfs,
        "plan": plan,
        "levels": levels,
    }


def screener_row(analysis: dict[str, Any]) -> dict[str, Any]:
    """Version compacte d'une analyse pour la liste du screener."""
    s = analysis["summary"]
    tf_map = {}
    for tf in analysis.get("timeframes", []):
        if tf.get("ok"):
            tf_map[tf["tf"]] = {
                "bias": tf["bias"],
                "direction": tf["direction"],
                "score": tf["score"],
                "confidence": tf["confidence"],
            }
    return {
        "symbol": analysis["symbol"],
        "code": analysis["code"],
        "label": analysis["label"],
        "group": analysis["group"],
        "source": analysis["source"],
        "decimals": analysis["decimals"],
        "price": analysis["price"],
        "change24h_pct": analysis["change24h_pct"],
        "status": "ready",
        "bias": s["bias"],
        "direction": s["direction"],
        "score": s["score"],
        "confidence": s["confidence"],
        "confidence_label": s["confidence_label"],
        "summary": s,
        "tf": tf_map,
        "last_bar_ts": analysis["last_bar_ts"],
        "updated_at": analysis["updated_at"],
    }
