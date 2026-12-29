"""Live strategy engine — exact mirror of ``scripts/regime_impulse_plus_strategy.py``.

RegimeImpulse+ (multi-timeframe 4H / 1H / 5m + two long add-ons):

  * 4H regime : last completed 4H EMA20 / EMA50
      bullish = close > EMA50 and EMA20 > EMA50
      bearish = close < EMA50 and EMA20 < EMA50
  * 1H filter : last completed 1H EMA20
      long  requires close > EMA20_1H
      short requires close < EMA20_1H
  * 5m impulse (causal closes):
      r24 = close / close[-24] - 1   (2-hour move)
      r48 = close / close[-48] - 1   (4-hour move)
      short : r24 >= 3.25 % in a 4H bearish regime
      long  : (r24 >= 3.0 % or r48 >= 4.0 %) in a 4H bullish regime
  * add-on setups (long only, lower priority than the core setups):
      r3  : r3 = close / close[-3] - 1 <= -1.4 % at 18:00-23:59 UTC
            rising edge, TP 0.6 % / SL 1.2 % / max hold 24 bars
      r12 : r12 = close / close[-12] - 1 <= -1.0 % at 05:00-11:59 UTC
            rising edge, TP 5.0 % / SL 5.0 % (time exit) / max hold 96 bars
  * priority on the same bar: short core > long core > r3 > r12
  * rising edge only : signals must flip from inactive to active while flat
  * entry at the next 5m open, fixed full weight 1.0 (no leverage)
  * TP/SL checked on 5m closes, exit filled at the next 5m open, no cooldown
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BAR_MS = 300_000
DAY_MS = 86_400_000


class Params:
    NAME = "RegimeImpulse+"
    MAX_W = 1.0
    COOLDOWN = 0
    MAX_HOLD = 72
    SHORT_LOOKBACK = 24
    SHORT_THRESHOLD = 0.0325
    SHORT_TP = 0.015
    LONG_R24_THRESHOLD = 0.03
    LONG_R48_THRESHOLD = 0.04
    LONG_TP = 0.02
    STOP = 0.02

    # Long add-ons (only when flat, lower priority than the core setups)
    R3_LOOKBACK = 3
    R3_THRESHOLD = 0.014
    R3_HOUR_START = 18
    R3_HOUR_END = 24
    R3_TP = 0.006
    R3_SL = 0.012
    R3_HOLD = 24

    R12_LOOKBACK = 12
    R12_THRESHOLD = 0.010
    R12_HOUR_START = 5
    R12_HOUR_END = 12
    R12_TP = 0.05
    R12_SL = 0.05
    R12_HOLD = 96

    COST_PER_SIDE = 0.0015
    WARMUP_BARS = 0
    CHART_BARS = 140


# --------------------------------------------------------------------------- #
# Indicators (identical formulas to the backtested strategy)
# --------------------------------------------------------------------------- #
def _ema(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def iso_ms(ms: int | float | None) -> str | None:
    if ms is None or not math.isfinite(float(ms)):
        return None
    return (
        datetime.fromtimestamp(float(ms) / 1000.0, tz=timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _fmt(x: float | None, digits: int = 1) -> str:
    if x is None or not math.isfinite(float(x)):
        return "—"
    s = f"{float(x):,.{digits}f}"
    return s.replace(",", " ").replace(".", ",")


def _fmt_pct(x: float | None, digits: int = 2, signed: bool = False) -> str:
    if x is None or not math.isfinite(float(x)):
        return "—"
    v = float(x) * 100.0
    s = f"{v:+,.{digits}f}" if signed else f"{v:,.{digits}f}"
    return s.replace(",", " ").replace(".", ",") + " %"


def _finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _clean(obj: Any) -> Any:
    """Recursively replace non-finite floats with None (JSON-safe)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


# --------------------------------------------------------------------------- #
# Causal higher-timeframe block
# --------------------------------------------------------------------------- #
def _htf_block(ts: np.ndarray, minute: np.ndarray, day_key: np.ndarray, O, H, L, C, minutes: int):
    gid = day_key * (1440 // minutes) + (minute // minutes).astype(np.int64)
    frame = pd.DataFrame({"gid": gid, "o": O, "h": H, "l": L, "c": C, "ts": ts})
    agg = frame.groupby("gid").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"))
    gids = agg.index.to_numpy()
    c = agg["c"].to_numpy(float)
    group_end = (frame.groupby("gid")["ts"].max() + BAR_MS).to_numpy()

    feat: dict[str, np.ndarray] = {
        "ema20": _ema(c, 20),
        "ema50": _ema(c, 50),
    }

    # A bar in group g sees the feature of the previous existing group.
    pos = np.searchsorted(gids, gid) - 1
    safe = np.where(pos >= 0, pos, 0)
    valid = pos >= 0

    mapped: dict[str, np.ndarray] = {}
    for key, values in feat.items():
        arr = np.full(len(gid), np.nan)
        arr[valid] = values[safe[valid]]
        mapped[key] = arr
    prev_end = np.full(len(gid), np.nan)
    prev_end[valid] = group_end[safe[valid]]

    return {
        "gids": gids,
        "feat": feat,
        "group_end": group_end,
        "mapped": mapped,
        "prev_end": prev_end,
    }


def _htf_for_ts(block: dict[str, Any], minutes: int, ts_ms: int) -> tuple[dict[str, float], int | None]:
    """Features of the last completed HTF group visible from a bar at ``ts_ms``."""
    gid = (ts_ms // DAY_MS) * (1440 // minutes) + ((ts_ms // 60_000) % 1440) // minutes
    gids = block["gids"]
    idx = int(np.searchsorted(gids, gid)) - 1
    if idx >= 0:
        vals = {k: float(v[idx]) for k, v in block["feat"].items()}
        return vals, int(block["group_end"][idx])
    vals = {k: float("nan") for k in block["feat"]}
    return vals, None


def _prev_group_end(block: dict[str, Any]) -> int | None:
    """End timestamp (ms) of the last completed HTF group visible at the last bar."""
    pe = block.get("prev_end")
    if pe is not None and len(pe) > 0:
        v = float(pe[-1])
        if math.isfinite(v):
            return int(v)
    ge = block.get("group_end")
    if ge is not None and len(ge) > 0:
        return int(ge[-1])
    return None


# --------------------------------------------------------------------------- #
# Signal evaluation (shared by state machine, checklist and live preview)
# --------------------------------------------------------------------------- #
def _signal_eval(
    c: float,
    r24: float,
    r48: float,
    e20_60: float,
    e20_240: float,
    e50_240: float,
    params: type[Params] = Params,
) -> dict[str, bool]:
    f4 = _finite(e50_240) and _finite(e20_240)
    up4 = bool(f4 and c > e50_240 and e20_240 > e50_240)
    dn4 = bool(f4 and c < e50_240 and e20_240 < e50_240)
    f1 = _finite(e20_60)
    above1 = bool(f1 and c > e20_60)
    below1 = bool(f1 and c < e20_60)
    imp_l = bool(
        (_finite(r24) and r24 >= params.LONG_R24_THRESHOLD)
        or (_finite(r48) and r48 >= params.LONG_R48_THRESHOLD)
    )
    imp_s = bool(_finite(r24) and r24 >= params.SHORT_THRESHOLD)
    sig_l = bool(up4 and above1 and imp_l)
    sig_s = bool(dn4 and below1 and imp_s)
    return {
        "up4": up4,
        "dn4": dn4,
        "above1": above1,
        "below1": below1,
        "imp_l": imp_l,
        "imp_s": imp_s,
        "sig_l": sig_l,
        "sig_s": sig_s,
    }


# --------------------------------------------------------------------------- #
# Add-on evaluation / labels
# --------------------------------------------------------------------------- #
_RULE_LABELS = {
    "core_short": "Cœur short (RegimeImpulse)",
    "core_long": "Cœur long (RegimeImpulse)",
    "r3": "Add-on r3 (reversal 18–24 h UTC)",
    "r12": "Add-on r12 (reversal 05–12 h UTC)",
}
_RULE_SHORT = {
    "core_short": "Cœur",
    "core_long": "Cœur",
    "r3": "Add-on r3",
    "r12": "Add-on r12",
}


def _hours_label(bars: int) -> str:
    h = bars * 5.0 / 60.0
    return f"{h:g} h".replace(".", ",")


def _addon_eval(
    r3: float,
    r12: float,
    hour: int,
    params: type[Params] = Params,
) -> dict[str, bool]:
    h = int(hour)
    r3_ok = bool(
        _finite(r3)
        and r3 <= -params.R3_THRESHOLD
        and params.R3_HOUR_START <= h < params.R3_HOUR_END
    )
    r12_ok = bool(
        _finite(r12)
        and r12 <= -params.R12_THRESHOLD
        and params.R12_HOUR_START <= h < params.R12_HOUR_END
    )
    return {"r3": r3_ok, "r12": r12_ok}


def _checklist_ready(items: list[dict[str, Any]]) -> bool:
    """A side is ready when the 4 core items are met OR an add-on pulse fired."""
    core = [it for it in items if it["key"] in ("4h", "1h", "5m", "front")]
    core_ready = len(core) == 4 and all(bool(it["ok"]) for it in core)
    addon_ready = any(bool(it["ok"]) for it in items if it["key"] in ("r3", "r12"))
    return bool(core_ready or addon_ready)


def _checklist(
    c: float,
    o: float,
    r24: float,
    r48: float,
    e20_60: float,
    e20_240: float,
    e50_240: float,
    r3: float,
    r12: float,
    hour: int,
    prev_sig_long: bool,
    prev_sig_short: bool,
    prev_r3_ok: bool,
    prev_r12_ok: bool,
    params: type[Params] = Params,
    provisional: bool = False,
    digits: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ev = _signal_eval(c, r24, r48, e20_60, e20_240, e50_240, params)
    f4 = _finite(e50_240) and _finite(e20_240)
    f1 = _finite(e20_60)
    f24 = _finite(r24)
    f48 = _finite(r48)
    f3 = _finite(r3)
    f12 = _finite(r12)

    detail4 = (
        f"EMA20 {_fmt(e20_240, digits)} · EMA50 {_fmt(e50_240, digits)} · cours {_fmt(c, digits)}"
        if f4
        else "Données 4H insuffisantes"
    )
    detail1 = (
        f"EMA20 {_fmt(e20_60, digits)} · cours {_fmt(c, digits)}"
        if f1
        else "Données 1H insuffisantes"
    )
    detail5_long = (
        f"r24 {_fmt_pct(r24, 2, True)} (seuil ≥ {_fmt_pct(params.LONG_R24_THRESHOLD, 2)}) · "
        f"r48 {_fmt_pct(r48, 2, True)} (seuil ≥ {_fmt_pct(params.LONG_R48_THRESHOLD, 2)})"
        if (f24 or f48)
        else "Rendements 5m indisponibles"
    )
    detail5_short = (
        f"r24 {_fmt_pct(r24, 2, True)} (seuil ≥ {_fmt_pct(params.SHORT_THRESHOLD, 2)})"
        if f24
        else "Rendements 5m indisponibles"
    )
    edge_l = bool(ev["sig_l"] and not prev_sig_long)
    edge_s = bool(ev["sig_s"] and not prev_sig_short)
    detail_edge_l = (
        f"Signal {'actif' if ev['sig_l'] else 'inactif'} · "
        f"{'nouveau (front montant)' if edge_l else 'déjà présent à la bougie précédente'}"
    )
    detail_edge_s = (
        f"Signal {'actif' if ev['sig_s'] else 'inactif'} · "
        f"{'nouveau (front montant)' if edge_s else 'déjà présent à la bougie précédente'}"
    )

    addon = _addon_eval(r3, r12, hour, params)
    r3_pulse = bool(addon["r3"] and not prev_r3_ok)
    r12_pulse = bool(addon["r12"] and not prev_r12_ok)
    hour_txt = f"{int(hour):02d} h UTC"
    detail_r3 = (
        f"r3 {_fmt_pct(r3, 2, True)} (seuil ≤ {_fmt_pct(-params.R3_THRESHOLD, 2, True)}) · "
        f"{hour_txt} (plage {params.R3_HOUR_START:02d}–{params.R3_HOUR_END:02d} h) · "
        f"{'front montant' if r3_pulse else ('condition déjà présente' if addon['r3'] else 'condition non remplie')}"
        if f3
        else "Rendement 15 min indisponible"
    )
    detail_r12 = (
        f"r12 {_fmt_pct(r12, 2, True)} (seuil ≤ {_fmt_pct(-params.R12_THRESHOLD, 2, True)}) · "
        f"{hour_txt} (plage {params.R12_HOUR_START:02d}–{params.R12_HOUR_END:02d} h) · "
        f"{'front montant' if r12_pulse else ('condition déjà présente' if addon['r12'] else 'condition non remplie')}"
        if f12
        else "Rendement 1 h indisponible"
    )

    long = [
        {
            "key": "4h",
            "ok": bool(ev["up4"]),
            "label": "Régime 4H haussier",
            "rule": "Cours > EMA50 et EMA20 > EMA50",
            "detail": detail4,
        },
        {
            "key": "1h",
            "ok": bool(ev["above1"]),
            "label": "Filtre 1H haussier",
            "rule": "Cours > EMA20 1H",
            "detail": detail1,
        },
        {
            "key": "5m",
            "ok": bool(ev["imp_l"]),
            "label": "Impulsion 5m à la hausse",
            "rule": (
                f"r24 ≥ {_fmt_pct(params.LONG_R24_THRESHOLD, 2)} "
                f"ou r48 ≥ {_fmt_pct(params.LONG_R48_THRESHOLD, 2)}"
            ),
            "detail": detail5_long,
        },
        {
            "key": "front",
            "ok": bool(edge_l),
            "label": "Front montant du signal",
            "rule": "Nouveau signal (absent à la bougie précédente)",
            "detail": detail_edge_l,
        },
        {
            "key": "r3",
            "ok": bool(r3_pulse),
            "label": "Add-on reversal r3 (18–24 h UTC)",
            "rule": (
                f"r3 ≤ {_fmt_pct(-params.R3_THRESHOLD, 2, True)} à "
                f"{params.R3_HOUR_START:02d}–{params.R3_HOUR_END:02d} h UTC · "
                f"TP {_fmt_pct(params.R3_TP, 1)} / SL {_fmt_pct(params.R3_SL, 1)} · "
                f"{params.R3_HOLD} bougies"
            ),
            "detail": detail_r3,
        },
        {
            "key": "r12",
            "ok": bool(r12_pulse),
            "label": "Add-on reversal r12 (05–12 h UTC)",
            "rule": (
                f"r12 ≤ {_fmt_pct(-params.R12_THRESHOLD, 2, True)} à "
                f"{params.R12_HOUR_START:02d}–{params.R12_HOUR_END:02d} h UTC · "
                f"TP {_fmt_pct(params.R12_TP, 1)} / SL {_fmt_pct(params.R12_SL, 1)} · "
                f"{params.R12_HOLD} bougies"
            ),
            "detail": detail_r12,
        },
    ]
    short = [
        {
            "key": "4h",
            "ok": bool(ev["dn4"]),
            "label": "Régime 4H baissier",
            "rule": "Cours < EMA50 et EMA20 < EMA50",
            "detail": detail4,
        },
        {
            "key": "1h",
            "ok": bool(ev["below1"]),
            "label": "Filtre 1H baissier",
            "rule": "Cours < EMA20 1H",
            "detail": detail1,
        },
        {
            "key": "5m",
            "ok": bool(ev["imp_s"]),
            "label": "Impulsion 5m à la baisse",
            "rule": f"r24 ≥ {_fmt_pct(params.SHORT_THRESHOLD, 2)} (rebond de 2 h)",
            "detail": detail5_short,
        },
        {
            "key": "front",
            "ok": bool(edge_s),
            "label": "Front montant du signal",
            "rule": "Nouveau signal (absent à la bougie précédente)",
            "detail": detail_edge_s,
        },
    ]
    return long, short


# --------------------------------------------------------------------------- #
# Closed-bars analysis (state machine replay)
# --------------------------------------------------------------------------- #
def analyze_closed(
    bars: list[dict[str, Any]],
    params: type[Params] = Params,
    warmup: int | None = None,
    price_digits: int = 1,
) -> dict[str, Any]:
    """Run the full RegimeImpulse+ state machine on closed 5m bars."""
    n = len(bars)
    if n < 10:
        raise ValueError("not enough closed bars for analysis")

    ts = np.array([b["ts"] for b in bars], dtype=np.int64)
    O = np.array([b["o"] for b in bars], dtype=float)
    H = np.array([b["h"] for b in bars], dtype=float)
    L = np.array([b["l"] for b in bars], dtype=float)
    C = np.array([b["c"] for b in bars], dtype=float)
    V = np.array([b["v"] for b in bars], dtype=float)

    idx = pd.to_datetime(ts, unit="ms", utc=True)
    hour = idx.hour.to_numpy().astype(np.int64)
    minute = (idx.hour.to_numpy() * 60 + idx.minute.to_numpy()).astype(np.int64)
    day_key = ts // DAY_MS

    h60 = _htf_block(ts, minute, day_key, O, H, L, C, 60)
    h240 = _htf_block(ts, minute, day_key, O, H, L, C, 240)

    e20_60 = h60["mapped"]["ema20"]
    e20_240 = h240["mapped"]["ema20"]
    e50_240 = h240["mapped"]["ema50"]

    r3 = np.full(n, np.nan)
    r12 = np.full(n, np.nan)
    r24 = np.full(n, np.nan)
    r48 = np.full(n, np.nan)
    lb = params.R3_LOOKBACK
    if n > lb:
        r3[lb:] = C[lb:] / C[:-lb] - 1.0
    lb = params.R12_LOOKBACK
    if n > lb:
        r12[lb:] = C[lb:] / C[:-lb] - 1.0
    lb = params.SHORT_LOOKBACK
    if n > lb:
        r24[lb:] = C[lb:] / C[:-lb] - 1.0
    if n > 48:
        r48[48:] = C[48:] / C[:-48] - 1.0

    r3_mask = (
        np.isfinite(r3)
        & (r3 <= -params.R3_THRESHOLD)
        & (hour >= params.R3_HOUR_START)
        & (hour < params.R3_HOUR_END)
    )
    r12_mask = (
        np.isfinite(r12)
        & (r12 <= -params.R12_THRESHOLD)
        & (hour >= params.R12_HOUR_START)
        & (hour < params.R12_HOUR_END)
    )
    r3_pulse = np.zeros(n, dtype=bool)
    r12_pulse = np.zeros(n, dtype=bool)
    if n > 1:
        r3_pulse[1:] = r3_mask[1:] & ~r3_mask[:-1]
        r12_pulse[1:] = r12_mask[1:] & ~r12_mask[:-1]

    start_i = params.WARMUP_BARS if warmup is None else warmup
    if n <= start_i + 100:
        start_i = 0
    start_i = max(0, start_i)

    pending: float | None = None
    pending_sd = 0.0
    pending_td = 0.0
    pending_hold = int(params.MAX_HOLD)
    pending_rule: str | None = None
    pending_reason: str | None = None
    cur_w = 0.0
    dirn = 0
    entry_px = 0.0
    entry_i = -1
    entry_ts = 0
    entry_sd = 0.0
    entry_td = 0.0
    entry_hold = int(params.MAX_HOLD)
    entry_rule: str | None = None
    stop_px = 0.0
    tp_px = 0.0
    last_exit_i = -10**9
    prev_s = False
    prev_l = False
    trades: list[dict[str, Any]] = []
    eq = 1.0
    prev_w = 0.0

    for i in range(start_i, n):
        # 1) fill at today's open (decision from previous close)
        if pending is not None:
            tgt = pending
            if tgt != cur_w:
                eq *= 1.0 - abs(tgt - cur_w) * params.COST_PER_SIDE
                if cur_w != 0.0:
                    ret = dirn * (O[i] - entry_px) / entry_px * 100.0
                    trades.append(
                        {
                            "dir": int(dirn),
                            "entry_ts": int(entry_ts),
                            "exit_ts": int(ts[i]),
                            "entry_px": float(entry_px),
                            "exit_px": float(O[i]),
                            "return_pct": float(ret),
                            "weight": float(abs(cur_w)),
                            "holding_bars": int(i - entry_i),
                            "reason": pending_reason or "signal",
                            "rule": entry_rule or ("core_long" if dirn > 0 else "core_short"),
                            "hold_limit_bars": int(entry_hold),
                        }
                    )
                    cur_w = 0.0
                    dirn = 0
                if tgt != 0.0:
                    cur_w = float(tgt)
                    dirn = 1 if tgt > 0 else -1
                    entry_px = float(O[i])
                    entry_i = i
                    entry_ts = int(ts[i])
                    entry_sd = float(pending_sd)
                    entry_td = float(pending_td)
                    entry_hold = int(pending_hold)
                    entry_rule = pending_rule
                    stop_px = entry_px * (1.0 - dirn * entry_sd)
                    tp_px = entry_px * (1.0 + dirn * entry_td)
                    pending_reason = None
            pending = None
            pending_rule = None

        # 2) bar P&L (equity simulation for the journal, 0.15%/side costs)
        if i > start_i and prev_w != 0.0:
            eq *= 1.0 + prev_w * (O[i] / C[i - 1] - 1.0)
        if cur_w != 0.0:
            eq *= 1.0 + cur_w * (C[i] / O[i] - 1.0)
        prev_w = cur_w

        # 3) decision at close i
        if cur_w != 0.0:
            held = i - entry_i
            if dirn > 0:
                hit_sl = C[i] <= stop_px
                hit_tp = C[i] >= tp_px
            else:
                hit_sl = C[i] >= stop_px
                hit_tp = C[i] <= tp_px
            if hit_sl or hit_tp or held >= entry_hold:
                pending = 0.0
                last_exit_i = i
                if hit_sl:
                    pending_reason = "stop"
                elif hit_tp:
                    pending_reason = "tp"
                else:
                    pending_reason = "time"
        else:
            dn4 = (
                _finite(e50_240[i])
                and _finite(e20_240[i])
                and C[i] < e50_240[i]
                and e20_240[i] < e50_240[i]
            )
            up4 = (
                _finite(e50_240[i])
                and _finite(e20_240[i])
                and C[i] > e50_240[i]
                and e20_240[i] > e50_240[i]
            )
            r24_i = r24[i]
            r48_i = r48[i]
            sig_s = bool(
                dn4
                and _finite(r24_i)
                and r24_i >= params.SHORT_THRESHOLD
                and _finite(e20_60[i])
                and C[i] < e20_60[i]
            )
            sig_l = bool(
                up4
                and _finite(e20_60[i])
                and C[i] > e20_60[i]
                and (
                    (_finite(r24_i) and r24_i >= params.LONG_R24_THRESHOLD)
                    or (_finite(r48_i) and r48_i >= params.LONG_R48_THRESHOLD)
                )
            )
            if i >= last_exit_i:
                if sig_s and not prev_s:
                    pending = -params.MAX_W
                    pending_sd = params.STOP
                    pending_td = params.SHORT_TP
                    pending_hold = int(params.MAX_HOLD)
                    pending_rule = "core_short"
                elif sig_l and not prev_l:
                    pending = params.MAX_W
                    pending_sd = params.STOP
                    pending_td = params.LONG_TP
                    pending_hold = int(params.MAX_HOLD)
                    pending_rule = "core_long"
                elif r3_pulse[i]:
                    pending = params.MAX_W
                    pending_sd = params.R3_SL
                    pending_td = params.R3_TP
                    pending_hold = int(params.R3_HOLD)
                    pending_rule = "r3"
                elif r12_pulse[i]:
                    pending = params.MAX_W
                    pending_sd = params.R12_SL
                    pending_td = params.R12_TP
                    pending_hold = int(params.R12_HOLD)
                    pending_rule = "r12"
            prev_s = sig_s
            prev_l = sig_l

    # open trade snapshot (if a position is still held after the last close)
    open_trade = None
    if cur_w != 0.0:
        open_trade = {
            "dir": int(dirn),
            "entry_ts": int(entry_ts),
            "entry_px": float(entry_px),
            "weight": float(abs(cur_w)),
            "entry_sd": float(entry_sd),
            "entry_td": float(entry_td),
            "initial_stop": float(entry_px * (1.0 - dirn * entry_sd)),
            "initial_tp": float(entry_px * (1.0 + dirn * entry_td)),
            "stop": float(stop_px),
            "tp": float(tp_px),
            "entry_i": int(entry_i),
            "hold_limit_bars": int(entry_hold),
            "rule": entry_rule or ("core_long" if dirn > 0 else "core_short"),
        }

    # Raw signals on the last two closed bars, for the UI checklist.
    last_ev = _signal_eval(
        float(C[-1]), float(r24[-1]), float(r48[-1]),
        float(e20_60[-1]), float(e20_240[-1]), float(e50_240[-1]), params,
    )
    if n >= 2:
        prev_ev = _signal_eval(
            float(C[-2]), float(r24[-2]), float(r48[-2]),
            float(e20_60[-2]), float(e20_240[-2]), float(e50_240[-2]), params,
        )
        prev_addon = _addon_eval(float(r3[-2]), float(r12[-2]), int(hour[-2]), params)
    else:
        prev_ev = {"sig_l": False, "sig_s": False}
        prev_addon = {"r3": False, "r12": False}

    long_closed, short_closed = _checklist(
        float(C[-1]),
        float(O[-1]),
        float(r24[-1]),
        float(r48[-1]),
        float(e20_60[-1]),
        float(e20_240[-1]),
        float(e50_240[-1]),
        float(r3[-1]),
        float(r12[-1]),
        int(hour[-1]),
        bool(prev_ev["sig_l"]),
        bool(prev_ev["sig_s"]),
        bool(prev_addon["r3"]),
        bool(prev_addon["r12"]),
        params,
        provisional=False,
        digits=price_digits,
    )

    chart_start = max(start_i, n - params.CHART_BARS)
    markers: list[dict[str, Any]] = []
    first_chart_ts = int(ts[chart_start])
    for tr in trades:
        if tr["entry_ts"] >= first_chart_ts:
            markers.append(
                {
                    "t": tr["entry_ts"],
                    "price": tr["entry_px"],
                    "type": "entry_long" if tr["dir"] > 0 else "entry_short",
                }
            )
        if tr["exit_ts"] >= first_chart_ts:
            markers.append(
                {
                    "t": tr["exit_ts"],
                    "price": tr["exit_px"],
                    "type": "exit_long" if tr["dir"] > 0 else "exit_short",
                }
            )

    closed_trades = trades
    wins = [t["return_pct"] for t in closed_trades if t["return_pct"] > 0]
    losses = [t["return_pct"] for t in closed_trades if t["return_pct"] <= 0]

    return {
        "n": n,
        "start_i": start_i,
        "ts": ts,
        "O": O,
        "H": H,
        "L": L,
        "C": C,
        "V": V,
        "hour": hour,
        "r3": r3,
        "r12": r12,
        "r24": r24,
        "r48": r48,
        "r3_mask": r3_mask,
        "r12_mask": r12_mask,
        "e20_60": e20_60,
        "e20_240": e20_240,
        "e50_240": e50_240,
        "h60": h60,
        "h240": h240,
        "state": {
            "pending": pending,
            "pending_sd": float(pending_sd),
            "pending_td": float(pending_td),
            "pending_hold": int(pending_hold),
            "pending_rule": pending_rule,
            "pending_reason": pending_reason,
            "cur_w": float(cur_w),
            "dirn": int(dirn),
            "last_exit_i": int(last_exit_i),
            "open_trade": open_trade,
            "prev_s": bool(prev_s),
            "prev_l": bool(prev_l),
            "last_sig_s": bool(last_ev["sig_s"]),
            "last_sig_l": bool(last_ev["sig_l"]),
            "prev_r3_ok": bool(prev_addon["r3"]),
            "prev_r12_ok": bool(prev_addon["r12"]),
        },
        "trades": closed_trades,
        "eq": float(eq),
        "checklist_closed": {"long": long_closed, "short": short_closed},
        "chart": {
            "start": chart_start,
            "ts": ts[chart_start:],
            "O": O[chart_start:],
            "H": H[chart_start:],
            "L": L[chart_start:],
            "C": C[chart_start:],
            "V": V[chart_start:],
            "ema1h": e20_60[chart_start:],
            "markers": markers,
        },
        "stats": {
            "n": len(closed_trades),
            "win_rate": (len(wins) / len(closed_trades) * 100.0) if closed_trades else 0.0,
            "avg_win": float(np.mean(wins)) if wins else 0.0,
            "avg_loss": float(np.mean(losses)) if losses else 0.0,
        },
    }


# --------------------------------------------------------------------------- #
# Backtest summary card (read from the verified engine run when available)
# --------------------------------------------------------------------------- #
_BACKTEST_CACHE: dict[str, Any] | None = None
_BACKTEST_RUN_ID = "20261225_190533_101_regimpp"
_BACKTEST_DEFAULTS = {
    "applies_to": "BTC-USDT",
    "run_id": _BACKTEST_RUN_ID,
    "period": "25/12/2025 → 24/12/2026",
    "total_return_pct": 33.54,
    "benchmark_return_pct": -43.87,
    "max_drawdown_pct": -11.28,
    "sharpe": 1.43,
    "profit_factor": 1.86,
    "trade_count": 119,
    "trades_per_day": 0.33,
    "win_rate_pct": 62.2,
    "avg_holding_hours": 5.5,
    "risk_pct": 2.0,
    "cost_per_side_pct": 0.15,
    "stop_pct": 2.0,
    "short_tp_pct": 1.5,
    "long_tp_pct": 2.0,
    "max_hold_hours": 6.0,
    "short_threshold_pct": 3.25,
    "long_r24_threshold_pct": 3.0,
    "long_r48_threshold_pct": 4.0,
    "r3_tp_pct": 0.6,
    "r3_sl_pct": 1.2,
    "r3_hold_hours": 2.0,
    "r12_tp_pct": 5.0,
    "r12_sl_pct": 5.0,
    "r12_hold_hours": 8.0,
    "bootstrap_prob_positive": 0.91,
    "walk_forward_positive": "4/4",
    "mc_p_value_sharpe": 0.197,
    "mc_p_value_max_dd": 0.194,
}


def backtest_summary() -> dict[str, Any]:
    global _BACKTEST_CACHE
    if _BACKTEST_CACHE is not None:
        return _BACKTEST_CACHE
    out = dict(_BACKTEST_DEFAULTS)
    artifacts = Path.home() / ".vibe-trading" / "runs" / _BACKTEST_RUN_ID / "artifacts"
    metrics = artifacts / "metrics.csv"
    try:
        if metrics.exists():
            row = pd.read_csv(metrics).iloc[0]
            tc = int(row["trade_count"])
            out.update(
                {
                    "total_return_pct": round(float(row["total_return"]) * 100.0, 2),
                    "benchmark_return_pct": round(float(row["benchmark_return"]) * 100.0, 2),
                    "max_drawdown_pct": round(float(row["max_drawdown"]) * 100.0, 2),
                    "sharpe": round(float(row["sharpe"]), 2),
                    "profit_factor": round(float(row["profit_factor"]), 2),
                    "trade_count": tc,
                    "trades_per_day": round(tc / 365.0, 2),
                    "win_rate_pct": round(float(row["win_rate"]) * 100.0, 1),
                    "avg_holding_hours": round(float(row["avg_holding_days"]) * 24.0, 1),
                }
            )
    except Exception:  # noqa: BLE001 - the card falls back to the recorded values
        pass
    try:
        import json as _json

        val_path = artifacts / "validation.json"
        if val_path.exists():
            val = _json.loads(val_path.read_text(encoding="utf-8"))
            mc = val.get("monte_carlo") or {}
            boot = val.get("bootstrap") or {}
            wf = val.get("walk_forward") or {}
            if "p_value_sharpe" in mc:
                out["mc_p_value_sharpe"] = round(float(mc["p_value_sharpe"]), 3)
            if "p_value_max_dd" in mc:
                out["mc_p_value_max_dd"] = round(float(mc["p_value_max_dd"]), 3)
            if "prob_positive" in boot:
                out["bootstrap_prob_positive"] = round(float(boot["prob_positive"]), 3)
            windows = wf.get("windows") if isinstance(wf, dict) else None
            if isinstance(windows, list) and windows:
                pos = sum(1 for w in windows if float(w.get("return", 0.0)) > 0)
                out["walk_forward_positive"] = f"{pos}/{len(windows)}"
    except Exception:  # noqa: BLE001 - keep defaults if validation artefact is absent
        pass
    _BACKTEST_CACHE = out
    return out


# --------------------------------------------------------------------------- #
# Live payload
# --------------------------------------------------------------------------- #
def _plan_for(
    sgn: int,
    entry_ref: float,
    weight: float = 1.0,
    params: type[Params] = Params,
    sd_pct: float | None = None,
    td_pct: float | None = None,
    rule: str | None = None,
    hold_bars: int | None = None,
) -> dict[str, Any]:
    if sd_pct is None:
        sd_pct = float(params.STOP)
    if td_pct is None:
        td_pct = float(params.SHORT_TP if sgn < 0 else params.LONG_TP)
    if hold_bars is None:
        hold_bars = int(params.MAX_HOLD)
    if rule is None:
        rule = "core_short" if sgn < 0 else "core_long"
    sd = entry_ref * sd_pct
    td = entry_ref * td_pct
    stop = entry_ref - sgn * sd
    tp = entry_ref + sgn * td
    return {
        "dir": int(sgn),
        "entry_ref": float(entry_ref),
        "stop": float(stop),
        "stop_dist": float(sd),
        "stop_dist_pct": float(sd_pct * 100.0),
        "tp": float(tp),
        "tp_dist": float(td),
        "tp_dist_pct": float(td_pct * 100.0),
        "rr": float(td_pct / sd_pct) if sd_pct > 0 else None,
        "weight_default": float(weight),
        "risk_pct": float(sd_pct * 100.0 * weight),
        "rule": rule,
        "rule_label": _RULE_LABELS.get(rule, rule),
        "hold_bars": int(hold_bars),
        "hold_hours": round(hold_bars * 5.0 / 60.0, 1),
    }


def build_payload(
    analysis: dict[str, Any],
    forming: dict[str, Any] | None,
    ticker: dict[str, Any] | None,
    now_ms: int,
    params: type[Params] = Params,
    symbol: str = "BTC-USDT",
    display: str = "BTC/USDT",
    source: str = "okx",
    decimals: int = 1,
    market_closed: bool = False,
) -> dict[str, Any]:
    """Combine the closed-bar analysis with the live forming candle + ticker."""
    ts: np.ndarray = analysis["ts"]
    O: np.ndarray = analysis["O"]
    H: np.ndarray = analysis["H"]
    L: np.ndarray = analysis["L"]
    C: np.ndarray = analysis["C"]
    V: np.ndarray = analysis["V"]
    hour: np.ndarray = analysis["hour"]
    r3: np.ndarray = analysis["r3"]
    r12: np.ndarray = analysis["r12"]
    r24: np.ndarray = analysis["r24"]
    r48: np.ndarray = analysis["r48"]
    e20_60: np.ndarray = analysis["e20_60"]
    e20_240: np.ndarray = analysis["e20_240"]
    e50_240: np.ndarray = analysis["e50_240"]
    n = len(C)

    last_closed_ts = int(ts[-1])
    last_closed_close_ms = last_closed_ts + BAR_MS

    # Live price: ticker last, else forming close, else last closed close
    live = float(C[-1])
    if forming and _finite(forming.get("c")) and forming["c"] > 0:
        live = float(forming["c"])
    if ticker and _finite(ticker.get("last")) and ticker["last"] > 0:
        live = float(ticker["last"])

    # Forming candle (or frozen last closed bar when the market is closed)
    synthetic = False
    if market_closed:
        f_ts = last_closed_ts
        f_o = float(O[-1])
        f_h = float(H[-1])
        f_l = float(L[-1])
        f_v = float(V[-1])
        next_close_ms = last_closed_close_ms
        seconds_to_close = 0.0
        progress_pct = 100.0
    elif forming and _finite(forming.get("ts")):
        f_ts = int(forming["ts"])
        f_o = float(forming["o"])
        f_h = max(float(forming["h"]), live)
        f_l = min(float(forming["l"]), live)
        f_v = float(forming.get("v", 0.0))
        if f_ts < last_closed_ts:
            f_ts = last_closed_ts + BAR_MS
        next_close_ms = f_ts + BAR_MS
        seconds_to_close = max(0.0, (next_close_ms - now_ms) / 1000.0)
        progress_pct = min(100.0, max(0.0, (1.0 - seconds_to_close / 300.0) * 100.0))
    else:
        synthetic = True
        f_ts = last_closed_ts + BAR_MS
        f_o = float(C[-1])
        f_h = max(float(C[-1]), live)
        f_l = min(float(C[-1]), live)
        f_v = 0.0
        next_close_ms = f_ts + BAR_MS
        seconds_to_close = max(0.0, (next_close_ms - now_ms) / 1000.0)
        progress_pct = min(100.0, max(0.0, (1.0 - seconds_to_close / 300.0) * 100.0))

    checklist_closed = analysis["checklist_closed"]
    st = analysis["state"]
    last_sig_l = bool(st.get("last_sig_l", False))
    last_sig_s = bool(st.get("last_sig_s", False))

    if market_closed:
        # No live candle: use the features of the last closed bar everywhere.
        r3_f = float(r3[-1])
        r12_f = float(r12[-1])
        r24_f = float(r24[-1])
        r48_f = float(r48[-1])
        hour_f = int(hour[-1])
        e20_60_f = float(e20_60[-1])
        e20_240_f = float(e20_240[-1])
        e50_240_f = float(e50_240[-1])
        f60_end = _prev_group_end(analysis["h60"])
        f240_end = _prev_group_end(analysis["h240"])
        long_f = checklist_closed["long"]
        short_f = checklist_closed["short"]
        long_f_count = sum(1 for x in long_f if x["ok"])
        short_f_count = sum(1 for x in short_f if x["ok"])
        long_f_ready = _checklist_ready(long_f)
        short_f_ready = _checklist_ready(short_f)
    else:
        # Causal HTF context for the forming bar
        f60, f60_end = _htf_for_ts(analysis["h60"], 60, f_ts)
        f240, f240_end = _htf_for_ts(analysis["h240"], 240, f_ts)

        e20_60_f = f60.get("ema20", float("nan"))
        e20_240_f = f240.get("ema20", float("nan"))
        e50_240_f = f240.get("ema50", float("nan"))
        r3_f = live / float(C[-params.R3_LOOKBACK]) - 1.0 if n >= params.R3_LOOKBACK else float("nan")
        r12_f = live / float(C[-params.R12_LOOKBACK]) - 1.0 if n >= params.R12_LOOKBACK else float("nan")
        r24_f = live / float(C[-24]) - 1.0 if n >= 24 else float("nan")
        r48_f = live / float(C[-48]) - 1.0 if n >= 48 else float("nan")
        hour_f = int((f_ts // 3_600_000) % 24)

        long_f, short_f = _checklist(
            live, f_o, r24_f, r48_f, e20_60_f, e20_240_f, e50_240_f,
            r3_f, r12_f, hour_f,
            last_sig_l, last_sig_s,
            bool(st.get("prev_r3_ok", False)), bool(st.get("prev_r12_ok", False)),
            params, provisional=True, digits=decimals,
        )
        long_f_count = sum(1 for x in long_f if x["ok"])
        short_f_count = sum(1 for x in short_f if x["ok"])
        long_f_ready = _checklist_ready(long_f)
        short_f_ready = _checklist_ready(short_f)

    long_c_count = sum(1 for x in checklist_closed["long"] if x["ok"])
    short_c_count = sum(1 for x in checklist_closed["short"] if x["ok"])
    long_c_ready = _checklist_ready(checklist_closed["long"])
    short_c_ready = _checklist_ready(checklist_closed["short"])

    pending = st["pending"]
    cur_w = st["cur_w"]
    dirn = st["dirn"]
    pending_sd = st["pending_sd"]
    pending_td = st["pending_td"]
    pending_hold = int(st.get("pending_hold", params.MAX_HOLD))
    pending_rule = st.get("pending_rule")
    pending_reason = st["pending_reason"]
    open_trade = st["open_trade"]

    # Hypothetical plan for both sides at the current live price
    hypothetical = {
        "long": _plan_for(1, live, params.MAX_W, params),
        "short": _plan_for(-1, live, params.MAX_W, params),
    }

    # Position details (live mark-to-market)
    def position_payload() -> dict[str, Any] | None:
        if open_trade is None:
            return None
        d = int(open_trade["dir"])
        ep = float(open_trade["entry_px"])
        weight = float(open_trade["weight"])
        sd = float(open_trade["entry_sd"])
        td = float(open_trade.get("entry_td", 0.0))
        stop = float(open_trade["stop"])
        tp = float(open_trade["tp"])
        unreal_pct = d * (live - ep) / ep * 100.0 if ep > 0 else 0.0
        hold_bars = (n - 1) - int(open_trade["entry_i"])
        limit_bars = int(open_trade.get("hold_limit_bars", params.MAX_HOLD))
        entry_ms = int(open_trade["entry_ts"])
        max_hold_until_ms = entry_ms + limit_bars * BAR_MS
        stop_dist_pct = (live - stop) / live * 100.0 * d if live > 0 else 0.0
        tp_dist_pct = (tp - live) * d / live * 100.0 if live > 0 else 0.0
        rule = open_trade.get("rule") or ("core_long" if d > 0 else "core_short")
        return {
            "dir": d,
            "entry_price": ep,
            "entry_time": iso_ms(entry_ms),
            "weight": weight,
            "initial_stop": float(open_trade["initial_stop"]),
            "initial_tp": float(open_trade.get("initial_tp", tp)),
            "stop": stop,
            "tp": tp,
            "rr": float((td / sd) if sd > 0 else 0.0),
            "stop_pct": float(sd * 100.0 * weight),
            "sl_pct": float(sd * 100.0),
            "tp_pct": float(td * 100.0),
            "hold_bars": int(hold_bars),
            "hold_hours": round(hold_bars * 5.0 / 60.0, 2),
            "max_hold_bars": limit_bars,
            "max_hold_until": iso_ms(max_hold_until_ms),
            "max_hold_remaining_h": round(max(0.0, (max_hold_until_ms - now_ms) / 3_600_000.0), 1),
            "unrealized_pct": unreal_pct,
            "unrealized_weighted_pct": unreal_pct * weight,
            "stop_distance_pct": stop_dist_pct,
            "tp_distance_pct": tp_dist_pct,
            "live_stop_hit": bool((d > 0 and live <= stop) or (d < 0 and live >= stop)),
            "live_tp_hit": bool((d > 0 and live >= tp) or (d < 0 and live <= tp)),
            "rule": rule,
            "rule_label": _RULE_LABELS.get(rule, rule),
        }

    # Decision state
    position = None
    plan = None
    exit_reason = None
    signal_time = iso_ms(last_closed_close_ms)
    reason = ""

    if pending is not None and pending == 0.0 and cur_w != 0.0:
        action = "EXIT_LONG" if dirn > 0 else "EXIT_SHORT"
        side = "LONG" if dirn > 0 else "SHORT"
        headline = "SORTIR"
        tone = "warn"
        position = position_payload()
        exit_reason = pending_reason or "signal"
        ot = open_trade or {}
        exit_rule = ot.get("rule") or ("core_long" if dirn > 0 else "core_short")
        exit_sd = float(ot.get("entry_sd", params.STOP))
        exit_td = float(ot.get("entry_td", params.SHORT_TP if dirn < 0 else params.LONG_TP))
        exit_hold = int(ot.get("hold_limit_bars", params.MAX_HOLD))
        if exit_reason == "stop":
            reason = f"Stop fixe ({_fmt_pct(exit_sd, 2)}) touché à la clôture de la dernière bougie 5m."
        elif exit_reason == "tp":
            reason = f"Take profit ({_fmt_pct(exit_td, 2)}) atteint à la clôture de la dernière bougie 5m."
        elif exit_reason == "time":
            reason = (
                f"Durée maximale atteinte ({exit_hold} bougies, {_hours_label(exit_hold)}). "
                f"Règle : {_RULE_LABELS.get(exit_rule, exit_rule)}."
            )
        else:
            reason = "Signal de sortie émis."
    elif pending is not None and pending != 0.0 and cur_w == 0.0:
        sgn = 1 if pending > 0 else -1
        action = "ENTER_LONG" if sgn > 0 else "ENTER_SHORT"
        side = "LONG" if sgn > 0 else "SHORT"
        headline = "ACHETER" if sgn > 0 else "VENDRE"
        tone = "long" if sgn > 0 else "short"
        entry_ref = f_o if (not synthetic and not market_closed) else live
        enter_rule = pending_rule or ("core_long" if sgn > 0 else "core_short")
        plan = _plan_for(
            sgn,
            entry_ref,
            abs(pending),
            params,
            sd_pct=pending_sd,
            td_pct=pending_td,
            rule=enter_rule,
            hold_bars=pending_hold,
        )
        r24_txt = _fmt_pct(float(r24[-1]), 2, True)
        r48_txt = _fmt_pct(float(r48[-1]), 2, True)
        r3_txt = _fmt_pct(float(r3[-1]), 2, True)
        r12_txt = _fmt_pct(float(r12[-1]), 2, True)
        hour_txt = f"{int(hour[-1]):02d} h UTC"
        if enter_rule == "r3":
            reason = (
                f"Add-on r3 : r3 = {r3_txt} sur 3 bougies (15 min) à {hour_txt}, front montant. "
                f"TP {_fmt_pct(params.R3_TP, 2)} · SL {_fmt_pct(params.R3_SL, 2)} · "
                f"durée max {params.R3_HOLD} bougies ({_hours_label(params.R3_HOLD)})."
            )
        elif enter_rule == "r12":
            reason = (
                f"Add-on r12 : r12 = {r12_txt} sur 12 bougies (1 h) à {hour_txt}, front montant. "
                f"TP {_fmt_pct(params.R12_TP, 2)} · SL {_fmt_pct(params.R12_SL, 2)} · "
                f"durée max {params.R12_HOLD} bougies ({_hours_label(params.R12_HOLD)})."
            )
        elif sgn > 0:
            reason = (
                "Signal validé à la clôture : régime 4H haussier, cours > EMA20 1H, "
                f"impulsion r24 = {r24_txt} (seuil {_fmt_pct(params.LONG_R24_THRESHOLD, 2)}) ou "
                f"r48 = {r48_txt} (seuil {_fmt_pct(params.LONG_R48_THRESHOLD, 2)}). "
                f"TP {_fmt_pct(params.LONG_TP, 2)} · SL {_fmt_pct(params.STOP, 2)}."
            )
        else:
            reason = (
                "Signal validé à la clôture : régime 4H baissier, cours < EMA20 1H, "
                f"impulsion r24 = {r24_txt} (seuil {_fmt_pct(params.SHORT_THRESHOLD, 2)}). "
                f"TP {_fmt_pct(params.SHORT_TP, 2)} · SL {_fmt_pct(params.STOP, 2)}."
            )
    elif cur_w != 0.0:
        action = "HOLD_LONG" if dirn > 0 else "HOLD_SHORT"
        side = "LONG" if dirn > 0 else "SHORT"
        headline = "CONSERVER"
        tone = "long" if dirn > 0 else "short"
        position = position_payload()
        if position:
            reason = (
                f"Position {_RULE_LABELS.get(position['rule'], position['rule'])} ouverte le "
                f"{position['entry_time']} à {_fmt(position['entry_price'], decimals)}. "
                f"Stop fixe {_fmt(position['stop'], decimals)} · take profit {_fmt(position['tp'], decimals)} "
                f"(SL {_fmt_pct(position['sl_pct'] / 100.0, 2)} / TP {_fmt_pct(position['tp_pct'] / 100.0, 2)}, "
                f"durée max {_hours_label(position['max_hold_bars'])})."
            )
    else:
        action = "WAIT"
        side = None
        headline = "ATTENDRE"
        tone = "wait"
        reason = (
            f"Aucune condition complète sur la dernière bougie clôturée : "
            f"LONG {long_c_count}/{len(checklist_closed['long'])} · "
            f"SHORT {short_c_count}/{len(checklist_closed['short'])}. "
            f"Cœur : short r24 ≥ {_fmt_pct(params.SHORT_THRESHOLD, 2)} · "
            f"long r24 ≥ {_fmt_pct(params.LONG_R24_THRESHOLD, 2)} ou "
            f"r48 ≥ {_fmt_pct(params.LONG_R48_THRESHOLD, 2)}. "
            f"Add-ons long : r3 ≤ {_fmt_pct(-params.R3_THRESHOLD, 2, True)} "
            f"({params.R3_HOUR_START:02d}–{params.R3_HOUR_END:02d} h UTC) · "
            f"r12 ≤ {_fmt_pct(-params.R12_THRESHOLD, 2, True)} "
            f"({params.R12_HOUR_START:02d}–{params.R12_HOUR_END:02d} h UTC)."
        )

    # Timeframes panel (values effective for the forming bar)
    ev_live = _signal_eval(
        live, r24_f, r48_f, e20_60_f, e20_240_f, e50_240_f, params
    )

    def bias_regime() -> str:
        if not (_finite(e20_240_f) and _finite(e50_240_f)):
            return "neutral"
        if live > e50_240_f and e20_240_f > e50_240_f:
            return "up"
        if live < e50_240_f and e20_240_f < e50_240_f:
            return "down"
        return "neutral"

    def bias_1h() -> str:
        if not _finite(e20_60_f):
            return "neutral"
        if live > e20_60_f:
            return "up"
        if live < e20_60_f:
            return "down"
        return "neutral"

    if ev_live["sig_s"]:
        tf5_bias, tf5_state, tf5_tone = "down", "Impulsion baissière", "short"
    elif ev_live["sig_l"]:
        tf5_bias, tf5_state, tf5_tone = "up", "Impulsion haussière", "long"
    else:
        tf5_bias, tf5_state, tf5_tone = "neutral", "Pas d'impulsion", "neutral"

    timeframes = {
        "4h": {
            "label": "4H",
            "role": "Régime de tendance",
            "bias": bias_regime(),
            "ema20": e20_240_f if _finite(e20_240_f) else None,
            "ema50": e50_240_f if _finite(e50_240_f) else None,
            "as_of": iso_ms(f240_end),
            "detail": (
                f"EMA20 {_fmt(e20_240_f, decimals)} · EMA50 {_fmt(e50_240_f, decimals)}"
                if _finite(e50_240_f)
                else "Données insuffisantes"
            ),
        },
        "1h": {
            "label": "1H",
            "role": "Filtre EMA20",
            "bias": bias_1h(),
            "ema20": e20_60_f if _finite(e20_60_f) else None,
            "as_of": iso_ms(f60_end),
            "detail": (
                f"EMA20 {_fmt(e20_60_f, decimals)} · cours {_fmt(live, decimals)}"
                if _finite(e20_60_f)
                else "Données insuffisantes"
            ),
        },
        "5m": {
            "label": "5m",
            "role": "Impulsion r24 / r48 · add-ons r3 / r12",
            "bias": tf5_bias,
            "state_label": tf5_state,
            "tone": tf5_tone,
            "r3": r3_f if _finite(r3_f) else None,
            "r12": r12_f if _finite(r12_f) else None,
            "r24": r24_f if _finite(r24_f) else None,
            "r48": r48_f if _finite(r48_f) else None,
            "as_of": iso_ms(f_ts),
            "detail": (
                f"r24 {_fmt_pct(r24_f, 2, True)} · r48 {_fmt_pct(r48_f, 2, True)} · "
                f"r3 {_fmt_pct(r3_f, 2, True)} · r12 {_fmt_pct(r12_f, 2, True)} · "
                f"prix {_fmt(live, decimals)}"
            ),
        },
    }

    # Price block (ticker or 24h fallback from bars)
    if ticker and _finite(ticker.get("last")):
        price_block = {
            "last": live,
            "change24h_pct": float(ticker.get("change24h_pct", 0.0)),
            "high24h": float(ticker.get("high24h", 0.0)),
            "low24h": float(ticker.get("low24h", 0.0)),
            "vol24h": float(ticker.get("vol24h", 0.0)),
            "ts": iso_ms(ticker.get("ts", now_ms)),
        }
    else:
        back = min(n - 1, 288)
        ref = float(C[-1 - back]) if back > 0 else float(C[0])
        price_block = {
            "last": live,
            "change24h_pct": (live / ref - 1.0) * 100.0 if ref > 0 else 0.0,
            "high24h": float(np.max(H[-back:])) if back > 0 else live,
            "low24h": float(np.min(L[-back:])) if back > 0 else live,
            "vol24h": float(np.sum(V[-back:])) if back > 0 else 0.0,
            "ts": iso_ms(now_ms),
        }

    # Chart series (closed bars + forming bar)
    chart = analysis["chart"]
    bars_out: list[dict[str, Any]] = []
    ema_out: list[float | None] = []
    for j in range(len(chart["ts"])):
        bars_out.append(
            {
                "t": int(chart["ts"][j]),
                "o": float(chart["O"][j]),
                "h": float(chart["H"][j]),
                "l": float(chart["L"][j]),
                "c": float(chart["C"][j]),
                "v": float(chart["V"][j]),
            }
        )
        ev = float(chart["ema1h"][j])
        ema_out.append(ev if _finite(ev) else None)
    if not market_closed:
        bars_out.append(
            {"t": int(f_ts), "o": f_o, "h": f_h, "l": f_l, "c": live, "v": f_v, "forming": True}
        )
        ema_out.append(e20_60_f if _finite(e20_60_f) else None)

    # Journal (recent trades + open trade)
    def _exit_label(reason: str, hold_limit_bars: int) -> str:
        if reason == "stop":
            return "Stop fixe"
        if reason == "tp":
            return "Take profit"
        if reason == "time":
            return f"Durée {_hours_label(hold_limit_bars)}"
        return "Signal"

    journal_trades: list[dict[str, Any]] = []
    for tr in reversed(analysis["trades"][-12:]):
        tr_rule = tr.get("rule") or ("core_long" if int(tr["dir"]) > 0 else "core_short")
        tr_limit = int(tr.get("hold_limit_bars", params.MAX_HOLD))
        journal_trades.append(
            {
                "dir": int(tr["dir"]),
                "entry_time": iso_ms(tr["entry_ts"]),
                "exit_time": iso_ms(tr["exit_ts"]),
                "entry_price": float(tr["entry_px"]),
                "exit_price": float(tr["exit_px"]),
                "return_pct": float(tr["return_pct"]),
                "weight": float(tr["weight"]),
                "holding_hours": round(float(tr["holding_bars"]) * 5.0 / 60.0, 1),
                "reason": tr["reason"],
                "reason_label": _exit_label(tr["reason"], tr_limit),
                "rule": tr_rule,
                "rule_label": _RULE_SHORT.get(tr_rule, tr_rule),
                "open": False,
            }
        )
    if open_trade is not None:
        d = int(open_trade["dir"])
        ep = float(open_trade["entry_px"])
        ot_rule = open_trade.get("rule") or ("core_long" if d > 0 else "core_short")
        journal_trades.insert(
            0,
            {
                "dir": d,
                "entry_time": iso_ms(open_trade["entry_ts"]),
                "exit_time": None,
                "entry_price": ep,
                "exit_price": live,
                "return_pct": d * (live - ep) / ep * 100.0,
                "weight": float(open_trade["weight"]),
                "holding_hours": round(((n - 1) - int(open_trade["entry_i"])) * 5.0 / 60.0, 1),
                "reason": "open",
                "reason_label": "Ouverte",
                "rule": ot_rule,
                "rule_label": _RULE_SHORT.get(ot_rule, ot_rule),
                "open": True,
            },
        )
    journal_trades = journal_trades[:12]

    window_days = round((int(ts[-1]) - int(ts[analysis["start_i"]])) / DAY_MS, 1)
    journal = {
        "window_days": window_days,
        "window_return_pct": (analysis["eq"] - 1.0) * 100.0,
        "trades": journal_trades,
        "stats": analysis["stats"],
    }

    payload: dict[str, Any] = {
        "ok": True,
        "symbol": symbol,
        "meta": {
            "symbol": symbol,
            "display": display,
            "source": source,
            "decimals": int(decimals),
            "market_closed": bool(market_closed),
        },
        "market": {
            "closed": bool(market_closed),
            "last_data": iso_ms(last_closed_close_ms),
        },
        "server_time": iso_ms(now_ms),
        "clock": {
            "last_closed_open": iso_ms(last_closed_ts),
            "last_closed_close": iso_ms(last_closed_close_ms),
            "forming_open": iso_ms(f_ts),
            "forming_synthetic": synthetic,
            "next_close": iso_ms(next_close_ms),
            "seconds_to_close": seconds_to_close,
            "progress_pct": progress_pct,
            "market_closed": bool(market_closed),
        },
        "price": price_block,
        "params": {
            "name": params.NAME,
            "max_w": params.MAX_W,
            "cooldown_bars": params.COOLDOWN,
            "max_hold_bars": params.MAX_HOLD,
            "max_hold_hours": round(params.MAX_HOLD * 5.0 / 60.0, 1),
            "short_lookback": params.SHORT_LOOKBACK,
            "short_threshold_pct": round(params.SHORT_THRESHOLD * 100.0, 2),
            "long_r24_threshold_pct": round(params.LONG_R24_THRESHOLD * 100.0, 2),
            "long_r48_threshold_pct": round(params.LONG_R48_THRESHOLD * 100.0, 2),
            "stop_pct": round(params.STOP * 100.0, 2),
            "short_tp_pct": round(params.SHORT_TP * 100.0, 2),
            "long_tp_pct": round(params.LONG_TP * 100.0, 2),
            "risk_pct": round(params.STOP * 100.0 * params.MAX_W, 2),
            "addons": {
                "r3": {
                    "lookback_bars": params.R3_LOOKBACK,
                    "threshold_pct": round(-params.R3_THRESHOLD * 100.0, 2),
                    "hour_start": params.R3_HOUR_START,
                    "hour_end": params.R3_HOUR_END,
                    "tp_pct": round(params.R3_TP * 100.0, 2),
                    "sl_pct": round(params.R3_SL * 100.0, 2),
                    "hold_bars": int(params.R3_HOLD),
                    "hold_hours": round(params.R3_HOLD * 5.0 / 60.0, 1),
                },
                "r12": {
                    "lookback_bars": params.R12_LOOKBACK,
                    "threshold_pct": round(-params.R12_THRESHOLD * 100.0, 2),
                    "hour_start": params.R12_HOUR_START,
                    "hour_end": params.R12_HOUR_END,
                    "tp_pct": round(params.R12_TP * 100.0, 2),
                    "sl_pct": round(params.R12_SL * 100.0, 2),
                    "hold_bars": int(params.R12_HOLD),
                    "hold_hours": round(params.R12_HOLD * 5.0 / 60.0, 1),
                },
            },
        },
        "state": {
            "action": action,
            "headline": headline,
            "side": side,
            "tone": tone,
            "reason": reason,
            "signal_time": signal_time,
            "as_of": iso_ms(last_closed_close_ms),
            "exit_reason": exit_reason,
            "position": position,
            "plan": plan,
            "hypothetical": hypothetical,
            "counts": {
                "closed_long": long_c_count,
                "closed_long_total": len(checklist_closed["long"]),
                "closed_short": short_c_count,
                "closed_short_total": len(checklist_closed["short"]),
                "forming_long": long_f_count,
                "forming_long_total": len(long_f),
                "forming_short": short_f_count,
                "forming_short_total": len(short_f),
                "closed_long_ready": long_c_ready,
                "closed_short_ready": short_c_ready,
            },
        },
        "checklist": {
            "closed": checklist_closed,
            "forming": {
                "long": long_f,
                "short": short_f,
                "long_count": long_f_count,
                "short_count": short_f_count,
                "long_total": len(long_f),
                "short_total": len(short_f),
                "long_ready": long_f_ready,
                "short_ready": short_f_ready,
                "closed_long_ready": long_c_ready,
                "closed_short_ready": short_c_ready,
            },
        },
        "forming": {
            "ts": iso_ms(f_ts),
            "open": f_o,
            "high": f_h,
            "low": f_l,
            "close": live,
            "volume": f_v,
            "synthetic": synthetic,
            "market_closed": bool(market_closed),
            "long_ready": long_f_ready,
            "short_ready": short_f_ready,
            "long_count": long_f_count,
            "short_count": short_f_count,
            "long_total": len(long_f),
            "short_total": len(short_f),
            "r3": r3_f if _finite(r3_f) else None,
            "r12": r12_f if _finite(r12_f) else None,
            "r24": r24_f if _finite(r24_f) else None,
            "r48": r48_f if _finite(r48_f) else None,
        },
        "timeframes": timeframes,
        "chart": {
            "tf": "5m",
            "bars": bars_out,
            "ema1h": ema_out,
            "markers": chart["markers"],
        },
        "journal": journal,
        "backtest": backtest_summary(),
    }
    return _clean(payload)
