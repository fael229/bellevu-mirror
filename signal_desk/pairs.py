"""Forex pair universe (Yahoo Finance symbols) + optional crypto market."""

from __future__ import annotations

from typing import Any

# Code -> group. Every code becomes ``<CODE>=X`` on Yahoo Finance.
_FX_GROUPS: list[tuple[str, list[str]]] = [
    (
        "Majeures",
        [
            "EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "NZDUSD", "USDCAD",
        ],
    ),
    (
        "Croisements",
        [
            "EURGBP", "EURJPY", "EURCHF", "EURAUD", "EURNZD", "EURCAD",
            "GBPJPY", "GBPCHF", "GBPAUD", "GBPNZD", "GBPCAD",
            "AUDJPY", "NZDJPY", "CADJPY", "CHFJPY",
            "AUDNZD", "AUDCAD", "AUDCHF", "NZDCAD", "NZDCHF", "CADCHF",
        ],
    ),
    (
        "Scandinaves & Europe",
        [
            "USDNOK", "USDSEK", "USDDKK",
            "EURNOK", "EURSEK", "EURPLN", "EURHUF", "EURCZK",
            "GBPNOK", "GBPSEK", "GBPPLN",
            "CHFNOK", "CHFSEK", "CADNOK", "CADSEK",
            "NOKDKK", "SEKDKK", "NOKSEK", "SEKNOK",
            "PLNJPY", "HUFJPY", "CZKJPY",
        ],
    ),
    (
        "Asie-Pacifique",
        [
            "USDSGD", "USDHKD", "USDTHB", "USDINR", "USDCNH", "USDKRW",
            "USDTWD", "USDPHP", "USDIDR", "USDILS",
            "EURHKD", "GBPHKD", "EURCNH", "GBPCNH", "AUDCNH", "CADCNH",
            "SGDJPY", "HKDJPY", "SGDCHF", "SGDHKD", "HKDCNH", "CNHJPY",
        ],
    ),
    (
        "Exotiques",
        [
            "USDTRY", "USDZAR", "USDMXN", "USDPLN", "USDHUF", "USDCZK",
            "USDBRL", "USDSAR", "USDRUB", "EURRUB",
            "USDCOP", "USDPEN", "USDPKR", "USDBDT", "USDEGP", "USDDZD",
            "EURTRY", "EURZAR", "EURBRL", "EURILS",
            "GBPTRY", "GBPZAR", "GBPBRL",
            "TRYJPY", "ZARJPY", "MXNJPY",
        ],
    ),
]


def _decimals(quote: str, price: float | None = None) -> int:
    if quote == "JPY":
        return 3
    if price is not None and price > 0:
        if price >= 1000:
            return 2
        if price >= 100:
            return 3
        if price >= 10:
            return 4
        return 5
    return 5 if quote != "JPY" else 3


def _label(code: str) -> str:
    return f"{code[:3]}/{code[3:]}"


FX_PAIRS: list[dict[str, Any]] = []
_seen: set[str] = set()
for _group, _codes in _FX_GROUPS:
    for _code in _codes:
        if _code in _seen:
            continue
        _seen.add(_code)
        FX_PAIRS.append(
            {
                "symbol": f"{_code}=X",
                "code": _code,
                "label": _label(_code),
                "base": _code[:3],
                "quote": _code[3:],
                "group": _group,
                "source": "yahoo",
                "decimals": _decimals(_code[3:]),
            }
        )

CRYPTO_PAIRS: list[dict[str, Any]] = [
    {
        "symbol": "BTC-USDT",
        "code": "BTCUSDT",
        "label": "BTC/USDT",
        "base": "BTC",
        "quote": "USDT",
        "group": "Crypto",
        "source": "okx",
        "decimals": 1,
    }
]

ALL_PAIRS: list[dict[str, Any]] = FX_PAIRS + CRYPTO_PAIRS
PAIRS_BY_SYMBOL: dict[str, dict[str, Any]] = {p["symbol"]: p for p in ALL_PAIRS}
DEFAULT_SYMBOL = "EURUSD=X"


def get_pair(symbol: str) -> dict[str, Any] | None:
    return PAIRS_BY_SYMBOL.get(symbol)


def decimals_for(symbol: str, price: float | None = None) -> int:
    meta = PAIRS_BY_SYMBOL.get(symbol)
    if meta is None:
        return 2
    if meta["source"] == "okx":
        return int(meta["decimals"])
    return _decimals(meta["quote"], price)
