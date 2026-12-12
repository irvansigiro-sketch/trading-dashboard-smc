from __future__ import annotations

import asyncio
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import ccxt
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from smartmoneyconcepts import smc

BASE_DIR = Path(__file__).resolve().parent
WIB_TZ = timezone(timedelta(hours=7))

PAIR_CONFIG: dict[str, dict[str, Any]] = {
    "BTC/USDT": {
        "symbol": "BTC/USDT",
        "short": "BTC",
        "subtitle": "Bitcoin",
        "price_decimals": 2,
        "vol_decimals": 4,
        "min_tick": 0.01,
    },
    "ETH/USDT": {
        "symbol": "ETH/USDT",
        "short": "ETH",
        "subtitle": "Ethereum",
        "price_decimals": 2,
        "vol_decimals": 3,
        "min_tick": 0.01,
    },
    "PAXG/USDT": {
        "symbol": "PAXG/USDT",
        "short": "PAXG",
        "subtitle": "Gold · XAU/USD",
        "price_decimals": 2,
        "vol_decimals": 4,
        "min_tick": 0.01,
    },
}
SUPPORTED_PAIRS = list(PAIR_CONFIG.keys())
DEFAULT_SYMBOL = "BTC/USDT"

TIMEFRAMES = ["5m", "15m", "30m", "1h", "4h", "1d"]
BOT_TIMEFRAMES = ["15m", "30m", "1h", "4h", "1d"]  # Minimal 15m untuk bot Telegram

TF_CONFIG: dict[str, dict[str, int]] = {
    "5m": {"limit": 180, "swing_len": 6, "max_age_sec": 700},
    "15m": {"limit": 180, "swing_len": 5, "max_age_sec": 2100},
    "30m": {"limit": 180, "swing_len": 5, "max_age_sec": 4200},
    "1h": {"limit": 180, "swing_len": 5, "max_age_sec": 7200},
    "4h": {"limit": 180, "swing_len": 5, "max_age_sec": 21600},
    "1d": {"limit": 150, "swing_len": 5, "max_age_sec": 129600},
}

CACHE_TTL_SEC = 8.0
ALERT_COOLDOWN_SEC = 120.0

logger = logging.getLogger("smc_bot")
logging.basicConfig(level=logging.INFO)

# Isolated per-pair state, cache, and alert cooldowns
_seen_signal_keys: dict[str, set[tuple[str, str, str, int]]] = {s: set() for s in SUPPORTED_PAIRS}
_bot_seeded: dict[str, bool] = {s: False for s in SUPPORTED_PAIRS}
_alert_cooldowns: dict[tuple[str, str, str], float] = {}
_enabled_bot_pairs: set[str] = set(SUPPORTED_PAIRS)
_dashboard_cache: dict[str, dict[str, Any]] = {}
_latest_pair_prices: dict[str, dict[str, Any]] = {}
_state_lock = threading.Lock()
_markets_lock = threading.Lock()
_markets_loaded = False
_tg_update_offset: int | None = None


def _create_exchange() -> ccxt.binance:
    """Create a public (no API key) Binance spot client via Binance's official public data mirror."""
    return ccxt.binance(
        {
            "enableRateLimit": True,
            "timeout": 15000,
            "options": {
                "defaultType": "spot",
                "fetchMarkets": {"types": ["spot"]},
            },
            "urls": {
                "api": {
                    "public": "https://data-api.binance.vision/api/v3",
                    "private": "https://data-api.binance.vision/api/v3",
                }
            },
        }
    )


exchange = _create_exchange()


def _ensure_markets() -> None:
    global _markets_loaded
    if _markets_loaded:
        return
    with _markets_lock:
        if not _markets_loaded:
            exchange.load_markets()
            _markets_loaded = True


def _validate_symbol(symbol: str) -> str:
    norm = symbol.strip().upper()
    if norm not in PAIR_CONFIG:
        raise HTTPException(
            status_code=400,
            detail=f"Pair '{symbol}' tidak didukung. Pilihan: {', '.join(SUPPORTED_PAIRS)}",
        )
    return norm


def _get_telegram_creds() -> tuple[str, str]:
    return (
        os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        os.getenv("TELEGRAM_CHAT_ID", "").strip(),
    )


def format_utc(ts_sec: int) -> str:
    return datetime.fromtimestamp(ts_sec, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def format_wib(ts_sec: int) -> str:
    return datetime.fromtimestamp(ts_sec, tz=WIB_TZ).strftime("%d %b %H:%M WIB")


def format_price(value: float | None, symbol: str) -> str:
    if value is None:
        return "-"
    dec = PAIR_CONFIG[symbol]["price_decimals"]
    return f"{value:,.{dec}f}"


def _build_pair_keyboard() -> dict[str, Any]:
    with _state_lock:
        enabled = set(_enabled_bot_pairs)
    rows: list[list[dict[str, str]]] = []
    for sym in SUPPORTED_PAIRS:
        meta = PAIR_CONFIG[sym]
        mark = "✅" if sym in enabled else "⬜"
        text = f"{mark} {meta['symbol']} ({meta['subtitle']})"
        rows.append([{"text": text, "callback_data": f"toggle_pair:{sym}"}])
    rows.append([{"text": "✅ Aktifkan Semua Pair", "callback_data": "toggle_pair:ALL"}])
    return {"inline_keyboard": rows}


def send_telegram_message(
    text: str,
    chat_id_override: str | None = None,
    reply_markup: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    token, default_chat_id = _get_telegram_creds()
    chat_id = (chat_id_override or default_chat_id).strip()
    if not token or not chat_id:
        return False, "TELEGRAM_BOT_TOKEN atau TELEGRAM_CHAT_ID belum diisi."
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload: dict[str, Any] = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    try:
        resp = requests.post(url, json=payload, timeout=10)
        if resp.status_code == 200:
            return True, "OK"
        return False, f"HTTP {resp.status_code}: {resp.text}"
    except Exception as exc:
        return False, str(exc)


def format_signal_telegram(sig: dict[str, Any]) -> str:
    symbol = sig.get("symbol", DEFAULT_SYMBOL)
    meta = PAIR_CONFIG.get(symbol, PAIR_CONFIG[DEFAULT_SYMBOL])
    pair_title = f"{meta['symbol']} ({meta['subtitle']})" if symbol == "PAXG/USDT" else meta["symbol"]
    icon = "🟢" if sig.get("direction") == "LONG" else "🔴"

    lines = [
        f"{icon} <b>SINYAL {sig.get('direction')} — {pair_title}</b>",
        f"⏱ Timeframe: <b>{sig.get('timeframe')}</b>",
        f"📊 Indikator: <b>{sig.get('indicator')}</b>",
        f"🎯 Entry: <code>{format_price(sig.get('entry'), symbol)}</code>",
    ]
    if sig.get("sl") is not None:
        lines.append(f"🛑 Stop Loss: <code>{format_price(sig.get('sl'), symbol)}</code>")
    if sig.get("tp1") is not None:
        lines.append(f"✅ TP1: <code>{format_price(sig.get('tp1'), symbol)}</code>")
    if sig.get("tp2") is not None:
        lines.append(f"✅ TP2: <code>{format_price(sig.get('tp2'), symbol)}</code>")
    if sig.get("tp3") is not None:
        lines.append(f"✅ TP3: <code>{format_price(sig.get('tp3'), symbol)}</code>")
    if sig.get("note"):
        lines.append(f"📝 Info: {sig['note']}")
    lines.append(f"🕒 Waktu: {sig.get('time_wib', sig.get('time_str', '-'))}")
    return "\n".join(lines)


def _is_signal_fresh(sig: dict[str, Any], now_ts: int) -> bool:
    """Only allow truly recent signals (prevent rolling-window historical candles from firing)."""
    tf = sig.get("timeframe", "")
    if tf not in BOT_TIMEFRAMES:
        return False
    sig_time = int(sig.get("time", 0))
    age_sec = now_ts - sig_time
    if age_sec < 0:
        return False
    return age_sec <= TF_CONFIG[tf]["max_age_sec"]


def fetch_ohlcv_df(symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    """Fetch OHLCV candles from Binance using ccxt and return a clean DataFrame."""
    _ensure_markets()
    rows = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    if not rows:
        raise RuntimeError(f"Empty OHLCV response for {symbol} {timeframe}")

    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["time"] = (df["timestamp"] // 1000).astype(int)
    return df.reset_index(drop=True)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def df_to_candles(df: pd.DataFrame, symbol: str) -> list[dict[str, Any]]:
    p_dec = PAIR_CONFIG[symbol]["price_decimals"]
    v_dec = PAIR_CONFIG[symbol]["vol_decimals"]
    return [
        {
            "time": int(row.time),
            "open": round(float(row.open), p_dec),
            "high": round(float(row.high), p_dec),
            "low": round(float(row.low), p_dec),
            "close": round(float(row.close), p_dec),
            "volume": round(float(row.volume), v_dec),
        }
        for row in df.itertuples(index=False)
    ]


def calculate_waves(df: pd.DataFrame, symbol: str, timeframe: str) -> dict[str, Any]:
    """
    Waves Trend Ribbon (EMA 12 / EMA 26):
    Changes direction strictly on CLOSED candles of the given timeframe.
    Triggers Long/Short + TP1 (2x ATR), TP2 (4x ATR), TP3 (6x ATR), SL (2x ATR).
    """
    p_dec = PAIR_CONFIG[symbol]["price_decimals"]
    work = df.copy()
    work["atr"] = compute_atr(work, period=14)
    work["ema_fast"] = work["close"].ewm(span=12, adjust=False).mean()
    work["ema_slow"] = work["close"].ewm(span=26, adjust=False).mean()
    work["trend"] = np.where(work["ema_fast"] >= work["ema_slow"], 1, -1)

    ribbon_fast: list[dict[str, Any]] = []
    ribbon_slow: list[dict[str, Any]] = []
    ribbon_mid: list[dict[str, Any]] = []

    for row in work.itertuples(index=False):
        t = int(row.time)
        fast_val = round(float(row.ema_fast), p_dec)
        slow_val = round(float(row.ema_slow), p_dec)
        mid_val = round((fast_val + slow_val) / 2.0, p_dec)
        tr_dir = int(row.trend)
        ribbon_fast.append({"time": t, "value": fast_val, "trend": tr_dir})
        ribbon_slow.append({"time": t, "value": slow_val, "trend": tr_dir})
        ribbon_mid.append({"time": t, "value": mid_val, "trend": tr_dir})

    closed_end = len(work) - 1
    signals: list[dict[str, Any]] = []

    for i in range(26, closed_end):
        prev_trend = int(work.at[i - 1, "trend"])
        curr_trend = int(work.at[i, "trend"])
        if curr_trend == prev_trend:
            continue

        entry = float(work.at[i, "close"])
        atr = float(work.at[i, "atr"])
        if np.isnan(atr) or atr <= 0:
            continue

        ts = int(work.at[i, "time"])
        if curr_trend == 1:
            direction = "LONG"
            tp1 = entry + 2.0 * atr
            tp2 = entry + 4.0 * atr
            tp3 = entry + 6.0 * atr
            sl = entry - 2.0 * atr
        else:
            direction = "SHORT"
            tp1 = entry - 2.0 * atr
            tp2 = entry - 4.0 * atr
            tp3 = entry - 6.0 * atr
            sl = entry + 2.0 * atr

        signals.append(
            {
                "symbol": symbol,
                "time": ts,
                "time_str": format_utc(ts),
                "time_wib": format_wib(ts),
                "timeframe": timeframe,
                "category": "waves",
                "indicator": "Waves",
                "direction": direction,
                "entry": round(entry, p_dec),
                "atr": round(atr, p_dec),
                "tp1": round(tp1, p_dec),
                "tp2": round(tp2, p_dec),
                "tp3": round(tp3, p_dec),
                "sl": round(sl, p_dec),
                "note": f"Flip tutup candle {timeframe} | 2x ATR = {format_price(2.0 * atr, symbol)}",
            }
        )

    current_trend = "BULLISH" if int(work.at[closed_end - 1, "trend"]) == 1 else "BEARISH"
    latest_atr = round(float(work.at[closed_end - 1, "atr"]), p_dec)
    active_signal = signals[-1] if signals else None

    return {
        "current_trend": current_trend,
        "latest_atr": latest_atr,
        "ribbon_fast": ribbon_fast,
        "ribbon_slow": ribbon_slow,
        "ribbon_mid": ribbon_mid,
        "signals": signals[-12:],
        "active_signal": active_signal,
    }


def calculate_liquidity(
    df: pd.DataFrame,
    sw_df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    swing_length: int = 5,
) -> dict[str, Any]:
    """
    Liquidity Sweep Indicator:
    1. Marks confirmed swing highs / swing lows via smartmoneyconcepts.
    2. Detects sweeps on closed candles: price pierces confirmed swing level
       and closes back inside -> Reversal signal + Stop Loss line + 2R TP1.
    """
    p_dec = PAIR_CONFIG[symbol]["price_decimals"]
    min_tick = PAIR_CONFIG[symbol]["min_tick"]

    work = df.copy()
    work["atr"] = compute_atr(work, period=14)

    swings: list[dict[str, Any]] = []
    confirmed_highs: list[dict[str, Any]] = []
    confirmed_lows: list[dict[str, Any]] = []

    for idx in range(len(work)):
        hl = sw_df.at[idx, "HighLow"]
        lvl = sw_df.at[idx, "Level"]
        if pd.isna(hl) or pd.isna(lvl):
            continue
        hl_int = int(hl)
        level_val = round(float(lvl), p_dec)
        ts = int(work.at[idx, "time"])
        confirm_idx = idx + swing_length

        item = {
            "index": idx,
            "confirm_index": confirm_idx,
            "time": ts,
            "type": "SWING_HIGH" if hl_int == 1 else "SWING_LOW",
            "level": level_val,
            "swept": False,
        }
        swings.append(item)
        if hl_int == 1:
            confirmed_highs.append(item)
        else:
            confirmed_lows.append(item)

    sweeps: list[dict[str, Any]] = []
    closed_end = len(work) - 1

    for i in range(swing_length + 1, closed_end):
        c_high = float(work.at[i, "high"])
        c_low = float(work.at[i, "low"])
        c_close = float(work.at[i, "close"])
        c_atr = float(work.at[i, "atr"])
        ts = int(work.at[i, "time"])
        buffer = max(0.2 * c_atr, min_tick * 5) if not np.isnan(c_atr) and c_atr > 0 else max(c_close * 0.0005, min_tick * 5)

        for sh in reversed(confirmed_highs):
            if sh["swept"] or sh["confirm_index"] > i:
                continue
            lvl = sh["level"]
            if c_high > lvl and c_close < lvl:
                sh["swept"] = True
                sl = round(c_high + buffer, p_dec)
                risk = max(sl - c_close, buffer)
                tp1 = round(c_close - 2.0 * risk, p_dec)
                sweeps.append(
                    {
                        "symbol": symbol,
                        "time": ts,
                        "time_str": format_utc(ts),
                        "time_wib": format_wib(ts),
                        "timeframe": timeframe,
                        "category": "liquidity",
                        "indicator": "Liquidity Sweep",
                        "direction": "SHORT",
                        "entry": round(c_close, p_dec),
                        "swept_level": lvl,
                        "swing_time": sh["time"],
                        "sl": sl,
                        "tp1": tp1,
                        "tp2": None,
                        "tp3": None,
                        "note": f"Sweep Swing High {format_price(lvl, symbol)}",
                    }
                )
                break
            elif c_close > lvl:
                sh["swept"] = True

        for sl_item in reversed(confirmed_lows):
            if sl_item["swept"] or sl_item["confirm_index"] > i:
                continue
            lvl = sl_item["level"]
            if c_low < lvl and c_close > lvl:
                sl_item["swept"] = True
                sl = round(c_low - buffer, p_dec)
                risk = max(c_close - sl, buffer)
                tp1 = round(c_close + 2.0 * risk, p_dec)
                sweeps.append(
                    {
                        "symbol": symbol,
                        "time": ts,
                        "time_str": format_utc(ts),
                        "time_wib": format_wib(ts),
                        "timeframe": timeframe,
                        "category": "liquidity",
                        "indicator": "Liquidity Sweep",
                        "direction": "LONG",
                        "entry": round(c_close, p_dec),
                        "swept_level": lvl,
                        "swing_time": sl_item["time"],
                        "sl": sl,
                        "tp1": tp1,
                        "tp2": None,
                        "tp3": None,
                        "note": f"Sweep Swing Low {format_price(lvl, symbol)}",
                    }
                )
                break
            elif c_close < lvl:
                sl_item["swept"] = True

    active_highs = [s for s in confirmed_highs if not s["swept"]][-3:]
    active_lows = [s for s in confirmed_lows if not s["swept"]][-3:]
    latest_sweep = sweeps[-1] if sweeps else None

    return {
        "swings": swings[-26:],
        "active_swing_highs": active_highs,
        "active_swing_lows": active_lows,
        "sweeps": sweeps[-12:],
        "latest_sweep": latest_sweep,
    }


def calculate_msb(df: pd.DataFrame, sw_df: pd.DataFrame, symbol: str, timeframe: str) -> dict[str, Any]:
    """
    MSB (Market Structure Break — BOS & CHoCH) on closed candles via smartmoneyconcepts.
    """
    p_dec = PAIR_CONFIG[symbol]["price_decimals"]
    work = df.copy()
    work["atr"] = compute_atr(work, period=14)
    bos_df = smc.bos_choch(work[["open", "high", "low", "close", "volume"]], sw_df, close_break=True)

    closed_end = len(work) - 1
    structures: list[dict[str, Any]] = []
    signals: list[dict[str, Any]] = []

    for idx in range(len(work)):
        bos_val = bos_df.at[idx, "BOS"]
        choch_val = bos_df.at[idx, "CHOCH"]
        lvl = bos_df.at[idx, "Level"]
        broken_idx = bos_df.at[idx, "BrokenIndex"]

        if (pd.isna(bos_val) and pd.isna(choch_val)) or pd.isna(lvl) or pd.isna(broken_idx):
            continue

        b_i = int(broken_idx)
        if b_i < 0 or b_i >= closed_end:
            continue

        kind = "MSB (BOS)" if not pd.isna(bos_val) else "MSB (CHoCH)"
        short_kind = "BOS" if not pd.isna(bos_val) else "CHoCH"
        raw_dir = int(bos_val) if not pd.isna(bos_val) else int(choch_val)
        direction = "LONG" if raw_dir == 1 else "SHORT"
        bias = "BULLISH" if raw_dir == 1 else "BEARISH"

        start_time = int(work.at[idx, "time"])
        broken_time = int(work.at[b_i, "time"])
        level_val = round(float(lvl), p_dec)
        broken_close = round(float(work.at[b_i, "close"]), p_dec)
        atr = float(work.at[b_i, "atr"])
        sl = None
        tp1 = None
        if not np.isnan(atr) and atr > 0:
            if direction == "LONG":
                sl = round(broken_close - 1.5 * atr, p_dec)
                tp1 = round(broken_close + 2.0 * atr, p_dec)
            else:
                sl = round(broken_close + 1.5 * atr, p_dec)
                tp1 = round(broken_close - 2.0 * atr, p_dec)

        structures.append(
            {
                "type": short_kind,
                "bias": bias,
                "direction": direction,
                "level": level_val,
                "start_time": start_time,
                "broken_time": broken_time,
                "broken_close": broken_close,
            }
        )

        signals.append(
            {
                "symbol": symbol,
                "time": broken_time,
                "time_str": format_utc(broken_time),
                "time_wib": format_wib(broken_time),
                "timeframe": timeframe,
                "category": "msb",
                "indicator": kind,
                "direction": direction,
                "entry": broken_close,
                "sl": sl,
                "tp1": tp1,
                "tp2": None,
                "tp3": None,
                "note": f"{bias} {short_kind} tembus {format_price(level_val, symbol)}",
            }
        )

    structures.sort(key=lambda x: x["broken_time"])
    signals.sort(key=lambda x: x["time"])
    latest_bias = structures[-1]["bias"] if structures else "NEUTRAL"

    return {
        "latest_bias": latest_bias,
        "structures": structures[-12:],
        "signals": signals[-10:],
        "latest_signal": signals[-1] if signals else None,
    }


def calculate_volume_hologram(df: pd.DataFrame, symbol: str, num_bins: int = 26) -> dict[str, Any]:
    """Horizontal Volume Distribution (Volume Profile / Hologram) with POC."""
    p_dec = PAIR_CONFIG[symbol]["price_decimals"]
    v_dec = PAIR_CONFIG[symbol]["vol_decimals"]
    min_tick = PAIR_CONFIG[symbol]["min_tick"]

    min_price = float(df["low"].min())
    max_price = float(df["high"].max())
    if max_price <= min_price:
        max_price = min_price + min_tick * 10

    bin_edges = np.linspace(min_price, max_price, num_bins + 1)
    buy_vols = np.zeros(num_bins, dtype=float)
    sell_vols = np.zeros(num_bins, dtype=float)

    for row in df.itertuples(index=False):
        c_low = float(row.low)
        c_high = float(row.high)
        c_vol = float(row.volume)
        is_bull = float(row.close) >= float(row.open)

        start_bin = max(0, int(np.searchsorted(bin_edges, c_low, side="right") - 1))
        end_bin = min(num_bins - 1, int(np.searchsorted(bin_edges, c_high, side="left")))
        if end_bin < start_bin:
            end_bin = start_bin

        span = end_bin - start_bin + 1
        vol_share = c_vol / span
        if is_bull:
            buy_vols[start_bin : end_bin + 1] += vol_share
        else:
            sell_vols[start_bin : end_bin + 1] += vol_share

    total_vols = buy_vols + sell_vols
    max_vol = float(total_vols.max()) if total_vols.size else 1.0
    if max_vol <= 0:
        max_vol = 1.0
    poc_idx = int(np.argmax(total_vols))

    bins_out: list[dict[str, Any]] = []
    for i in range(num_bins):
        p_low = float(bin_edges[i])
        p_high = float(bin_edges[i + 1])
        p_mid = (p_low + p_high) / 2.0
        t_vol = float(total_vols[i])
        b_vol = float(buy_vols[i])
        s_vol = float(sell_vols[i])
        bins_out.append(
            {
                "price_low": round(p_low, p_dec),
                "price_high": round(p_high, p_dec),
                "price_mid": round(p_mid, p_dec),
                "total_volume": round(t_vol, v_dec),
                "buy_volume": round(b_vol, v_dec),
                "sell_volume": round(s_vol, v_dec),
                "ratio": round(t_vol / max_vol, 4),
                "buy_ratio": round(b_vol / t_vol, 4) if t_vol > 0 else 0.5,
                "is_poc": i == poc_idx,
            }
        )

    return {
        "min_price": round(min_price, p_dec),
        "max_price": round(max_price, p_dec),
        "poc_price": bins_out[poc_idx]["price_mid"],
        "max_volume": round(max_vol, v_dec),
        "bins": bins_out,
    }


def analyze_timeframe(symbol: str, timeframe: str, include_candles: bool = True) -> dict[str, Any]:
    cfg = TF_CONFIG[timeframe]
    p_dec = PAIR_CONFIG[symbol]["price_decimals"]
    df = fetch_ohlcv_df(symbol, timeframe, limit=cfg["limit"])
    sw_df = smc.swing_highs_lows(
        df[["open", "high", "low", "close", "volume"]],
        swing_length=cfg["swing_len"],
    )

    waves = calculate_waves(df, symbol, timeframe)
    liquidity = calculate_liquidity(df, sw_df, symbol, timeframe, swing_length=cfg["swing_len"])
    msb = calculate_msb(df, sw_df, symbol, timeframe)
    hologram = calculate_volume_hologram(df, symbol, num_bins=26) if include_candles else None

    result: dict[str, Any] = {
        "symbol": symbol,
        "timeframe": timeframe,
        "last_close": round(float(df["close"].iloc[-1]), p_dec),
        "waves": waves,
        "liquidity": liquidity,
        "msb": msb,
        "signals": waves["signals"] + liquidity["sweeps"] + msb["signals"],
    }
    if include_candles:
        result["candles"] = df_to_candles(df, symbol)
        result["volume_hologram"] = hologram
        if timeframe == "1h":
            result["open_24h"] = (
                float(df["open"].iloc[-24]) if len(df) >= 24 else float(df["open"].iloc[0])
            )
    return result


def _scan_signals_for_pair(symbol: str) -> list[dict[str, Any]]:
    """Fetch bot timeframes (>= 15m) concurrently for a single pair and return sorted signals."""
    _ensure_markets()
    with ThreadPoolExecutor(max_workers=len(BOT_TIMEFRAMES)) as pool:
        results = list(
            pool.map(lambda tf: analyze_timeframe(symbol, tf, include_candles=False), BOT_TIMEFRAMES)
        )

    signals: list[dict[str, Any]] = []
    for res in results:
        signals.extend(res["signals"])
    signals.sort(key=lambda s: s["time"])
    return signals


def _process_pair_bot_scan(symbol: str, now_ts: int) -> list[dict[str, Any]]:
    """Scan one pair with isolated state, seed tracking, freshness filter, and per-pair cooldown."""
    signals = _scan_signals_for_pair(symbol)
    to_send: list[dict[str, Any]] = []

    with _state_lock:
        if not _bot_seeded[symbol]:
            for sig in signals:
                key = (sig["timeframe"], sig["indicator"], sig["direction"], int(sig["time"]))
                _seen_signal_keys[symbol].add(key)
            _bot_seeded[symbol] = True
            return []

        if symbol not in _enabled_bot_pairs:
            # Keep tracking seen keys while muted so re-enabling doesn't burst stale signals
            for sig in signals:
                key = (sig["timeframe"], sig["indicator"], sig["direction"], int(sig["time"]))
                _seen_signal_keys[symbol].add(key)
            return []

        for sig in signals:
            key = (sig["timeframe"], sig["indicator"], sig["direction"], int(sig["time"]))
            if key in _seen_signal_keys[symbol]:
                continue
            _seen_signal_keys[symbol].add(key)
            if not _is_signal_fresh(sig, now_ts):
                logger.info("[%s] Skipped stale signal %s", symbol, key)
                continue

            cd_key = (symbol, sig["timeframe"], sig["category"])
            last_sent = _alert_cooldowns.get(cd_key, 0.0)
            if (now_ts - last_sent) < ALERT_COOLDOWN_SEC:
                logger.info("[%s] Cooldown active for %s", symbol, cd_key)
                continue
            _alert_cooldowns[cd_key] = float(now_ts)
            to_send.append(sig)

    return to_send


def _build_status_text() -> str:
    with _state_lock:
        enabled = [s for s in SUPPORTED_PAIRS if s in _enabled_bot_pairs]
    lines = [
        "📊 <b>Status Bot SMC Multi-Pair</b>",
        f"Filter TF: <b>minimal 15m</b> (15m, 30m, 1h, 4h, 1d)",
        f"Pair aktif: <b>{', '.join(enabled) if enabled else 'Tidak ada'}</b>",
        "",
    ]
    for sym in SUPPORTED_PAIRS:
        meta = PAIR_CONFIG[sym]
        try:
            res_1h = analyze_timeframe(sym, "1h", include_candles=False)
            price_str = format_price(res_1h["last_close"], sym)
            w_trend = res_1h["waves"]["current_trend"]
            msb_bias = res_1h["msb"]["latest_bias"]
            mark = "✅" if sym in enabled else "⬜"
            lines.append(
                f"{mark} <b>{sym}</b> ({meta['subtitle']}): <code>${price_str}</code>\n"
                f"   1h Waves: <b>{w_trend}</b> | MSB: <b>{msb_bias}</b>"
            )
        except Exception as exc:
            lines.append(f"⚠️ <b>{sym}</b>: gagal ambil data ({exc})")
    return "\n".join(lines)


def _poll_telegram_commands_once() -> None:
    global _tg_update_offset
    token, allowed_chat_id = _get_telegram_creds()
    if not token or not allowed_chat_id:
        return

    params: dict[str, Any] = {"timeout": 15, "allowed_updates": ["message", "callback_query"]}
    if _tg_update_offset is not None:
        params["offset"] = _tg_update_offset

    try:
        resp = requests.get(
            f"https://api.telegram.org/bot{token}/getUpdates",
            params=params,
            timeout=20,
        )
        if resp.status_code != 200:
            return
        data = resp.json()
        if not data.get("ok"):
            return
    except Exception:
        return

    for upd in data.get("result", []):
        _tg_update_offset = int(upd["update_id"]) + 1

        # Handle inline button callback
        cb = upd.get("callback_query")
        if cb:
            cb_chat = str(cb.get("message", {}).get("chat", {}).get("id", ""))
            if cb_chat != allowed_chat_id:
                continue
            cb_data = cb.get("data", "")
            cb_id = cb.get("id")
            msg_id = cb.get("message", {}).get("message_id")

            if cb_data.startswith("toggle_pair:"):
                target = cb_data.split(":", 1)[1]
                with _state_lock:
                    if target == "ALL":
                        _enabled_bot_pairs.update(SUPPORTED_PAIRS)
                        toast = "Semua pair diaktifkan"
                    elif target in PAIR_CONFIG:
                        if target in _enabled_bot_pairs:
                            _enabled_bot_pairs.remove(target)
                            toast = f"{target} dinonaktifkan"
                        else:
                            _enabled_bot_pairs.add(target)
                            toast = f"{target} diaktifkan"
                    else:
                        toast = "Pair tidak dikenali"

                try:
                    requests.post(
                        f"https://api.telegram.org/bot{token}/answerCallbackQuery",
                        json={"callback_query_id": cb_id, "text": toast},
                        timeout=8,
                    )
                    if msg_id:
                        requests.post(
                            f"https://api.telegram.org/bot{token}/editMessageReplyMarkup",
                            json={
                                "chat_id": cb_chat,
                                "message_id": msg_id,
                                "reply_markup": _build_pair_keyboard(),
                            },
                            timeout=8,
                        )
                except Exception:
                    pass
            continue

        # Handle text commands
        msg = upd.get("message")
        if not msg:
            continue
        chat_id = str(msg.get("chat", {}).get("id", ""))
        if chat_id != allowed_chat_id:
            continue
        text = (msg.get("text") or "").strip().lower()
        if text.startswith(("/start", "/pairs", "/filter")):
            send_telegram_message(
                "🎛 <b>Pilih Pair Aktif untuk Notifikasi SMC (TF ≥ 15m)</b>\n"
                "Klik tombol di bawah untuk mengaktifkan atau menonaktifkan alert per pair:",
                chat_id_override=chat_id,
                reply_markup=_build_pair_keyboard(),
            )
        elif text.startswith("/status"):
            status_txt = _build_status_text()
            send_telegram_message(status_txt, chat_id_override=chat_id)


async def _telegram_command_loop() -> None:
    while True:
        token, chat_id = _get_telegram_creds()
        if token and chat_id:
            await asyncio.to_thread(_poll_telegram_commands_once)
            await asyncio.sleep(1)
        else:
            await asyncio.sleep(15)


async def _telegram_monitor_loop() -> None:
    interval = max(45, int(os.getenv("TELEGRAM_CHECK_INTERVAL", "60")))
    startup_sent = False

    while True:
        token, chat_id = _get_telegram_creds()
        if token and chat_id:
            now_ts = int(datetime.now(tz=timezone.utc).timestamp())
            for sym in SUPPORTED_PAIRS:
                try:
                    new_sigs = await asyncio.to_thread(_process_pair_bot_scan, sym, now_ts)
                    for sig in new_sigs:
                        ok, msg = await asyncio.to_thread(
                            send_telegram_message, format_signal_telegram(sig)
                        )
                        logger.info("[%s] Sent Telegram signal: %s (%s)", sym, ok, msg)
                except Exception as exc:
                    logger.warning("[%s] Telegram monitor error: %s", sym, exc)

            if not startup_sent and all(_bot_seeded.values()):
                startup_sent = True
                ok, msg = await asyncio.to_thread(
                    send_telegram_message,
                    "🤖 <b>Bot SMC Multi-Pair Aktif!</b>\n"
                    "Pair: <b>BTC/USDT</b>, <b>ETH/USDT</b>, <b>PAXG/USDT (XAU/USD)</b>\n"
                    "Filter TF: minimal <b>15m</b> (15m, 30m, 1h, 4h, 1d)\n"
                    "Ketik /pairs untuk pilih pair atau /status untuk cek ringkasan.",
                    None,
                    _build_pair_keyboard(),
                )
                logger.info("Telegram startup notification: %s (%s)", ok, msg)
        await asyncio.sleep(interval)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    monitor_task = asyncio.create_task(_telegram_monitor_loop())
    cmd_task = asyncio.create_task(_telegram_command_loop())
    try:
        yield
    finally:
        monitor_task.cancel()
        cmd_task.cancel()


app = FastAPI(title="Trading Dashboard SMC — Multi-Pair", version="3.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _build_dashboard_payload(symbol: str) -> dict[str, Any]:
    _ensure_markets()
    with ThreadPoolExecutor(max_workers=len(TIMEFRAMES)) as pool:
        tf_results = list(
            pool.map(lambda tf: analyze_timeframe(symbol, tf, include_candles=True), TIMEFRAMES)
        )

    tf_map: dict[str, dict[str, Any]] = {}
    all_signals: list[dict[str, Any]] = []
    mtf_summary: list[dict[str, Any]] = []

    with _state_lock:
        bot_pair_active = symbol in _enabled_bot_pairs
        enabled_pairs_list = [s for s in SUPPORTED_PAIRS if s in _enabled_bot_pairs]

    for res in tf_results:
        tf = res["timeframe"]
        all_signals.extend(res["signals"])

        mtf_summary.append(
            {
                "timeframe": tf,
                "bot_enabled": (tf in BOT_TIMEFRAMES) and bot_pair_active,
                "waves_trend": res["waves"]["current_trend"],
                "atr": res["waves"]["latest_atr"],
                "msb_bias": res["msb"]["latest_bias"],
                "poc_price": res["volume_hologram"]["poc_price"],
                "latest_wave": res["waves"]["active_signal"],
                "latest_sweep": res["liquidity"]["latest_sweep"],
                "latest_msb": res["msb"]["latest_signal"],
            }
        )

        tf_map[tf] = {
            "timeframe": tf,
            "candles": res["candles"],
            "waves": res["waves"],
            "liquidity": res["liquidity"],
            "msb": res["msb"],
            "volume_hologram": res["volume_hologram"],
        }

    all_signals.sort(key=lambda s: s["time"], reverse=True)

    last_price = tf_results[0]["last_close"]
    open_24h = next((r.get("open_24h") for r in tf_results if r["timeframe"] == "1h"), last_price)
    change_24h_pct = round(((last_price - open_24h) / open_24h) * 100.0, 2) if open_24h else 0.0

    with _state_lock:
        _latest_pair_prices[symbol] = {
            "price": last_price,
            "change_24h_pct": change_24h_pct,
        }
        pair_tickers = dict(_latest_pair_prices)

    now_wib = datetime.now(tz=WIB_TZ).strftime("%d %b %Y %H:%M:%S WIB")

    return {
        "symbol": symbol,
        "pair_meta": PAIR_CONFIG[symbol],
        "supported_pairs": [PAIR_CONFIG[s] for s in SUPPORTED_PAIRS],
        "pair_tickers": pair_tickers,
        "exchange": "Binance Spot",
        "last_price": last_price,
        "change_24h_pct": change_24h_pct,
        "updated_at": now_wib,
        "timeframes_order": TIMEFRAMES,
        "bot_min_timeframe": "15m",
        "bot_timeframes": BOT_TIMEFRAMES,
        "bot_enabled_pairs": enabled_pairs_list,
        "mtf_summary": mtf_summary,
        "timeframes": tf_map,
        "signal_log": all_signals[:80],
    }


@app.get("/")
async def serve_index() -> FileResponse:
    index_path = BASE_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(index_path)


@app.head("/")
async def serve_index_head() -> Response:
    return Response(status_code=200)


@app.get("/api/dashboard")
async def get_dashboard(
    symbol: str = Query(default=DEFAULT_SYMBOL),
    force: int = Query(default=0),
) -> dict[str, Any]:
    sym = _validate_symbol(symbol)
    now = datetime.now(tz=timezone.utc).timestamp()

    cached = _dashboard_cache.get(sym)
    if not force and cached is not None and (now - cached["ts"]) < CACHE_TTL_SEC:
        return cached["payload"]

    try:
        payload = await asyncio.to_thread(_build_dashboard_payload, sym)
        _dashboard_cache[sym] = {"ts": datetime.now(tz=timezone.utc).timestamp(), "payload": payload}
        return payload
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gagal mengambil data Binance ({sym}): {exc}") from exc


@app.get("/api/health")
async def health() -> dict[str, Any]:
    token, chat_id = _get_telegram_creds()
    with _state_lock:
        enabled = [s for s in SUPPORTED_PAIRS if s in _enabled_bot_pairs]
    return {
        "status": "ok",
        "supported_pairs": SUPPORTED_PAIRS,
        "bot_enabled_pairs": enabled,
        "timeframes": TIMEFRAMES,
        "bot_timeframes": BOT_TIMEFRAMES,
        "bot_min_timeframe": "15m",
        "telegram_configured": bool(token and chat_id),
    }


@app.head("/api/health")
async def health_head() -> Response:
    return Response(status_code=200)


@app.get("/api/test-telegram")
async def test_telegram(symbol: str = Query(default=DEFAULT_SYMBOL)) -> dict[str, Any]:
    """Kirim pesan tes + sinyal terbaru (>= 15m) + tombol pilih pair ke Telegram."""
    sym = _validate_symbol(symbol)
    token, chat_id = _get_telegram_creds()
    if not token or not chat_id:
        raise HTTPException(
            status_code=400,
            detail="TELEGRAM_BOT_TOKEN dan TELEGRAM_CHAT_ID belum disetel di Environment Variables.",
        )
    signals = await asyncio.to_thread(_scan_signals_for_pair, sym)
    latest = signals[-1] if signals else None
    text = (
        f"✅ <b>Tes Koneksi Bot Telegram Berhasil!</b>\n"
        f"Pair aktif: <b>BTC/USDT, ETH/USDT, PAXG/USDT (XAU/USD)</b>\n"
        f"Filter TF: minimal <b>15m</b> (15m, 30m, 1h, 4h, 1d).\n\n"
        + (format_signal_telegram(latest) if latest else f"Belum ada sinyal aktif untuk {sym}.")
    )
    ok, detail = await asyncio.to_thread(send_telegram_message, text, None, _build_pair_keyboard())
    if not ok:
        raise HTTPException(status_code=502, detail=f"Gagal kirim ke Telegram: {detail}")
    return {"status": "sent", "symbol": sym, "detail": detail}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
