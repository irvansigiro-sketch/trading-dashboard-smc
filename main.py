from __future__ import annotations

import asyncio
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import ccxt
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from smartmoneyconcepts import smc

BASE_DIR = Path(__file__).resolve().parent
SYMBOL = "BTC/USDT"
WIB_TZ = timezone(timedelta(hours=7))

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

logger = logging.getLogger("smc_bot")
logging.basicConfig(level=logging.INFO)

_seen_signal_keys: set[tuple[str, str, str, int]] = set()
_bot_seeded = False
_dashboard_cache: dict[str, Any] = {"ts": 0.0, "payload": None}
CACHE_TTL_SEC = 8.0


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
_markets_loaded = False


def _ensure_markets() -> None:
    global _markets_loaded
    if not _markets_loaded:
        exchange.load_markets()
        _markets_loaded = True


def _get_telegram_creds() -> tuple[str, str]:
    return (
        os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        os.getenv("TELEGRAM_CHAT_ID", "").strip(),
    )


def format_utc(ts_sec: int) -> str:
    return datetime.fromtimestamp(ts_sec, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def format_wib(ts_sec: int) -> str:
    return datetime.fromtimestamp(ts_sec, tz=WIB_TZ).strftime("%d %b %H:%M WIB")


def send_telegram_message(text: str) -> tuple[bool, str]:
    token, chat_id = _get_telegram_creds()
    if not token or not chat_id:
        return False, "TELEGRAM_BOT_TOKEN atau TELEGRAM_CHAT_ID belum diisi."
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={
                "chat_id": chat_id,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=10,
        )
        if resp.status_code == 200:
            return True, "OK"
        return False, f"HTTP {resp.status_code}: {resp.text}"
    except Exception as exc:
        return False, str(exc)


def format_signal_telegram(sig: dict[str, Any]) -> str:
    icon = "🟢" if sig.get("direction") == "LONG" else "🔴"
    lines = [
        f"{icon} <b>SINYAL {sig.get('direction')} — {SYMBOL}</b>",
        f"⏱ Timeframe: <b>{sig.get('timeframe')}</b>",
        f"📊 Indikator: <b>{sig.get('indicator')}</b>",
        f"🎯 Entry: <code>{sig.get('entry'):,.2f}</code>",
    ]
    if sig.get("sl") is not None:
        lines.append(f"🛑 Stop Loss: <code>{sig['sl']:,.2f}</code>")
    if sig.get("tp1") is not None:
        lines.append(f"✅ TP1: <code>{sig['tp1']:,.2f}</code>")
    if sig.get("tp2") is not None:
        lines.append(f"✅ TP2: <code>{sig['tp2']:,.2f}</code>")
    if sig.get("tp3") is not None:
        lines.append(f"✅ TP3: <code>{sig['tp3']:,.2f}</code>")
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
    max_age = TF_CONFIG[tf]["max_age_sec"]
    return age_sec <= max_age


def fetch_ohlcv_df(timeframe: str, limit: int) -> pd.DataFrame:
    """Fetch OHLCV candles from Binance using ccxt and return a clean DataFrame."""
    _ensure_markets()
    rows = exchange.fetch_ohlcv(SYMBOL, timeframe=timeframe, limit=limit)
    if not rows:
        raise RuntimeError(f"Empty OHLCV response for {SYMBOL} {timeframe}")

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


def df_to_candles(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            "time": int(row.time),
            "open": round(float(row.open), 2),
            "high": round(float(row.high), 2),
            "low": round(float(row.low), 2),
            "close": round(float(row.close), 2),
            "volume": round(float(row.volume), 4),
        }
        for row in df.itertuples(index=False)
    ]


def calculate_waves(df: pd.DataFrame, timeframe: str) -> dict[str, Any]:
    """
    Waves Trend Ribbon (EMA 12 / EMA 26):
    Changes direction strictly on CLOSED candles of the given timeframe.
    Triggers Long/Short + TP1 (2x ATR), TP2 (4x ATR), TP3 (6x ATR), SL (2x ATR).
    """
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
        fast_val = round(float(row.ema_fast), 2)
        slow_val = round(float(row.ema_slow), 2)
        mid_val = round((fast_val + slow_val) / 2.0, 2)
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
                "time": ts,
                "time_str": format_utc(ts),
                "time_wib": format_wib(ts),
                "timeframe": timeframe,
                "category": "waves",
                "indicator": "Waves",
                "direction": direction,
                "entry": round(entry, 2),
                "atr": round(atr, 2),
                "tp1": round(tp1, 2),
                "tp2": round(tp2, 2),
                "tp3": round(tp3, 2),
                "sl": round(sl, 2),
                "note": f"Flip tutup candle {timeframe} | 2x ATR = {round(2.0 * atr, 2):,.2f}",
            }
        )

    current_trend = "BULLISH" if int(work.at[closed_end - 1, "trend"]) == 1 else "BEARISH"
    latest_atr = round(float(work.at[closed_end - 1, "atr"]), 2)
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
    timeframe: str,
    swing_length: int = 5,
) -> dict[str, Any]:
    """
    Liquidity Sweep Indicator:
    1. Marks confirmed swing highs / swing lows via smartmoneyconcepts.
    2. Detects sweeps on closed candles: price pierces confirmed swing level
       and closes back inside -> Reversal signal + Stop Loss line + 2R TP1.
    """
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
        level_val = round(float(lvl), 2)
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
        buffer = 0.2 * c_atr if not np.isnan(c_atr) and c_atr > 0 else c_close * 0.0005

        for sh in reversed(confirmed_highs):
            if sh["swept"] or sh["confirm_index"] > i:
                continue
            lvl = sh["level"]
            if c_high > lvl and c_close < lvl:
                sh["swept"] = True
                sl = round(c_high + buffer, 2)
                risk = max(sl - c_close, buffer)
                tp1 = round(c_close - 2.0 * risk, 2)
                sweeps.append(
                    {
                        "time": ts,
                        "time_str": format_utc(ts),
                        "time_wib": format_wib(ts),
                        "timeframe": timeframe,
                        "category": "liquidity",
                        "indicator": "Liquidity Sweep",
                        "direction": "SHORT",
                        "entry": round(c_close, 2),
                        "swept_level": lvl,
                        "swing_time": sh["time"],
                        "sl": sl,
                        "tp1": tp1,
                        "tp2": None,
                        "tp3": None,
                        "note": f"Sweep Swing High {lvl:,.2f}",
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
                sl = round(c_low - buffer, 2)
                risk = max(c_close - sl, buffer)
                tp1 = round(c_close + 2.0 * risk, 2)
                sweeps.append(
                    {
                        "time": ts,
                        "time_str": format_utc(ts),
                        "time_wib": format_wib(ts),
                        "timeframe": timeframe,
                        "category": "liquidity",
                        "indicator": "Liquidity Sweep",
                        "direction": "LONG",
                        "entry": round(c_close, 2),
                        "swept_level": lvl,
                        "swing_time": sl_item["time"],
                        "sl": sl,
                        "tp1": tp1,
                        "tp2": None,
                        "tp3": None,
                        "note": f"Sweep Swing Low {lvl:,.2f}",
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


def calculate_msb(df: pd.DataFrame, sw_df: pd.DataFrame, timeframe: str) -> dict[str, Any]:
    """
    MSB (Market Structure Break — BOS & CHoCH) on closed candles via smartmoneyconcepts.
    """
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
        level_val = round(float(lvl), 2)
        broken_close = round(float(work.at[b_i, "close"]), 2)
        atr = float(work.at[b_i, "atr"])
        sl = None
        tp1 = None
        if not np.isnan(atr) and atr > 0:
            if direction == "LONG":
                sl = round(broken_close - 1.5 * atr, 2)
                tp1 = round(broken_close + 2.0 * atr, 2)
            else:
                sl = round(broken_close + 1.5 * atr, 2)
                tp1 = round(broken_close - 2.0 * atr, 2)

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
                "note": f"{bias} {short_kind} tembus {level_val:,.2f}",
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


def calculate_volume_hologram(df: pd.DataFrame, num_bins: int = 26) -> dict[str, Any]:
    """Horizontal Volume Distribution (Volume Profile / Hologram) with POC."""
    min_price = float(df["low"].min())
    max_price = float(df["high"].max())
    if max_price <= min_price:
        max_price = min_price + 1.0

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
                "price_low": round(p_low, 2),
                "price_high": round(p_high, 2),
                "price_mid": round(p_mid, 2),
                "total_volume": round(t_vol, 2),
                "buy_volume": round(b_vol, 2),
                "sell_volume": round(s_vol, 2),
                "ratio": round(t_vol / max_vol, 4),
                "buy_ratio": round(b_vol / t_vol, 4) if t_vol > 0 else 0.5,
                "is_poc": i == poc_idx,
            }
        )

    return {
        "min_price": round(min_price, 2),
        "max_price": round(max_price, 2),
        "poc_price": bins_out[poc_idx]["price_mid"],
        "max_volume": round(max_vol, 2),
        "bins": bins_out,
    }


def analyze_timeframe(timeframe: str, include_candles: bool = True) -> dict[str, Any]:
    cfg = TF_CONFIG[timeframe]
    df = fetch_ohlcv_df(timeframe, limit=cfg["limit"])
    sw_df = smc.swing_highs_lows(
        df[["open", "high", "low", "close", "volume"]],
        swing_length=cfg["swing_len"],
    )

    waves = calculate_waves(df, timeframe)
    liquidity = calculate_liquidity(df, sw_df, timeframe, swing_length=cfg["swing_len"])
    msb = calculate_msb(df, sw_df, timeframe)
    hologram = calculate_volume_hologram(df, num_bins=26) if include_candles else None

    result: dict[str, Any] = {
        "timeframe": timeframe,
        "last_close": round(float(df["close"].iloc[-1]), 2),
        "waves": waves,
        "liquidity": liquidity,
        "msb": msb,
        "signals": waves["signals"] + liquidity["sweeps"] + msb["signals"],
    }
    if include_candles:
        result["candles"] = df_to_candles(df)
        result["volume_hologram"] = hologram
        if timeframe == "1h":
            result["open_24h"] = (
                float(df["open"].iloc[-24]) if len(df) >= 24 else float(df["open"].iloc[0])
            )
    return result


def _scan_signals_bot() -> list[dict[str, Any]]:
    """Fetch bot timeframes (>= 15m) concurrently and return all signals sorted oldest-first."""
    _ensure_markets()
    with ThreadPoolExecutor(max_workers=len(BOT_TIMEFRAMES)) as pool:
        results = list(pool.map(lambda tf: analyze_timeframe(tf, include_candles=False), BOT_TIMEFRAMES))

    signals: list[dict[str, Any]] = []
    for res in results:
        signals.extend(res["signals"])
    signals.sort(key=lambda s: s["time"])
    return signals


async def _telegram_monitor_loop() -> None:
    global _bot_seeded
    interval = max(30, int(os.getenv("TELEGRAM_CHECK_INTERVAL", "60")))

    while True:
        token, chat_id = _get_telegram_creds()
        if token and chat_id:
            try:
                signals = await asyncio.to_thread(_scan_signals_bot)
                now_ts = int(datetime.now(tz=timezone.utc).timestamp())
                if not _bot_seeded:
                    for sig in signals:
                        key = (sig["timeframe"], sig["indicator"], sig["direction"], int(sig["time"]))
                        _seen_signal_keys.add(key)
                    _bot_seeded = True
                    ok, msg = await asyncio.to_thread(
                        send_telegram_message,
                        f"🤖 <b>Bot SMC {SYMBOL} Aktif!</b>\n"
                        f"Filter sinyal real-time: minimal <b>15m</b> (15m, 30m, 1h, 4h, 1d).\n"
                        f"Indikator: <b>Waves</b>, <b>Liquidity Sweep</b>, &amp; <b>MSB</b>.",
                    )
                    logger.info("Telegram startup notification: %s (%s)", ok, msg)
                else:
                    for sig in signals:
                        key = (sig["timeframe"], sig["indicator"], sig["direction"], int(sig["time"]))
                        if key in _seen_signal_keys:
                            continue
                        _seen_signal_keys.add(key)
                        if not _is_signal_fresh(sig, now_ts):
                            logger.info("Skipped stale historical signal %s", key)
                            continue
                        ok, msg = await asyncio.to_thread(
                            send_telegram_message, format_signal_telegram(sig)
                        )
                        logger.info("Sent Telegram signal %s: %s (%s)", key, ok, msg)
            except Exception as exc:
                logger.warning("Telegram monitor loop error: %s", exc)
        await asyncio.sleep(interval)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(_telegram_monitor_loop())
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(title="Trading Dashboard SMC — BTC/USDT", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _build_dashboard_payload() -> dict[str, Any]:
    _ensure_markets()
    with ThreadPoolExecutor(max_workers=len(TIMEFRAMES)) as pool:
        tf_results = list(pool.map(lambda tf: analyze_timeframe(tf, include_candles=True), TIMEFRAMES))

    tf_map: dict[str, dict[str, Any]] = {}
    all_signals: list[dict[str, Any]] = []
    mtf_summary: list[dict[str, Any]] = []

    for res in tf_results:
        tf = res["timeframe"]
        all_signals.extend(res["signals"])

        latest_wave = res["waves"]["active_signal"]
        latest_sweep = res["liquidity"]["latest_sweep"]
        latest_msb = res["msb"]["latest_signal"]

        mtf_summary.append(
            {
                "timeframe": tf,
                "bot_enabled": tf in BOT_TIMEFRAMES,
                "waves_trend": res["waves"]["current_trend"],
                "atr": res["waves"]["latest_atr"],
                "msb_bias": res["msb"]["latest_bias"],
                "poc_price": res["volume_hologram"]["poc_price"],
                "latest_wave": latest_wave,
                "latest_sweep": latest_sweep,
                "latest_msb": latest_msb,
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

    now_wib = datetime.now(tz=WIB_TZ).strftime("%d %b %Y %H:%M:%S WIB")

    return {
        "symbol": SYMBOL,
        "exchange": "Binance Spot",
        "last_price": last_price,
        "change_24h_pct": change_24h_pct,
        "updated_at": now_wib,
        "timeframes_order": TIMEFRAMES,
        "bot_min_timeframe": "15m",
        "bot_timeframes": BOT_TIMEFRAMES,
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
async def get_dashboard(force: int = 0) -> dict[str, Any]:
    now = datetime.now(tz=timezone.utc).timestamp()
    if not force and _dashboard_cache["payload"] is not None and (now - _dashboard_cache["ts"]) < CACHE_TTL_SEC:
        return _dashboard_cache["payload"]
    try:
        payload = await asyncio.to_thread(_build_dashboard_payload)
        _dashboard_cache["payload"] = payload
        _dashboard_cache["ts"] = datetime.now(tz=timezone.utc).timestamp()
        return payload
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gagal mengambil data Binance: {exc}") from exc


@app.get("/api/health")
async def health() -> dict[str, Any]:
    token, chat_id = _get_telegram_creds()
    return {
        "status": "ok",
        "symbol": SYMBOL,
        "timeframes": TIMEFRAMES,
        "bot_timeframes": BOT_TIMEFRAMES,
        "bot_min_timeframe": "15m",
        "telegram_configured": bool(token and chat_id),
    }


@app.head("/api/health")
async def health_head() -> Response:
    return Response(status_code=200)


@app.get("/api/test-telegram")
async def test_telegram() -> dict[str, Any]:
    """Kirim pesan tes + sinyal terbaru (>= 15m) ke Telegram untuk memastikan bot terhubung."""
    token, chat_id = _get_telegram_creds()
    if not token or not chat_id:
        raise HTTPException(
            status_code=400,
            detail="TELEGRAM_BOT_TOKEN dan TELEGRAM_CHAT_ID belum disetel di Environment Variables.",
        )
    signals = await asyncio.to_thread(_scan_signals_bot)
    latest = signals[-1] if signals else None
    text = (
        "✅ <b>Tes Koneksi Bot Telegram Berhasil!</b>\n"
        "Filter aktif: minimal timeframe <b>15m</b> (15m, 30m, 1h, 4h, 1d).\n\n"
        + (format_signal_telegram(latest) if latest else "Belum ada sinyal aktif.")
    )
    ok, detail = await asyncio.to_thread(send_telegram_message, text)
    if not ok:
        raise HTTPException(status_code=502, detail=f"Gagal kirim ke Telegram: {detail}")
    return {"status": "sent", "detail": detail}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
