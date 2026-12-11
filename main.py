from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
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
ALLOWED_BOT_TIMEFRAMES = {"1h", "1d"}  # Minimal timeframe 1h

logger = logging.getLogger("smc_bot")
logging.basicConfig(level=logging.INFO)

_seen_signal_keys: set[tuple[str, str, str, int]] = set()
_bot_seeded = False


def _get_telegram_creds() -> tuple[str, str]:
    return (
        os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        os.getenv("TELEGRAM_CHAT_ID", "").strip(),
    )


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
    lines.append(f"🕒 Waktu: {sig.get('time_str', '-')}")
    return "\n".join(lines)


def _scan_signals_1h_plus() -> list[dict[str, Any]]:
    """Fetch 1h & 1d candles and return signals with timeframe >= 1h sorted oldest-first."""
    df_1h = fetch_ohlcv_df("1h", limit=180)
    df_1d = fetch_ohlcv_df("1d", limit=150)

    waves_1h = calculate_waves_1h(df_1h)
    liq_1h = calculate_liquidity(df_1h, timeframe="1h", swing_length=5)
    structure_1d = calculate_structure_and_hologram_1d(df_1d, num_bins=28)

    signals = [
        s
        for s in (waves_1h["signals"] + liq_1h["sweeps"] + structure_1d["signals"])
        if s.get("timeframe") in ALLOWED_BOT_TIMEFRAMES
    ]
    signals.sort(key=lambda s: s["time"])
    return signals


async def _telegram_monitor_loop() -> None:
    global _bot_seeded
    interval = max(30, int(os.getenv("TELEGRAM_CHECK_INTERVAL", "60")))

    while True:
        token, chat_id = _get_telegram_creds()
        if token and chat_id:
            try:
                signals = await asyncio.to_thread(_scan_signals_1h_plus)
                if not _bot_seeded:
                    for sig in signals:
                        key = (sig["timeframe"], sig["indicator"], sig["direction"], int(sig["time"]))
                        _seen_signal_keys.add(key)
                    _bot_seeded = True
                    ok, msg = await asyncio.to_thread(
                        send_telegram_message,
                        f"🤖 <b>Bot SMC {SYMBOL} Aktif!</b>\n"
                        f"Memantau sinyal timeframe minimal <b>1h</b> (Waves 1h, Liquidity 1h, Daily BOS 1d).",
                    )
                    logger.info("Telegram startup notification: %s (%s)", ok, msg)
                else:
                    for sig in signals:
                        key = (sig["timeframe"], sig["indicator"], sig["direction"], int(sig["time"]))
                        if key not in _seen_signal_keys:
                            _seen_signal_keys.add(key)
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


app = FastAPI(title="Trading Dashboard SMC — BTC/USDT", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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


def format_utc(ts_sec: int) -> str:
    return datetime.fromtimestamp(ts_sec, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def calculate_waves_1h(df: pd.DataFrame) -> dict[str, Any]:
    """
    Waves (1h):
    Trend ribbon (EMA 12 / EMA 26) that changes direction on CLOSED 1h candles.
    Triggers Long/Short signals with TP1 (2x ATR), TP2 (4x ATR), TP3 (6x ATR)
    (each target spaced by 2x ATR).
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

    # Evaluate signals strictly on CLOSED 1h candles (exclude the live forming candle at -1)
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
                "timeframe": "1h",
                "indicator": "Waves Ribbon",
                "direction": direction,
                "entry": round(entry, 2),
                "atr": round(atr, 2),
                "tp1": round(tp1, 2),
                "tp2": round(tp2, 2),
                "tp3": round(tp3, 2),
                "sl": round(sl, 2),
                "note": f"1h closed flip | 2x ATR = {round(2.0 * atr, 2)}",
            }
        )

    # Latest closed-candle trend
    current_trend = "BULLISH" if int(work.at[closed_end - 1, "trend"]) == 1 else "BEARISH"
    latest_atr = round(float(work.at[closed_end - 1, "atr"]), 2)
    active_signal = signals[-1] if signals else None

    return {
        "current_trend": current_trend,
        "latest_atr": latest_atr,
        "ribbon_fast": ribbon_fast,
        "ribbon_slow": ribbon_slow,
        "ribbon_mid": ribbon_mid,
        "signals": signals[-15:],
        "active_signal": active_signal,
    }


def calculate_liquidity(df: pd.DataFrame, timeframe: str, swing_length: int = 5) -> dict[str, Any]:
    """
    Liquidity Indicator:
    1. Marks confirmed swing highs / swing lows via smartmoneyconcepts.
    2. Extracts SMC liquidity pools via smc.liquidity.
    3. Detects liquidity sweeps: when price pierces a confirmed swing high/low
       and the candle closes back inside -> triggers Reversal signal + Stop Loss line.
    """
    work = df.copy()
    work["atr"] = compute_atr(work, period=14)

    sw_df = smc.swing_highs_lows(work[["open", "high", "low", "close", "volume"]], swing_length=swing_length)
    liq_df = smc.liquidity(work[["open", "high", "low", "close", "volume"]], sw_df, range_percent=0.01)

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

    # SMC liquidity pools
    smc_pools: list[dict[str, Any]] = []
    for idx in range(len(work)):
        liq_val = liq_df.at[idx, "Liquidity"]
        lvl = liq_df.at[idx, "Level"]
        if pd.isna(liq_val) or pd.isna(lvl):
            continue
        end_idx = liq_df.at[idx, "End"]
        swept_idx = liq_df.at[idx, "Swept"]
        end_i = int(end_idx) if not pd.isna(end_idx) and 0 <= int(end_idx) < len(work) else idx
        swept_i = int(swept_idx) if not pd.isna(swept_idx) and 0 <= int(swept_idx) < len(work) else None
        smc_pools.append(
            {
                "type": "BSL" if int(liq_val) == 1 else "SSL",
                "level": round(float(lvl), 2),
                "start_time": int(work.at[idx, "time"]),
                "end_time": int(work.at[end_i, "time"]),
                "swept_time": int(work.at[swept_i, "time"]) if swept_i is not None else None,
            }
        )

    # Detect Sweep Reversals on closed candles (up to len(work) - 1)
    sweeps: list[dict[str, Any]] = []
    closed_end = len(work) - 1

    for i in range(swing_length + 1, closed_end):
        c_high = float(work.at[i, "high"])
        c_low = float(work.at[i, "low"])
        c_close = float(work.at[i, "close"])
        c_atr = float(work.at[i, "atr"])
        ts = int(work.at[i, "time"])
        buffer = 0.2 * c_atr if not np.isnan(c_atr) and c_atr > 0 else c_close * 0.0005

        # Check sweep of confirmed Swing High -> Bearish Reversal (SHORT)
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
                        "timeframe": timeframe,
                        "indicator": "Liquidity Sweep",
                        "direction": "SHORT",
                        "entry": round(c_close, 2),
                        "swept_level": lvl,
                        "swing_time": sh["time"],
                        "sl": sl,
                        "tp1": tp1,
                        "tp2": None,
                        "tp3": None,
                        "note": f"Sweep Swing High {lvl:,.2f} -> Reversal",
                    }
                )
                break
            elif c_close > lvl:
                # Broken cleanly without sweep
                sh["swept"] = True

        # Check sweep of confirmed Swing Low -> Bullish Reversal (LONG)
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
                        "timeframe": timeframe,
                        "indicator": "Liquidity Sweep",
                        "direction": "LONG",
                        "entry": round(c_close, 2),
                        "swept_level": lvl,
                        "swing_time": sl_item["time"],
                        "sl": sl,
                        "tp1": tp1,
                        "tp2": None,
                        "tp3": None,
                        "note": f"Sweep Swing Low {lvl:,.2f} -> Reversal",
                    }
                )
                break
            elif c_close < lvl:
                sl_item["swept"] = True

    active_highs = [s for s in confirmed_highs if not s["swept"]][-4:]
    active_lows = [s for s in confirmed_lows if not s["swept"]][-4:]
    latest_sweep = sweeps[-1] if sweeps else None

    return {
        "swings": swings[-30:],
        "active_swing_highs": active_highs,
        "active_swing_lows": active_lows,
        "smc_pools": smc_pools[-10:],
        "sweeps": sweeps[-15:],
        "latest_sweep": latest_sweep,
    }


def calculate_structure_and_hologram_1d(df: pd.DataFrame, num_bins: int = 28) -> dict[str, Any]:
    """
    Structure & Volume Hologram (1d):
    1. Detects Daily Break of Structure (BOS) & CHoCH via smartmoneyconcepts.
    2. Computes Horizontal Volume Distribution (Volume Profile / Hologram) with POC.
    """
    work = df.copy()
    sw_df = smc.swing_highs_lows(work[["open", "high", "low", "close", "volume"]], swing_length=5)
    bos_df = smc.bos_choch(work[["open", "high", "low", "close", "volume"]], sw_df, close_break=True)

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
        if b_i < 0 or b_i >= len(work):
            continue

        kind = "BOS" if not pd.isna(bos_val) else "CHOCH"
        raw_dir = int(bos_val) if not pd.isna(bos_val) else int(choch_val)
        direction = "LONG" if raw_dir == 1 else "SHORT"
        bias = "BULLISH" if raw_dir == 1 else "BEARISH"

        start_time = int(work.at[idx, "time"])
        broken_time = int(work.at[b_i, "time"])
        level_val = round(float(lvl), 2)
        broken_close = round(float(work.at[b_i, "close"]), 2)

        item = {
            "type": kind,
            "bias": bias,
            "direction": direction,
            "level": level_val,
            "start_time": start_time,
            "broken_time": broken_time,
            "broken_close": broken_close,
        }
        structures.append(item)

        signals.append(
            {
                "time": broken_time,
                "time_str": format_utc(broken_time),
                "timeframe": "1d",
                "indicator": f"Daily {kind}",
                "direction": direction,
                "entry": broken_close,
                "sl": None,
                "tp1": None,
                "tp2": None,
                "tp3": None,
                "note": f"{bias} {kind} broke {level_val:,.2f}",
            }
        )

    # Sort structures by broken_time
    structures.sort(key=lambda x: x["broken_time"])
    signals.sort(key=lambda x: x["time"])

    # Horizontal Volume Hologram (Volume Profile)
    min_price = float(work["low"].min())
    max_price = float(work["high"].max())
    if max_price <= min_price:
        max_price = min_price + 1.0

    bin_edges = np.linspace(min_price, max_price, num_bins + 1)
    buy_vols = np.zeros(num_bins, dtype=float)
    sell_vols = np.zeros(num_bins, dtype=float)

    for row in work.itertuples(index=False):
        c_low = float(row.low)
        c_high = float(row.high)
        c_vol = float(row.volume)
        is_bull = float(row.close) >= float(row.open)

        # Find overlapped bins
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

    latest_bias = structures[-1]["bias"] if structures else "NEUTRAL"

    return {
        "latest_bias": latest_bias,
        "structures": structures[-14:],
        "signals": signals[-10:],
        "volume_hologram": {
            "min_price": round(min_price, 2),
            "max_price": round(max_price, 2),
            "poc_price": bins_out[poc_idx]["price_mid"],
            "max_volume": round(max_vol, 2),
            "bins": bins_out,
        },
    }


def _build_dashboard_payload() -> dict[str, Any]:
    df_1m = fetch_ohlcv_df("1m", limit=180)
    df_1h = fetch_ohlcv_df("1h", limit=180)
    df_1d = fetch_ohlcv_df("1d", limit=150)

    waves_1h = calculate_waves_1h(df_1h)
    liq_1m = calculate_liquidity(df_1m, timeframe="1m", swing_length=6)
    liq_1h = calculate_liquidity(df_1h, timeframe="1h", swing_length=5)
    structure_1d = calculate_structure_and_hologram_1d(df_1d, num_bins=28)

    last_price = round(float(df_1m["close"].iloc[-1]), 2)
    open_24h = float(df_1h["open"].iloc[-24]) if len(df_1h) >= 24 else float(df_1h["open"].iloc[0])
    change_24h_pct = round(((last_price - open_24h) / open_24h) * 100.0, 2) if open_24h else 0.0

    # Aggregate signal log (newest first)
    all_signals = (
        waves_1h["signals"]
        + liq_1m["sweeps"]
        + liq_1h["sweeps"]
        + structure_1d["signals"]
    )
    all_signals.sort(key=lambda s: s["time"], reverse=True)

    return {
        "symbol": SYMBOL,
        "exchange": "Binance (Public Spot)",
        "last_price": last_price,
        "change_24h_pct": change_24h_pct,
        "updated_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "candles": {
            "1m": df_to_candles(df_1m),
            "1h": df_to_candles(df_1h),
            "1d": df_to_candles(df_1d),
        },
        "waves_1h": waves_1h,
        "liquidity_1m": liq_1m,
        "liquidity_1h": liq_1h,
        "structure_1d": structure_1d,
        "signal_log": all_signals[:40],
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
async def get_dashboard() -> dict[str, Any]:
    try:
        return await asyncio.to_thread(_build_dashboard_payload)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gagal mengambil data Binance: {exc}") from exc


@app.get("/api/health")
async def health() -> dict[str, Any]:
    token, chat_id = _get_telegram_creds()
    return {
        "status": "ok",
        "symbol": SYMBOL,
        "telegram_configured": bool(token and chat_id),
        "bot_min_timeframe": "1h",
    }


@app.head("/api/health")
async def health_head() -> Response:
    return Response(status_code=200)


@app.get("/api/test-telegram")
async def test_telegram() -> dict[str, Any]:
    """Kirim pesan tes + sinyal terbaru (>= 1h) ke Telegram untuk memastikan bot terhubung."""
    token, chat_id = _get_telegram_creds()
    if not token or not chat_id:
        raise HTTPException(
            status_code=400,
            detail="TELEGRAM_BOT_TOKEN dan TELEGRAM_CHAT_ID belum disetel di Environment Variables.",
        )
    signals = await asyncio.to_thread(_scan_signals_1h_plus)
    latest = signals[-1] if signals else None
    text = (
        "✅ <b>Tes Koneksi Bot Telegram Berhasil!</b>\n"
        "Filter aktif: minimal timeframe <b>1h</b> (1h & 1d).\n\n"
        + (format_signal_telegram(latest) if latest else "Belum ada sinyal aktif.")
    )
    ok, detail = await asyncio.to_thread(send_telegram_message, text)
    if not ok:
        raise HTTPException(status_code=502, detail=f"Gagal kirim ke Telegram: {detail}")
    return {"status": "sent", "detail": detail}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
