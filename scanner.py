import io
import json
import os
import time
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ---------------- CONFIGURATION ----------------
DATA_DIR = "data"
NSE_CACHE_FILE = os.path.join(DATA_DIR, "nse_equities.csv")
WATCHLIST_FILE = os.path.join(DATA_DIR, "screener_watchlist.csv")
OUTPUT_CSV = os.path.join(DATA_DIR, "scan_results.csv")
META_JSON = os.path.join(DATA_DIR, "scan_meta.json")

BENCHMARK_PRIMARY = "^CRSLDX"   # Nifty 500
BENCHMARK_FALLBACK = "^NSEI"    # Nifty 50 fallback if Nifty 500 is unavailable

MIN_MCAP_CR = 1000.0            # Minimum ₹1,000 Cr Market Cap
MIN_AVG_DAILY_TURNOVER_CR = 2.5 # Liquidity floor before fetching fundamentals
MAX_12M_RETURN = 48.0           # Exclude late-stage +100% runners
MIN_12M_RETURN = -20.0
BATCH_SIZE = 100

IST = timezone(timedelta(hours=5, minutes=30))


def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def fetch_nse_symbols() -> pd.DataFrame:
    """Fetch complete NSE EQ/BE equity list; falls back to cached CSV if NSE blocks cloud IPs."""
    urls = [
        "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
        "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
    ]
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept": "text/csv,text/plain,*/*",
        "Referer": "https://www.nseindia.com/",
    }

    for url in urls:
        try:
            sess = requests.Session()
            sess.headers.update(headers)
            resp = sess.get(url, timeout=20)
            if resp.status_code == 200 and "SYMBOL" in resp.text[:300]:
                df = pd.read_csv(io.StringIO(resp.text))
                df.columns = [c.strip().upper() for c in df.columns]
                series_col = next((c for c in df.columns if "SERIES" in c), None)
                if series_col:
                    df = df[df[series_col].astype(str).str.strip().isin(["EQ", "BE"])]
                name_col = next((c for c in df.columns if "NAME" in c), "SYMBOL")
                out = pd.DataFrame({
                    "SYMBOL": df["SYMBOL"].astype(str).str.strip().str.upper(),
                    "NAME": df[name_col].astype(str).str.strip(),
                }).drop_duplicates(subset=["SYMBOL"])
                out.to_csv(NSE_CACHE_FILE, index=False)
                print(f"Fetched {len(out)} NSE symbols from {url}")
                return out
        except Exception as exc:
            print(f"NSE fetch failed for {url}: {exc}")

 if os.path.exists(NSE_CACHE_FILE):
        print("Using cached data/nse_equities.csv")
        df = pd.read_csv(NSE_CACHE_FILE)
        df.columns = [c.strip().upper() for c in df.columns]
        series_col = next((c for c in df.columns if "SERIES" in c), None)
        if series_col:
            df = df[df[series_col].astype(str).str.strip().isin(["EQ", "BE"])]
        name_col = next((c for c in df.columns if "NAME" in c), "SYMBOL")
        return pd.DataFrame({
            "SYMBOL": df["SYMBOL"].astype(str).str.strip().str.upper(),
            "NAME": df[name_col].astype(str).str.strip(),
        }).drop_duplicates(subset=["SYMBOL"])

    raise RuntimeError(
        "Could not fetch NSE symbol list and data/nse_equities.csv does not exist. "
        "Download EQUITY_L.csv from NSE and save it as data/nse_equities.csv in your repo."
    )


def load_screener_watchlist() -> dict:
    """
    Optional repo watchlist (data/screener_watchlist.csv) with columns:
    SYMBOL,SOURCE (e.g., ALEMBICLTD,Query 1A).
    """
    if not os.path.exists(WATCHLIST_FILE):
        return {}
    try:
        df = pd.read_csv(WATCHLIST_FILE)
        df.columns = [c.strip().upper() for c in df.columns]
        sym_col = next((c for c in df.columns if c in ["SYMBOL", "NSE CODE", "TICKER"]), None)
        if not sym_col:
            return {}
        src_col = next((c for c in df.columns if c in ["SOURCE", "QUERY", "TAG"]), None)
        mapping = {}
        for _, row in df.iterrows():
            sym = str(row[sym_col]).strip().upper().replace(".NS", "")
            if sym and sym != "NAN":
                mapping[sym] = str(row[src_col]).strip() if src_col else "Screener Watchlist"
        return mapping
    except Exception as exc:
        print(f"Could not parse watchlist: {exc}")
        return {}


def fetch_benchmark():
    for ticker in [BENCHMARK_PRIMARY, BENCHMARK_FALLBACK]:
        try:
            df = yf.download(ticker, period="2y", interval="1d", auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.dropna(subset=["Close"])
            if len(df) >= 200:
                weekly = df["Close"].resample("W-FRI").last().dropna()
                ret_3m = (weekly.iloc[-1] / weekly.iloc[-14] - 1.0) * 100.0 if len(weekly) >= 14 else 0.0
                ret_12m = (weekly.iloc[-1] / weekly.iloc[-53] - 1.0) * 100.0 if len(weekly) >= 53 else 0.0
                return ticker, float(ret_3m), float(ret_12m)
        except Exception:
            continue
    return "NONE", 0.0, 0.0


def extract_ticker_df(batch_df: pd.DataFrame, ticker: str, single: bool) -> pd.DataFrame:
    if batch_df is None or batch_df.empty:
        return pd.DataFrame()
    if single:
        df = batch_df.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df
    if isinstance(batch_df.columns, pd.MultiIndex):
        if ticker in batch_df.columns.get_level_values(0):
            return batch_df[ticker].copy()
    return pd.DataFrame()


def analyze_stock(symbol: str, name: str, daily: pd.DataFrame, bench_3m: float, bench_12m: float, wl_tag: str):
    daily = daily.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if len(daily) < 160:
        return None

    close_d = daily["Close"].iloc[-1]
    if close_d < 30:
        return None

    # Daily liquidity & ATR% (14-day)
    avg_turnover_cr = ((daily["Close"] * daily["Volume"]).tail(20).mean()) / 1e7
    if avg_turnover_cr < MIN_AVG_DAILY_TURNOVER_CR and not wl_tag:
        return None

    prev_close = daily["Close"].shift(1)
    tr = pd.concat([
        daily["High"] - daily["Low"],
        (daily["High"] - prev_close).abs(),
        (daily["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_14 = tr.rolling(14).mean().iloc[-1]
    atr_pct = (atr_14 / close_d) * 100.0 if close_d > 0 else np.nan

    # Weekly OHLCV resampling (Friday close)
    weekly = daily.resample("W-FRI").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }).dropna()

    if len(weekly) < 53:
        return None

    weekly["EMA40"] = weekly["Close"].ewm(span=40, adjust=False).mean()
    w_close = float(weekly["Close"].iloc[-1])
    w_high = float(weekly["High"].iloc[-1])
    w_low = float(weekly["Low"].iloc[-1])
    w_vol = float(weekly["Volume"].iloc[-1])
    ema40 = float(weekly["EMA40"].iloc[-1])
    ema40_4w_ago = float(weekly["EMA40"].iloc[-5])

    ema40_dist_pct = (w_close / ema40 - 1.0) * 100.0
    ema40_rising = ema40 >= (ema40_4w_ago * 0.995)

    ret_3m = (w_close / float(weekly["Close"].iloc[-14]) - 1.0) * 100.0
    ret_12m = (w_close / float(weekly["Close"].iloc[-53]) - 1.0) * 100.0
    rs_3m_vs_bench = ret_3m - bench_3m
    rs_12m_vs_bench = ret_12m - bench_12m

    high_52w = float(weekly["High"].tail(52).max())
    from_52w_high_pct = (w_close / high_52w - 1.0) * 100.0

    # Base tightness & volume expansion
    weekly_range_pct = ((weekly["High"] - weekly["Low"]) / weekly["Close"]) * 100.0
    avg_4w_range_pct = float(weekly_range_pct.tail(4).mean())
    avg_20w_vol = float(weekly["Volume"].iloc[-21:-1].mean())
    vol_ratio = (w_vol / avg_20w_vol) if avg_20w_vol > 0 else 0.0

    prior_12w_high = float(weekly["High"].iloc[-13:-1].max())
    base_12w_low = float(weekly["Low"].tail(12).min())
    close_pos_in_bar = ((w_close - w_low) / (w_high - w_low)) if (w_high > w_low) else 0.5

    # Setup Classification (Early Inflection Rules)
    early_return_ok = MIN_12M_RETURN <= ret_12m <= MAX_12M_RETURN
    atr_sane = 1.8 <= atr_pct <= 5.0
    above_or_near_ema = w_close >= ema40 * 0.97

    is_base_breakout = (
        early_return_ok
        and above_or_near_ema
        and ema40_rising
        and w_close > prior_12w_high
        and vol_ratio >= 1.35
        and close_pos_in_bar >= 0.60
        and atr_sane
    )
    is_tight_base = (
        early_return_ok
        and (w_close >= ema40 * 0.98)
        and (w_close <= ema40 * 1.16)
        and ema40_rising
        and avg_4w_range_pct <= 7.5
        and rs_3m_vs_bench >= 3.0
        and atr_sane
    )
    is_rs_shock = (
        early_return_ok
        and w_close > ema40
        and rs_3m_vs_bench >= 12.0
        and vol_ratio >= 1.4
        and ema40_dist_pct <= 22.0
        and atr_sane
    )

    if is_base_breakout:
        setup = "Weekly Base Breakout"
    elif is_rs_shock:
        setup = "Early RS Shock"
    elif is_tight_base:
        setup = "Tight 40W EMA Base"
    elif wl_tag:
        setup = "Watchlist Monitor"
    else:
        return None

    # Structural Weekly Stop-Loss (Base Low or 40W EMA, whichever is tighter yet below price)
    candidates = [lvl for lvl in [base_12w_low, ema40 * 0.985] if lvl < w_close]
    structural_stop = max(candidates) if candidates else (w_close * 0.90)
    stop_risk_pct = (1.0 - structural_stop / w_close) * 100.0

    # Composite Early-Inflection Score (0-100)
    score = 0
    score += 25 if is_base_breakout else (20 if is_rs_shock else (18 if is_tight_base else 0))
    score += min(25, max(0, rs_3m_vs_bench))
    score += 15 if ema40_rising and 0 <= ema40_dist_pct <= 12 else (8 if ema40_rising else 0)
    score += 15 if avg_4w_range_pct <= 6.0 else (8 if avg_4w_range_pct <= 8.0 else 0)
    score += 10 if vol_ratio >= 1.5 else (5 if vol_ratio >= 1.1 else 0)
    score += 10 if wl_tag else 0

    return {
        "Symbol": symbol,
        "Company": name,
        "Setup": setup,
        "Watchlist_Tag": wl_tag or "",
        "Close": round(w_close, 2),
        "EMA40_W": round(ema40, 2),
        "Dist_EMA40_%": round(ema40_dist_pct, 1),
        "EMA40_Slope": "Rising/Flat" if ema40_rising else "Falling",
        "Ret_3M_%": round(ret_3m, 1),
        "Ret_12M_%": round(ret_12m, 1),
        "RS_3M_vs_N500_%": round(rs_3m_vs_bench, 1),
        "RS_12M_vs_N500_%": round(rs_12m_vs_bench, 1),
        "From_52W_Hi_%": round(from_52w_high_pct, 1),
        "Base_4W_Range_%": round(avg_4w_range_pct, 1),
        "Vol_Ratio_20W": round(vol_ratio, 2),
        "ATR_14D_%": round(atr_pct, 2),
        "Avg_Turnover_Cr": round(avg_turnover_cr, 1),
        "Struct_Stop": round(structural_stop, 2),
        "Stop_Risk_%": round(stop_risk_pct, 1),
        "Score": round(score, 1),
    }


def enrich_fundamentals(rows: list) -> pd.DataFrame:
    """Fetch Market Cap, Sector, P/E, and Dividend Yield ONLY for passing setups."""
    enriched = []
    for idx, row in enumerate(rows):
        sym_ns = f"{row['Symbol']}.NS"
        mcap_cr = np.nan
        sector = "Unknown"
        pe = np.nan
        div_yield = 0.0

        try:
            tk = yf.Ticker(sym_ns)
            info = tk.info or {}
            mcap_raw = info.get("marketCap")
            if mcap_raw:
                mcap_cr = round(float(mcap_raw) / 1e7, 0)
            sector = info.get("sector") or info.get("industry") or "Unknown"
            pe_raw = info.get("trailingPE")
            pe = round(float(pe_raw), 1) if pe_raw else np.nan
            dy_raw = info.get("dividendYield")
            if dy_raw is not None:
                dy_val = float(dy_raw)
                # yfinance versions sometimes return 0.012 or 1.2 for 1.2%
                div_yield = round(dy_val * 100.0, 2) if dy_val < 0.25 else round(dy_val, 2)
        except Exception:
            pass

        # Enforce ₹1,000 Cr floor (always keep explicit watchlist items)
        if not row["Watchlist_Tag"]:
            if np.isnan(mcap_cr) or mcap_cr < MIN_MCAP_CR:
                continue

        row["Mcap_Cr"] = mcap_cr
        row["Sector"] = sector
        row["PE"] = pe
        row["Div_Yield_%"] = div_yield
        row["Tier"] = (
            "Tier 1: Overlap"
            if (row["Watchlist_Tag"] and row["Setup"] != "Watchlist Monitor")
            else ("Watchlist Only" if row["Setup"] == "Watchlist Monitor" else "Tier 2: Technical Discovery")
        )
        enriched.append(row)
        if (idx + 1) % 25 == 0:
            time.sleep(0.5)

    df = pd.DataFrame(enriched)
    if not df.empty:
        df = df.sort_values(by=["Tier", "Score", "RS_3M_vs_N500_%"], ascending=[True, False, False])
    return df


def send_telegram_summary(df: pd.DataFrame, scanned_count: int, bench_name: str, bench_3m: float):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id or df.empty:
        return

    top = df[df["Setup"] != "Watchlist Monitor"].head(12)
    lines = [
        f"*Early Inflection Weekly Scan*",
        f"Scanned: {scanned_count} NSE stocks | Benchmark ({bench_name}) 3M: {bench_3m:+.1f}%",
        f"Qualified (>1,000 Cr): {len(df[df['Setup'] != 'Watchlist Monitor'])}",
        "",
    ]
    for _, r in top.iterrows():
        tag = " [OVERLAP]" if r["Tier"] == "Tier 1: Overlap" else ""
        lines.append(
            f"• *{r['Symbol']}*{tag} ({r['Setup']}) | ₹{r['Close']} | "
            f"3M: {r['Ret_3M_%']:+.1f}% | 12M: {r['Ret_12M_%']:+.1f}% | "
            f"Stop: ₹{r['Struct_Stop']} ({r['Stop_Risk_%']}%)"
        )
    msg = "\n".join(lines)
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": msg, "parse_mode": "Markdown"},
            timeout=15,
        )
    except Exception as exc:
        print(f"Telegram alert skipped: {exc}")


def main():
    ensure_data_dir()
    symbols_df = fetch_nse_symbols()
    watchlist = load_screener_watchlist()
    bench_name, bench_3m, bench_12m = fetch_benchmark()
    print(f"Benchmark: {bench_name} | 3M: {bench_3m:.1f}% | 12M: {bench_12m:.1f}%")

    # Ensure any watchlist symbols are included in the scan list
    sym_to_name = dict(zip(symbols_df["SYMBOL"], symbols_df["NAME"]))
    for sym in watchlist:
        if sym not in sym_to_name:
            sym_to_name[sym] = sym

    all_symbols = sorted(sym_to_name.keys())
    candidates = []

    for i in range(0, len(all_symbols), BATCH_SIZE):
        batch = all_symbols[i : i + BATCH_SIZE]
        tickers = [f"{s}.NS" for s in batch]
        print(f"Scanning batch {i + 1}–{min(i + BATCH_SIZE, len(all_symbols))} of {len(all_symbols)}...")
        try:
            data = yf.download(
                tickers=tickers,
                period="2y",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception as exc:
            print(f"Batch download error: {exc}")
            continue

        single = len(tickers) == 1
        for sym, tk in zip(batch, tickers):
            df_t = extract_ticker_df(data, tk, single)
            if df_t.empty:
                continue
            res = analyze_stock(sym, sym_to_name[sym], df_t, bench_3m, bench_12m, watchlist.get(sym, ""))
            if res:
                candidates.append(res)
        time.sleep(0.4)

    print(f"Technical & watchlist candidates before ₹1,000 Cr Mcap filter: {len(candidates)}")
    final_df = enrich_fundamentals(candidates)
    final_df.to_csv(OUTPUT_CSV, index=False)

    meta = {
        "last_updated_ist": datetime.now(IST).strftime("%d %b %Y, %I:%M %p IST"),
        "universe_scanned": len(all_symbols),
        "qualified_setups": int((final_df["Setup"] != "Watchlist Monitor").sum()) if not final_df.empty else 0,
        "tier1_overlaps": int((final_df["Tier"] == "Tier 1: Overlap").sum()) if not final_df.empty else 0,
        "benchmark": bench_name,
        "benchmark_3m_pct": round(bench_3m, 1),
        "benchmark_12m_pct": round(bench_12m, 1),
    }
    with open(META_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    send_telegram_summary(final_df, len(all_symbols), bench_name, bench_3m)
    print(f"Done. Saved {len(final_df)} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
