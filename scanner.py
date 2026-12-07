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

MIN_MCAP_CR = 1000.0            # Minimum Rs 1,000 Cr Market Cap
MIN_AVG_DAILY_TURNOVER_CR = 2.5 # Liquidity floor before fetching fundamentals
MAX_12M_RETURN = 48.0           # Exclude late-stage +100% runners
MIN_12M_RETURN = -20.0
BATCH_SIZE = 100

IST = timezone(timedelta(hours=5, minutes=30))


def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def parse_nse_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c.strip().upper() for c in df.columns]
    series_col = next((c for c in df.columns if "SERIES" in c), None)
    if series_col:
        df = df[df[series_col].astype(str).str.strip().isin(["EQ", "BE"])]
    name_col = next((c for c in df.columns if "NAME" in c), "SYMBOL")
    return pd.DataFrame({
        "SYMBOL": df["SYMBOL"].astype(str).str.strip().str.upper(),
        "NAME": df[name_col].astype(str).str.strip(),
    }).drop_duplicates(subset=["SYMBOL"])


def fetch_nse_symbols() -> pd.DataFrame:
    """Fetch complete NSE EQ/BE equity list; falls back to cached CSV if NSE blocks cloud IPs."""
    urls = [
        "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
        "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
    ]
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "text/csv,text/plain,*/*",
        "Referer": "https://www.nseindia.com/",
    }

    for url in urls:
        try:
            sess = requests.Session()
            sess.headers.update(headers)
            resp = sess.get(url, timeout=20)
            if resp.status_code == 200 and "SYMBOL" in resp.text[:300]:
                raw_df = pd.read_csv(io.StringIO(resp.text))
                out = parse_nse_dataframe(raw_df)
                out.to_csv(NSE_CACHE_FILE, index=False)
                print(f"Fetched {len(out)} NSE symbols from {url}")
                return out
        except Exception as exc:
            print(f"NSE fetch failed for {url}: {exc}")

    if os.path.exists(NSE_CACHE_FILE):
        print("Using cached data/nse_equities.csv")
        raw_df = pd.read_csv(NSE_CACHE_FILE)
        return parse_nse_dataframe(raw_df)

    raise RuntimeError(
        "Could not fetch NSE symbol list and data/nse_equities.csv does not exist. "
        "Download EQUITY_L.csv from NSE and save it as
