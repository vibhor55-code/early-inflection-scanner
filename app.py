import json
import os
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Early Inflection Scanner",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DATA_CSV = "data/scan_results.csv"
META_JSON = "data/scan_meta.json"


@st.cache_data(ttl=300)
def load_scan_data():
    if not os.path.exists(DATA_CSV):
        return pd.DataFrame(), {}
    df = pd.read_csv(DATA_CSV)
    meta = {}
    if os.path.exists(META_JSON):
        with open(META_JSON, "r", encoding="utf-8") as f:
            meta = json.load(f)
    return df, meta


def parse_uploaded_symbols(uploaded_file, pasted_text: str) -> set:
    symbols = set()
    if uploaded_file is not None:
        try:
            up_df = pd.read_csv(uploaded_file)
            up_df.columns = [c.strip().upper() for c in up_df.columns]
            col = next((c for c in up_df.columns if c in ["NSE CODE", "SYMBOL", "TICKER", "CODE"]), None)
            if col:
                for val in up_df[col].dropna():
                    clean = str(val).strip().upper().replace(".NS", "")
                    if clean:
                        symbols.add(clean)
        except Exception as exc:
            st.sidebar.error(f"CSV read error: {exc}")

    if pasted_text.strip():
        for token in pasted_text.replace("\n", ",").split(","):
            clean = token.strip().upper().replace(".NS", "")
            if clean:
                symbols.add(clean)
    return symbols


df, meta = load_scan_data()

st.title("Early Inflection Weekly Scanner")
st.caption(
    f"Last Scan: **{meta.get('last_updated_ist', 'Not run yet')}** | "
    f"Universe: **{meta.get('universe_scanned', 0):,} NSE stocks** | "
    f"Benchmark ({meta.get('benchmark', 'Nifty 500')}): "
    f"3M **{meta.get('benchmark_3m_pct', 0):+.1f}%**, 12M **{meta.get('benchmark_12m_pct', 0):+.1f}%**"
)

if df.empty:
    st.warning(
        "No scan file found yet (`data/scan_results.csv`). Go to your GitHub repository → "
        "**Actions → Weekly NSE Early Inflection Scan → Run workflow** to generate the first scan."
    )
    st.stop()

# ---------------- SIDEBAR: SCREENER OVERLAP & FILTERS ----------------
with st.sidebar:
    st.header("Screener.in Cross-Check")
    up_file = st.file_uploader("Upload Screener Query 1A / 1B CSV", type=["csv"])
    pasted = st.text_area(
        "Or paste NSE symbols (comma/newline)",
        placeholder="ALEMBICLTD, AARTIDRUGS, MEDANTA, ROTOPUMPS",
        height=90,
    )
    live_wl = parse_uploaded_symbols(up_file, pasted)

    st.divider()
    st.header("Filters")
    setups = st.multiselect(
        "Setup Type",
        options=["Weekly Base Breakout", "Early RS Shock", "Tight 40W EMA Base", "Watchlist Monitor"],
        default=["Weekly Base Breakout", "Early RS Shock", "Tight 40W EMA Base"],
    )
    max_12m = st.slider("Max 12M Return (%)", 10, 60, 45)
    min_rs_3m = st.slider("Min 3M Outperformance vs Nifty 500 (%)", -10, 40, 5)
    min_mcap = st.number_input("Min Market Cap (₹ Cr)", min_value=500, value=1000, step=500)
    div_only = st.checkbox("Regular Dividend Payers Only (Div Yield > 0%)", value=False)
    sectors = sorted(df["Sector"].dropna().unique().tolist())
    sel_sectors = st.multiselect("Filter Sectors (All by default)", options=sectors, default=[])

# Merge live Screener upload with repo watchlist
view = df.copy()
if live_wl:
    is_live = view["Symbol"].isin(live_wl)
    view.loc[is_live & (view["Watchlist_Tag"] == ""), "Watchlist_Tag"] = "Screener Upload"
    view.loc[is_live & (view["Setup"] != "Watchlist Monitor"), "Tier"] = "Tier 1: Overlap"

# Apply filters
mask = (
    view["Setup"].isin(setups)
    & (view["Ret_12M_%"] <= max_12m)
    & (view["RS_3M_vs_N500_%"] >= min_rs_3m)
    & ((view["Mcap_Cr"].fillna(0) >= min_mcap) | (view["Watchlist_Tag"] != ""))
)
if div_only:
    mask &= view["Div_Yield_%"].fillna(0) > 0
if sel_sectors:
    mask &= view["Sector"].isin(sel_sectors)

filtered = view[mask].copy()

# Add direct 1-tap Chart & Fundamental URLs
filtered["TV"] = filtered["Symbol"].apply(lambda s: f"https://www.tradingview.com/chart/?symbol=NSE%3A{s}")
filtered["Screener"] = filtered["Symbol"].apply(lambda s: f"https://www.screener.in/company/{s}/consolidated/")

# ---------------- TOP KPI METRICS ----------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Qualified Setups", len(filtered))
c2.metric("Tier 1 Overlaps", int((filtered["Tier"] == "Tier 1: Overlap").sum()))
c3.metric("Base Breakouts", int((filtered["Setup"] == "Weekly Base Breakout").sum()))
c4.metric("Tight 40W Bases", int((filtered["Setup"] == "Tight 40W EMA Base").sum()))

tab1, tab2, tab3 = st.tabs(["Scanner Table", "Sector Clusters", "Risk & Position Sizer"])

with tab1:
    tier_choice = st.radio(
        "Show:",
        ["All Qualified", "Tier 1: Overlap Only", "Tier 2: Technical Discovery"],
        horizontal=True,
    )
    tbl = filtered.copy()
    if tier_choice == "Tier 1: Overlap Only":
        tbl = tbl[tbl["Tier"] == "Tier 1: Overlap"]
    elif tier_choice == "Tier 2: Technical Discovery":
        tbl = tbl[tbl["Tier"] == "Tier 2: Technical Discovery"]

    display_cols = [
        "Symbol", "Tier", "Setup", "Sector", "Close", "Mcap_Cr", "PE", "Div_Yield_%",
        "Ret_3M_%", "Ret_12M_%", "RS_3M_vs_N500_%", "Dist_EMA40_%", "Base_4W_Range_%",
        "Vol_Ratio_20W", "ATR_14D_%", "Struct_Stop", "Stop_Risk_%", "Score", "TV", "Screener"
    ]
    st.dataframe(
        tbl[display_cols],
        use_container_width=True,
        hide_index=True,
        column_config={
            "TV": st.column_config.LinkColumn("Chart", display_text="TV"),
            "Screener": st.column_config.LinkColumn("Fundamentals", display_text="Screener"),
            "Close": st.column_config.NumberColumn("Close (₹)", format="%.2f"),
            "Mcap_Cr": st.column_config.NumberColumn("MCap (Cr)", format="%,.0f"),
            "Div_Yield_%": st.column_config.NumberColumn("Div %", format="%.2f%%"),
            "Struct_Stop": st.column_config.NumberColumn("Stop (₹)", format="%.2f"),
            "Stop_Risk_%": st.column_config.NumberColumn("Risk %", format="%.1f%%"),
        },
    )

with tab2:
    st.subheader("Where Is Institutional Accumulation Clustering?")
    if not filtered.empty:
        sec_summary = (
            filtered.groupby("Sector")
            .agg(
                Stocks=("Symbol", "count"),
                Avg_3M_RS=("RS_3M_vs_N500_%", "mean"),
                Avg_12M_Ret=("Ret_12M_%", "mean"),
                Top_Names=("Symbol", lambda x: ", ".join(x.head(6))),
            )
            .sort_values(by=["Stocks", "Avg_3M_RS"], ascending=[False, False])
            .reset_index()
        )
        sec_summary["Avg_3M_RS"] = sec_summary["Avg_3M_RS"].round(1)
        sec_summary["Avg_12M_Ret"] = sec_summary["Avg_12M_Ret"].round(1)
        st.dataframe(sec_summary, use_container_width=True, hide_index=True)
    else:
        st.info("No stocks match the current filter settings.")

with tab3:
    st.subheader("Conservative Position Sizing Calculator (1%–2% Risk Rule)")
    if not filtered.empty:
        pick = st.selectbox("Select Stock from Scan", filtered["Symbol"].tolist())
        row = filtered[filtered["Symbol"] == pick].iloc[0]

        col_a, col_b, col_c = st.columns(3)
        capital = col_a.number_input("Total Portfolio Capital (₹)", min_value=50000, value=1000000, step=50000)
        risk_pct = col_b.slider("Max Capital Risk per Trade (%)", 0.5, 2.0, 1.5, 0.25)
        entry_price = col_c.number_input("Planned Entry (₹)", value=float(row["Close"]), step=1.0)
        stop_price = st.number_input(
            f"Structural Stop-Loss (₹) — 40W EMA is ₹{row['EMA40_W']}",
            value=float(row["Struct_Stop"]),
            step=1.0,
        )

        if entry_price > stop_price > 0:
            risk_per_share = entry_price - stop_price
            stop_dist = (risk_per_share / entry_price) * 100.0
            max_loss_rs = capital * (risk_pct / 100.0)
            qty = int(max_loss_rs // risk_per_share)
            position_val = qty * entry_price
            alloc_pct = (position_val / capital) * 100.0

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Max Risk (₹)", f"₹{max_loss_rs:,.0f}")
            m2.metric("Stop Distance", f"{stop_dist:.1f}%")
            m3.metric("Quantity", f"{qty:,} shares")
            m4.metric("Position Size", f"₹{position_val:,.0f} ({alloc_pct:.1f}%)")
            st.caption("Exit rule: No fixed upside cap — trail open winners on weekly closes below the 40-week EMA.")
        else:
            st.error("Stop-loss must be strictly below the entry price.")
    else:
        st.info("Adjust filters to select a stock.")
