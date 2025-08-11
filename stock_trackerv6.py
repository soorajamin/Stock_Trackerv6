# app.py
# Unified trend + waves + backtest + projection + news + chat (single-file, modular)
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import math
import io
import requests

# optional libs
try:
    from scipy.signal import find_peaks
except Exception:
    find_peaks = None

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    SIA = SentimentIntensityAnalyzer()
    VADER_AVAILABLE = True
except Exception:
    SIA = None
    VADER_AVAILABLE = False

try:
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except Exception:
    PLOTLY_AVAILABLE = False

st.set_page_config(page_title="Unified Stock Analysis", layout="wide")
st.title("Unified Stock Analysis — Trend + Waves + Backtest + Projection + News + Chat")

# -----------------------
# Helpers: fetch, cache
# -----------------------
@st.cache_data(ttl=60*30)
def fetch_info(sym: str) -> dict:
    try:
        return yf.Ticker(sym).info
    except Exception:
        return {}

@st.cache_data(ttl=60*30)
def fetch_history(sym: str, start=None, end=None, period="max") -> pd.DataFrame:
    try:
        t = yf.Ticker(sym)
        if start and end:
            return t.history(start=start, end=end)
        return t.history(period=period)
    except Exception:
        return pd.DataFrame()

# -----------------------
# Scoring proxies (kept simple & transparent)
# -----------------------
def sustainability_proxy(info: dict) -> float:
    score = 5.0
    summary = (info.get("longBusinessSummary") or "").lower()
    sector = (info.get("sector") or "").lower()
    if any(k in summary for k in ("renew", "sustain", "solar", "wind", "green")):
        score += 2.0
    if any(x in sector for x in ("energy", "oil", "mining", "metals", "utilities")):
        score -= 1.0
    payout = info.get("payoutRatio")
    if payout and payout < 0.1:
        score += 0.3
    return float(max(0, min(10, round(score, 1))))

def geopolitical_proxy(info: dict) -> float:
    score = 5.0
    sector = (info.get("sector") or "").lower()
    if any(x in sector for x in ("technology", "software", "it", "pharmaceutical", "healthcare")):
        score += 1.5
    if any(x in sector for x in ("oil", "mining", "metals", "steel", "shipping")):
        score -= 1.5
    return float(max(0, min(10, round(score, 1))))

def combined_score(sust, geo, w_s=0.6, w_g=0.4):
    if (w_s + w_g) == 0:
        return round((sust + geo) / 2, 1)
    return round((w_s * sust + w_g * geo) / (w_s + w_g), 2)

# -----------------------
# Elliott detection (naive) — peaks & troughs
# -----------------------
def detect_peaks_troughs(series: pd.Series, distance=10):
    if series is None or series.empty or find_peaks is None:
        return [], []
    arr = series.values
    pk_idx, _ = find_peaks(arr, distance=distance)
    tr_idx, _ = find_peaks(-arr, distance=distance)
    peaks = series.index[pk_idx].tolist()
    troughs = series.index[tr_idx].tolist()
    return peaks, troughs

# -----------------------
# Kondratiev-like long trend (monthly linear fit)
# -----------------------
def kondratiev_trend(series: pd.Series):
    if series is None or series.empty:
        return None, None
    monthly = series.resample('M').last().dropna()
    if len(monthly) < 12:
        return monthly, None
    x = np.arange(len(monthly))
    y = np.log(monthly.values)
    A = np.vstack([x, np.ones_like(x)]).T
    m, c = np.linalg.lstsq(A, y, rcond=None)[0]
    fitted = np.exp(m * x + c)
    fitted_index = monthly.index
    fitted_series = pd.Series(fitted, index=fitted_index)
    return monthly, fitted_series

# -----------------------
# Backtest (buy & hold) simulate portfolio of single stock as per allocation
# -----------------------
def simulate_single_buy_hold(symbol: str, start_date: datetime.date, end_date: datetime.date, invest_amount: float):
    hist = fetch_history(symbol, start=start_date.isoformat(), end=(end_date + timedelta(days=1)).isoformat())
    if hist is None or hist.empty:
        return pd.Series(dtype=float), {}
    buy_price = float(hist['Close'].dropna().iloc[0])
    shares = math.floor(invest_amount / buy_price) if buy_price > 0 else 0
    # daily portfolio value
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    values = []
    for d in dates:
        # get price asof date
        try:
            price = float(hist['Close'].asof(d))
            if math.isnan(price):
                price = np.nan
        except Exception:
            price = np.nan
        values.append(shares * price if not np.isnan(price) else np.nan)
    series = pd.Series(values, index=dates).fillna(method='ffill').fillna(0.0)
    holdings = {"buy_price": buy_price, "shares": shares}
    return series, holdings

# -----------------------
# Monte Carlo GBM projection (applied to single stock price)
# -----------------------
def monte_carlo_price_projection(last_price: float, mu: float, sigma: float, years=50, sims=500, steps_per_year=12):
    dt = 1 / steps_per_year
    n_steps = int(years * steps_per_year)
    results = np.zeros((sims, n_steps + 1))
    results[:, 0] = last_price
    for t in range(1, n_steps + 1):
        z = np.random.normal(size=sims)
        results[:, t] = results[:, t-1] * np.exp((mu - 0.5 * sigma * sigma) * dt + sigma * np.sqrt(dt) * z)
    times = np.linspace(0, years, n_steps + 1)
    median = np.median(results, axis=0)
    p10 = np.percentile(results, 10, axis=0)
    p90 = np.percentile(results, 90, axis=0)
    return {"times": times, "median": median, "p10": p10, "p90": p90, "raw": results}

# -----------------------
# News via NewsData.io (free) — optional key in sidebar
# -----------------------
def fetch_news(sym: str, api_key: str, max_items=6):
    if not api_key:
        return ["(No API key set for NewsData.io)"], {}
    q = sym.replace(".NS", "")
    url = "https://newsdata.io/api/1/news"
    params = {"q": q, "apikey": api_key, "language": "en", "page": 0}
    try:
        r = requests.get(url, params=params, timeout=8)
        if r.status_code != 200:
            return [f"(News fetch failed: {r.status_code})"], {}
        j = r.json()
        results = j.get("results", [])[:max_items]
        headlines = []
        for it in results:
            title = it.get("title") or it.get("description") or ""
            pub = it.get("pubDate") or it.get("date")
            if pub:
                pub = pub.split("T")[0]
            headlines.append(f"{pub or ''} - {title}")
        meta = {"totalResults": j.get("totalResults", None)}
        if 'X-RateLimit-Remaining' in r.headers:
            meta['remaining'] = r.headers['X-RateLimit-Remaining']
        return headlines or ["(No recent news)"], meta
    except Exception as e:
        return [f"(News fetch error: {e})"], {}

# -----------------------
# Sidebar / UI controls
# -----------------------
st.sidebar.header("Universe & Scoring")
default_universe = "RELIANCE.NS,TCS.NS,INFY.NS,HDFCBANK.NS,ITC.NS,LT.NS,SBIN.NS,BHARTIARTL.NS"
symbols_text = st.sidebar.text_area("Tickers (comma-separated, use .NS for NSE)", value=default_universe, height=140)
symbols = [s.strip().upper() for s in symbols_text.split(",") if s.strip()]

w_s = st.sidebar.slider("Sustainability weight", 0.0, 1.0, 0.6, 0.05)
w_g = st.sidebar.slider("Geopolitics weight", 0.0, 1.0, 0.4, 0.05)

st.sidebar.subheader("News (NewsData.io)")
news_api_key = st.sidebar.text_input("NewsData.io API key (optional)", type="password")
st.sidebar.markdown("Get a free key at https://newsdata.io/")

st.sidebar.subheader("Projection settings")
mc_sims = st.sidebar.number_input("MonteCarlo sims", min_value=100, max_value=2000, value=500, step=100)
mc_steps = st.sidebar.selectbox("MC steps per year", [1, 4, 12], index=2)

# usage counter
if "news_calls" not in st.session_state:
    st.session_state.news_calls = 0

# -----------------------
# Build universe table (scores)
# -----------------------
universe_rows = []
for sym in symbols:
    info = fetch_info(sym)
    sust = sustainability_proxy(info)
    geo = geopolitical_proxy(info)
    base = combined_score(sust, geo, w_s, w_g)
    # news headlines & sentiment (if key)
    headlines, meta = fetch_news(sym, news_api_key, max_items=4) if news_api_key else ([], {})
    if news_api_key:
        st.session_state.news_calls += 1
    sentiment = 0.0
    if VADER_AVAILABLE and headlines and headlines[0] and not headlines[0].startswith("("):
        txts = [h.split(" - ", 1)[-1] for h in headlines]
        vals = [SIA.polarity_scores(t)['compound'] for t in txts]
        sentiment = float(np.mean(vals)) if vals else 0.0
    # small sentiment adjustment
    adj = base + (sentiment * 0.1 * base)  # modest adjustment
    adj = max(0, min(10, round(adj, 2)))
    universe_rows.append({
        "symbol": sym,
        "name": info.get("shortName") or sym,
        "sustainability": sust,
        "geopolitical": geo,
        "base_score": base,
        "sentiment": round(sentiment, 3),
        "adjusted_score": adj,
        "headlines": headlines,
        "news_meta": meta
    })

df_universe = pd.DataFrame(sorted(universe_rows, key=lambda x: x['adjusted_score'], reverse=True))
st.subheader("Universe (sorted by adjusted score)")
st.write(f"Session news calls used: **{st.session_state.news_calls}**")
st.dataframe(df_universe[["symbol", "name", "sustainability", "geopolitical", "base_score", "sentiment", "adjusted_score"]])

# -----------------------
# Select stock for detailed view (acts like click)
# -----------------------
st.markdown("---")
selected = st.selectbox("Select a stock to view details", options=df_universe['symbol'].tolist())

if selected:
    # fetch data
    info = fetch_info(selected)
    name = info.get("shortName") or info.get("longName") or selected
    st.header(f"{name} — {selected}")

    # date range selector for the main chart
    end_date = datetime.today().date()
    start_default = end_date - timedelta(days=365*2)
    start_date = st.date_input("Chart start date", value=start_default)
    end_date = st.date_input("Chart end date", value=end_date)
    if start_date >= end_date:
        st.error("Start date must be before end date.")
    else:
        hist = fetch_history(selected, start=start_date.isoformat(), end=(end_date + timedelta(days=1)).isoformat())
        if hist is None or hist.empty:
            st.warning("No historical data for selected range.")
        else:
            price_series = hist['Close'].dropna()

            # -----------------------
            # Compute overlays
            # -----------------------
            # Elliott (peaks/troughs)
            peaks, troughs = detect_peaks_troughs(price_series, distance=max(5, int(len(price_series)/50)))

            # Kondratiev trend
            monthly, kond_trend = kondratiev_trend(price_series)

            # Backtest: simulate buying at start_date with 10000 INR and get series
            invest_amount = st.number_input("Simulate invest amount for backtest (INR)", min_value=1000.0, value=10000.0, step=1000.0)
            bt_series, holdings = simulate_single_buy_hold(selected, start_date, end_date, invest_amount)

            # Projection: estimate mu & sigma from last 5 years monthly returns if available
            hist5y = fetch_history(selected, period="5y")
            if hist5y is not None and not hist5y.empty:
                monthly_ret = hist5y['Close'].resample('M').last().pct_change().dropna()
                mu = monthly_ret.mean() * 12
                sigma = monthly_ret.std() * np.sqrt(12)
            else:
                mu = 0.07
                sigma = 0.2
            last_price = float(price_series.iloc[-1])
            proj_years = st.number_input("Projection horizon (years)", min_value=1, max_value=50, value=10)
            if st.button("Run projection (Monte Carlo)"):
                with st.spinner("Running Monte Carlo..."):
                    mc = monte_carlo_price_projection(last_price, mu, sigma, years=int(proj_years), sims=int(mc_sims), steps_per_year=int(mc_steps))
            else:
                mc = None

            # -----------------------
            # Unified Plotly chart (if plotly is available)
            # -----------------------
            if PLOTLY_AVAILABLE:
                fig = go.Figure()
                # price trace
                fig.add_trace(go.Scatter(x=price_series.index, y=price_series.values,
                                         mode='lines', name='Price', line=dict(color='black')))

                # peaks & troughs markers
                if peaks:
                    fig.add_trace(go.Scatter(x=peaks, y=price_series.loc[peaks], mode='markers',
                                             name='Elliott Peaks', marker=dict(color='blue', size=8, symbol='triangle-up')))
                if troughs:
                    fig.add_trace(go.Scatter(x=troughs, y=price_series.loc[troughs], mode='markers',
                                             name='Elliott Troughs', marker=dict(color='blue', size=8, symbol='triangle-down')))

                # kondratiev trend
                if kond_trend is not None:
                    # align index possibly different; reindex to price_series index by interpolation
                    kond_interp = kond_trend.reindex(price_series.index, method='nearest', tolerance=pd.Timedelta('31D'))
                    fig.add_trace(go.Scatter(x=kond_interp.index, y=kond_interp.values,
                                             mode='lines', name='Kondratiev trend', line=dict(color='orange', dash='dot')))

                # backtest series (normalize to price for overlay)
                if bt_series is not None and not bt_series.empty:
                    # normalize bt_series so that its first value equals first price
                    if bt_series.iloc[0] > 0:
                        norm_bt = bt_series / bt_series.iloc[0] * price_series.iloc[0]
                        fig.add_trace(go.Scatter(x=norm_bt.index, y=norm_bt.values,
                                                 mode='lines', name=f'Backtest (invest {invest_amount})', line=dict(color='green')))

                # projection median and bands (if computed)
                if mc is not None:
                    # convert mc times into dates anchored at last price date
                    last_date = price_series.index[-1]
                    steps = len(mc['median'])
                    # assume steps are equal intervals in years
                    dates_proj = [last_date + pd.DateOffset(months=int(i * 12 / (steps-1))) for i in range(steps)]
                    fig.add_trace(go.Scatter(x=dates_proj, y=mc['median'], mode='lines', name='Projection median', line=dict(color='purple')))
                    fig.add_trace(go.Scatter(x=dates_proj, y=mc['p90'], mode='lines', name='Projection 90pct', line=dict(color='purple', dash='dash')))
                    fig.add_trace(go.Scatter(x=dates_proj, y=mc['p10'], mode='lines', name='Projection 10pct', line=dict(color='purple', dash='dot')))
                    # shading between p10 and p90
                    fig.add_trace(go.Scatter(x=dates_proj + dates_proj[::-1],
                                             y=list(mc['p90']) + list(mc['p10'][::-1]),
                                             fill='toself', fillcolor='rgba(128,0,128,0.1)', line=dict(color='rgba(255,255,255,0)'),
                                             hoverinfo="skip", showlegend=False, name='Projection band'))

                fig.update_layout(title=f"{name} price & overlays", xaxis_title="Date", yaxis_title="Price",
                                  legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
                st.plotly_chart(fig, use_container_width=True)
            else:
                # fallback to Streamlit line_charts if plotly not available - simpler visuals
                st.line_chart(price_series)

            # -----------------------
            # Detailed stats & headlines
            # -----------------------
            st.subheader("Key stats")
            cols = st.columns(3)
            with cols[0]:
                st.write("Market cap")
                mc = info.get("marketCap")
                st.write(f"{mc:,}" if mc else "N/A")
            with cols[1]:
                st.write("Trailing P/E")
                st.write(info.get("trailingPE") or "N/A")
            with cols[2]:
                st.write("Dividend Yield")
                dy = info.get("dividendYield")
                st.write(f"{round(dy*100,2)}%" if dy else "N/A")

            st.subheader("Recent news")
            headlines, meta = fetch_news(selected, news_api_key, max_items=6) if news_api_key else (["(No API key set)"], {})
            if news_api_key:
                st.session_state.news_calls += 1
            for h in headlines:
                st.write(h)
            if VADER_AVAILABLE and headlines and not headlines[0].startswith("("):
                scores = [SIA.polarity_scores(h.split(" - ",1)[-1])['compound'] for h in headlines]
                st.write("Headline sentiment (avg):", round(float(np.mean(scores)), 3))

            # -----------------------
            # Chat assistant (context-aware)
            # -----------------------
            st.markdown("---")
            st.subheader("Chat assistant (about selected stock)")
            user_q = st.text_input("Ask (e.g., 'best stock', 'recent performance', 'tell me about the company')", key="chat2")
            if st.button("Ask", key="askbtn"):
                q = user_q.lower().strip()
                answered = False

                # helper functions
                def best_stock_answer():
                    top = df_universe.iloc[0]
                    return f"Top stock by adjusted score: {top['name']} ({top['symbol']}) — score {top['adjusted_score']}/10."

                def recent_perf(sym, days=90):
                    h = fetch_history(sym, start=(datetime.today().date()-timedelta(days=days)).isoformat(), end=(datetime.today().date()+timedelta(days=1)).isoformat())
                    if h is None or h.empty:
                        return f"No data for {sym}."
                    start_p = float(h['Close'].dropna().iloc[0])
                    end_p = float(h['Close'].dropna().iloc[-1])
                    pct = ((end_p/start_p)-1)*100
                    vol = h['Close'].pct_change().std()
                    return f"{sym} price changed from {start_p:.2f} to {end_p:.2f} over {days} days (~{pct:.2f}%). Volatility (daily std): {vol:.4f}"

                def company_info(sym):
                    inf = fetch_info(sym)
                    name = inf.get("shortName") or inf.get("longName") or sym
                    sector = inf.get("sector") or "N/A"
                    industry = inf.get("industry") or "N/A"
                    summary = inf.get("longBusinessSummary") or "No summary available."
                    return f"{name} ({sym})\nSector: {sector}\nIndustry: {industry}\n\n{summary[:1000]}{'...' if len(summary)>1000 else ''}"

                # pattern matching
                if any(kw in q for kw in ("best stock", "which is best", "top stock", "recommend")):
                    st.write(best_stock_answer()); answered = True

                if not answered:
                    if selected.lower() in q or any(selected.replace(".NS","").lower() in q):
                        if any(kw in q for kw in ("recent", "performance", "past", "last", "change", "movement")):
                            st.write(recent_perf(selected, days=90)); answered = True
                        if any(kw in q for kw in ("tell me about", "company", "who is", "about")):
                            st.write(company_info(selected)); answered = True

                if not answered and any(kw in q for kw in ("buy", "hold", "sell", "should i")):
                    st.write("I cannot give financial advice. Consider these factors:\n"
                             "- Adjusted score from sustainability & geopolitics.\n"
                             "- Recent price trend & volatility.\n"
                             "- Company fundamentals (PE, debt, cashflow) and your risk tolerance.\n"
                             "- Consider dollar-cost averaging or a small test position."); answered = True

                if not answered:
                    st.write("Sorry — couldn't interpret. Try: 'Which is the best stock?', 'Tell me about RELIANCE.NS recent performance', or 'Tell me about TCS.NS company'.")

# Footer
st.markdown("---")
st.write("Notes: This is an educational tool. Elliott & Kondratiev overlays are heuristic. Projections are probabilistic and speculative. For production use, integrate professional data vendors and model validation.")
