import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import COMPANIES, COMPANY_COLORS

DATA_DIR = Path("data")
RAW = DATA_DIR / "raw"
PROCESSED = DATA_DIR / "processed"

# ── Page Config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Market GNN-LSTM",
    page_icon="M",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 1rem;
        max-width: 1200px;
    }
    h1, h2, h3 { font-weight: 600; }

    .metric-card {
        background: #111318;
        border-radius: 8px;
        padding: 1rem 1.1rem;
        border: 1px solid rgba(255,255,255,0.08);
        text-align: center;
    }
    .metric-card .value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #e8edf2;
    }
    .metric-card .label {
        font-size: 0.82rem;
        color: #8892b0;
        margin-top: 0.25rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .sentiment-positive { color: #00c853; font-weight: 600; }
    .sentiment-negative { color: #ff1744; font-weight: 600; }
    .sentiment-neutral  { color: #90a4ae; }

    div[data-testid="stSidebar"] { background: #0b0d10; }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
    }
</style>
""", unsafe_allow_html=True)


# ── Data Loading (cached) ─────────────────────────────────────────
@st.cache_data
def load_stock_raw():
    path = RAW / "stock_prices.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df.sort_values("Date")


@st.cache_data
def load_stock_processed():
    path = PROCESSED / "stock_processed.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df.sort_values("Date")


@st.cache_data
def load_news():
    path = RAW / "news_headlines.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df.sort_values("Date", ascending=False)


@st.cache_data
def load_sentiment():
    path = PROCESSED / "news_sentiment.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


@st.cache_data
def load_daily_features():
    path = PROCESSED / "news_daily_features.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


@st.cache_data
def load_graph():
    path = PROCESSED / "stock_graph.gpickle"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_model_meta():
    path = PROCESSED / "hybrid_model.meta.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_eval_results():
    """Load the persisted full-evaluation comparison JSON.
    Written by src/evaluate.py after every training run."""
    path = PROCESSED / "evaluation_results.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Market GNN-LSTM")
    st.markdown("---")
    st.markdown("### Navigation")
    page = st.radio(
        "Select Page",
        ["Overview", "Stock Analysis", "News and Sentiment",
         "Market Graph", "Model Performance", "Predictions"],
        label_visibility="collapsed",
    )
    st.markdown("---")

    # Company filter
    st.markdown("### Filters")
    selected_companies = st.multiselect(
        "Companies",
        COMPANIES,
        default=COMPANIES,
    )

    meta = load_model_meta()
    if meta:
        st.markdown("---")
        st.markdown("### Model Info")
        st.caption(f"MSE: `{meta['validation_mse']:.6f}`")
        st.caption(f"Trend Acc: `{meta['trend_accuracy']:.2%}`")
        st.caption(f"Seq Length: `{meta['signature']['seq_len']}` days")


# ── Page: Overview ────────────────────────────────────────────────
def page_overview():
    st.markdown("# Market GNN-LSTM")
    st.markdown("Hybrid LSTM + Graph Neural Network for stock price prediction")
    st.markdown("---")

    stock  = load_stock_raw()
    news   = load_news()
    meta   = load_model_meta()
    daily  = load_daily_features()
    eval_r = load_eval_results()          # ← full evaluation results JSON

    if stock is not None and not stock.empty:
        stock_start = stock["Date"].min().strftime('%Y-%m-%d')
        stock_end = stock["Date"].max().strftime('%Y-%m-%d')
        st.info(f"Dataset timespan: `{stock_start}` to `{stock_end}`")
    
    if st.button("Fetch Recent News Updates", type="secondary"):
        with st.spinner("Running fast multi-threaded GDELT bulk scanner..."):
            import subprocess
            subprocess.run(
                ["conda", "run", "-n", "aiml_cuda", "python", "main.py", "--bulk-news", "--rss-news", "--skip-stock"],
                capture_output=True
            )
            st.success("News scraped! Please completely reload the page cache to see the latest headlines.")

    # ── Top row: dataset stats + best-model accuracy ─────────────
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        n_stocks = len(stock["company"].unique()) if stock is not None else 0
        st.markdown(f"""<div class="metric-card">
            <div class="value">{n_stocks}</div>
            <div class="label">Companies Tracked</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        n_days = len(stock["Date"].unique()) if stock is not None else 0
        st.markdown(f"""<div class="metric-card">
            <div class="value">{n_days:,}</div>
            <div class="label">Trading Days</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        n_news = len(news) if news is not None else 0
        st.markdown(f"""<div class="metric-card">
            <div class="value">{n_news:,}</div>
            <div class="label">News Headlines</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        # Prefer full-eval trend accuracy over meta-only value
        if eval_r and "LSTM + GNN" in eval_r:
            acc = eval_r["LSTM + GNN"]["trend_acc"]
        elif meta:
            acc = meta["trend_accuracy"]
        else:
            acc = 0.0
        st.markdown(f"""<div class="metric-card">
            <div class="value">{acc:.1%}</div>
            <div class="label">Hybrid Trend Accuracy</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")

    # ── Full Evaluation comparison cards (bottom overview row) ────
    if eval_r:
        st.markdown("### Full Evaluation")
        _MODEL_ORDER = ["LSTM", "GNN", "LSTM+GNN (no news)", "LSTM + GNN"]
        _MODEL_GRADIENT = {
            "LSTM":              "#111318",
            "GNN":               "#111318",
            "LSTM+GNN (no news)": "#111318",
            "LSTM + GNN":        "#111318",
        }
        eval_cols = st.columns(len(_MODEL_ORDER))
        for col, label in zip(eval_cols, _MODEL_ORDER):
            if label not in eval_r:
                continue
            r = eval_r[label]
            grad  = _MODEL_GRADIENT.get(label, "")
            mse   = r['mse']
            trend = r['trend_acc']
            vol   = r['vol_err']
            # news delta badge only for the full hybrid
            delta_html = ""
            if label == "LSTM + GNN" and "delta_mse" in r:
                sign = "+" if r['delta_mse'] > 0 else ""
                delta_html = (
                    f"<div style='margin-top:0.5rem;font-size:0.74rem;"
                    f"color:#00c853;letter-spacing:0.4px;'>"
                    f"News: MSE {sign}{r['delta_mse']:.6f}"
                    f" / Acc {r['delta_acc']:+.1%}</div>"
                )
            with col:
                st.markdown(f"""
<div style="background:{grad};border-radius:12px;padding:1rem 1.2rem;
border:1px solid rgba(255,255,255,0.08);box-shadow:0 4px 20px rgba(0,0,0,.35);">
  <div style="font-size:1.1rem;font-weight:700;color:#cdd6f4;
              margin-bottom:.6rem;">{label}</div>
  <div style="display:flex;flex-direction:column;gap:.25rem;">
    <div style="font-size:.78rem;color:#8892b0;">MSE
      <span style="float:right;color:#e0e0e0;font-weight:600;">{mse:.6f}</span>
    </div>
    <div style="font-size:.78rem;color:#8892b0;">Trend Acc
      <span style="float:right;color:#e0e0e0;font-weight:600;">{trend:.1%}</span>
    </div>
    <div style="font-size:.78rem;color:#8892b0;">Vol Error
      <span style="float:right;color:#e0e0e0;font-weight:600;">{vol:.6f}</span>
    </div>
  </div>
  {delta_html}
</div>""", unsafe_allow_html=True)
    else:
        # Fallback: show meta-only hybrid MSE card when eval JSON not yet generated
        if meta:
            st.info(
                f"Full evaluation data not found. "
                f"Run the training pipeline to generate comparison stats. "
                f"Currently showing hybrid-only: "
                f"**MSE {meta['validation_mse']:.6f}** / "
                f"**Trend Acc {meta['trend_accuracy']:.1%}**"
            )

    st.markdown("")

    # ── Price overview chart ──────────────────────────────────────
    if stock is not None:
        st.markdown("### Stock Price History")
        fig = go.Figure()
        for company in selected_companies:
            comp_data = stock[stock["company"] == company]
            fig.add_trace(go.Scatter(
                x=comp_data["Date"], y=comp_data["Close"],
                name=company, mode="lines",
                line=dict(color=COMPANY_COLORS.get(company, "#888"), width=2),
            ))
        fig.update_layout(
            template="plotly_dark",
            height=450,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(title="Close Price (INR)", gridcolor="rgba(255,255,255,0.05)"),
            legend=dict(orientation="h", y=1.1),
            margin=dict(l=20, r=20, t=30, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Sentiment overview ────────────────────────────────────────
    if daily is not None:
        st.markdown("### Daily News Coverage")
        news_agg = daily.groupby("Date")["news_count"].sum().reset_index()
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            x=news_agg["Date"], y=news_agg["news_count"],
            marker_color="rgba(0,210,255,0.5)",
            name="Articles / day",
        ))
        fig2.update_layout(
            template="plotly_dark", height=250,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(title="Article Count", gridcolor="rgba(255,255,255,0.05)"),
            margin=dict(l=20, r=20, t=10, b=20),
        )
        st.plotly_chart(fig2, use_container_width=True)


# ── Page: Stock Analysis ──────────────────────────────────────────
def page_stock_analysis():
    st.markdown("# Stock Analysis")
    st.markdown("---")

    stock = load_stock_processed()
    if stock is None:
        st.warning("No processed stock data found. Run the pipeline first.")
        return

    company = st.selectbox("Select Company", selected_companies)
    comp = stock[stock["company"] == company].copy()

    # OHLC Candlestick
    st.markdown(f"### {company} - Price Chart")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        vertical_spacing=0.03, row_heights=[0.7, 0.3])
    fig.add_trace(go.Candlestick(
        x=comp["Date"], open=comp["Open"], high=comp["High"],
        low=comp["Low"], close=comp["Close"], name="OHLC",
        increasing_line_color="#00c853", decreasing_line_color="#ff1744",
    ), row=1, col=1)

    if "Volume" in comp.columns:
        fig.add_trace(go.Bar(
            x=comp["Date"], y=comp["Volume"], name="Volume",
            marker_color="rgba(0,210,255,0.3)",
        ), row=2, col=1)

    fig.update_layout(
        template="plotly_dark", height=550,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis_rangeslider_visible=False, showlegend=False,
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Technical indicators
    st.markdown(f"### {company} - Technical Indicators")
    col1, col2 = st.columns(2)
    with col1:
        if "return_1d" in comp.columns:
            fig_ret = go.Figure()
            fig_ret.add_trace(go.Scatter(
                x=comp["Date"], y=comp["return_1d"], mode="lines",
                line=dict(color="#00d2ff", width=1.5), name="Daily Return",
            ))
            fig_ret.update_layout(
                title="Daily Returns", template="plotly_dark", height=300,
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_ret, use_container_width=True)

    with col2:
        if "volatility_7d" in comp.columns:
            fig_vol = go.Figure()
            fig_vol.add_trace(go.Scatter(
                x=comp["Date"], y=comp["volatility_7d"], mode="lines",
                fill="tozeroy", line=dict(color="#ff6f00", width=1.5),
                fillcolor="rgba(255,111,0,0.15)", name="7d Volatility",
            ))
            fig_vol.update_layout(
                title="7-Day Volatility", template="plotly_dark", height=300,
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_vol, use_container_width=True)


# ── Page: News & Sentiment ────────────────────────────────────────
def page_sentiment():
    st.markdown("# News and Sentiment")
    st.markdown("---")

    daily = load_daily_features()
    news = load_news()
    sentiment = load_sentiment()

    if daily is None:
        st.warning("No sentiment data found. Run the pipeline first.")
        return

    company = st.selectbox("Select Company", selected_companies, key="sent_company")
    comp_daily = daily[daily["company"] == company].copy()

    # Sentiment timeline
    st.markdown(f"### {company} - Sentiment Timeline")
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        vertical_spacing=0.06, row_heights=[0.4, 0.3, 0.3],
                        subplot_titles=("Average Sentiment", "News Count", "News Spike (Z-Score)"))
    fig.add_trace(go.Scatter(
        x=comp_daily["Date"], y=comp_daily["avg_sentiment"],
        mode="lines", name="Avg Sentiment",
        line=dict(color="#00d2ff", width=1.5),
    ), row=1, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.2)", row=1, col=1)

    fig.add_trace(go.Bar(
        x=comp_daily["Date"], y=comp_daily["news_count"],
        name="News Count", marker_color="rgba(58,123,213,0.5)",
    ), row=2, col=1)

    if "news_spike" in comp_daily.columns:
        colors = ["#ff1744" if v > 2 else "rgba(0,210,255,0.5)" for v in comp_daily["news_spike"]]
        fig.add_trace(go.Bar(
            x=comp_daily["Date"], y=comp_daily["news_spike"],
            name="News Spike", marker_color=colors,
        ), row=3, col=1)
        fig.add_hline(y=2, line_dash="dash", line_color="#ff1744",
                      annotation_text="Spike threshold", row=3, col=1)

    fig.update_layout(
        template="plotly_dark", height=650, showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Sentiment momentum
    st.markdown(f"### {company} - Sentiment Momentum (3d - 7d)")
    if "sentiment_momentum" in comp_daily.columns:
        fig_mom = go.Figure()
        mom = comp_daily["sentiment_momentum"]
        fig_mom.add_trace(go.Scatter(
            x=comp_daily["Date"], y=mom, mode="lines",
            fill="tozeroy", name="Momentum",
            line=dict(color="#7c4dff", width=1.5),
            fillcolor="rgba(124,77,255,0.15)",
        ))
        fig_mom.update_layout(
            template="plotly_dark", height=250,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=10, b=20),
        )
        st.plotly_chart(fig_mom, use_container_width=True)

    # Recent headlines
    if news is not None:
        st.markdown(f"### {company} - Recent Headlines")
        comp_news = news[news["company"] == company].head(20)
        if comp_news.empty:
            st.info("No headlines found for this company.")
        else:
            for _, row in comp_news.iterrows():
                date_str = row["Date"].strftime("%Y-%m-%d") if pd.notna(row["Date"]) else "N/A"
                st.markdown(f"**{date_str}** - {row['headline'][:120]}")


# ── Page: Market Graph ────────────────────────────────────────────
def page_graph():
    st.markdown("# Market Correlation Graph")
    st.markdown("---")

    G = load_graph()
    if G is None:
        st.warning("No graph data found. Run the pipeline first.")
        return

    st.markdown("Nodes = companies, edges = correlation strength. "
                "Thicker edges = stronger price correlation.")

    # Build interactive graph with Plotly
    import networkx as nx
    pos = nx.spring_layout(G, seed=42)

    # Edges
    edge_traces = []
    annotations = []
    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        weight = abs(data.get("weight", 0.5))
        corr = data.get("corr_30d", 0)
        news_co = data.get("news_cooccurrence", 0)

        edge_traces.append(go.Scatter(
            x=[x0, x1, None], y=[y0, y1, None],
            mode="lines",
            line=dict(width=max(weight * 8, 1), color=f"rgba(150,150,200,{min(weight + 0.2, 0.8)})"),
            hoverinfo="text",
            text=f"{u} - {v}<br>Correlation: {corr:.3f}<br>News co-occur: {news_co:.3f}",
            showlegend=False,
        ))
        # Edge label
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        annotations.append(dict(
            x=mx, y=my, text=f"{weight:.2f}",
            showarrow=False, font=dict(size=10, color="#8892b0"),
        ))

    # Nodes
    node_x = [pos[c][0] for c in G.nodes()]
    node_y = [pos[c][1] for c in G.nodes()]
    node_colors = [COMPANY_COLORS.get(c, "#888") for c in G.nodes()]

    node_trace = go.Scatter(
        x=node_x, y=node_y, mode="markers+text",
        marker=dict(size=40, color=node_colors,
                    line=dict(width=2, color="rgba(255,255,255,0.3)")),
        text=list(G.nodes()),
        textposition="middle center",
        textfont=dict(size=12, color="white", family="Inter"),
        hoverinfo="text",
        hovertext=[f"{c}" for c in G.nodes()],
    )

    fig = go.Figure(data=edge_traces + [node_trace])
    fig.update_layout(
        template="plotly_dark", height=550,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        annotations=annotations,
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Edge details table
    st.markdown("### Edge Details")
    rows = []
    for u, v, data in G.edges(data=True):
        rows.append({
            "Pair": f"{u} - {v}",
            "Correlation (30d)": f"{data.get('corr_30d', 0):.3f}",
            "News Co-occurrence": f"{data.get('news_cooccurrence', 0):.3f}",
            "Weight": f"{abs(data.get('weight', 0)):.3f}",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ── Page: Model Performance ───────────────────────────────────────
def page_model():
    st.markdown("# Model Performance")
    st.markdown("---")

    meta = load_model_meta()

    if meta is None:
        st.warning("No model metadata found. Train the model first.")
        return

    # Metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""<div class="metric-card">
            <div class="value">{meta['validation_mse']:.6f}</div>
            <div class="label">Validation MSE</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="metric-card">
            <div class="value">{meta['trend_accuracy']:.1%}</div>
            <div class="label">Trend Accuracy</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="metric-card">
            <div class="value">{meta['signature']['seq_len']}d</div>
            <div class="label">Sequence Length</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")

    # Architecture diagram
    st.markdown("### Model Architecture")
    st.markdown("""
    ```
    Input: [batch, 15 companies, 30 days, features]
        LSTM encoder -> company embedding
        LSTM head -> baseline prediction
        GAT-GNN -> graph correction
        Gate -> blend weight
    Output: [batch, 15 companies, 1] next-day close
    ```
    """)

    # Training config
    st.markdown("### Training Configuration")
    sig = meta["signature"]
    config_df = pd.DataFrame([
        {"Parameter": "Companies", "Value": ", ".join(sig["companies"])},
        {"Parameter": "Features", "Value": f"{len(sig['features'])} features"},
        {"Parameter": "Sequence Length", "Value": f"{sig['seq_len']} days"},
        {"Parameter": "Batch Size", "Value": str(sig["batch_size"])},
        {"Parameter": "Epochs", "Value": str(sig["epochs"])},
        {"Parameter": "Learning Rate", "Value": str(sig["learning_rate"])},
        {"Parameter": "Correlation Threshold", "Value": str(sig["corr_threshold"])},
    ])
    st.dataframe(config_df, use_container_width=True, hide_index=True)

    # Feature list
    st.markdown(f"### Input Features ({len(sig['features'])})")
    feat_df = pd.DataFrame([
        {"#": i + 1, "Feature": f, "Category": "Price/technical" if i < 12 else "News"}
        for i, f in enumerate(sig["features"])
    ])
    st.dataframe(feat_df, use_container_width=True, hide_index=True)

    # Evaluation images + live results table
    st.markdown("### Evaluation Results")
    eval_r = load_eval_results()
    if eval_r:
        st.markdown("#### Full Evaluation")
        _ORDER = ["LSTM", "GNN", "LSTM+GNN (no news)", "LSTM + GNN"]
        table_rows = []
        for lbl in _ORDER:
            if lbl not in eval_r:
                continue
            r = eval_r[lbl]
            news_contrib = ""
            if lbl == "LSTM + GNN" and "delta_mse" in r:
                news_contrib = (
                    f"MSE delta {r['delta_mse']:+.6f}  "
                    f"Acc delta {r['delta_acc']:+.1%}"
                )
            table_rows.append({
                "Model":             lbl,
                "MSE":               f"{r['mse']:.6f}",
                "Trend Accuracy":    f"{r['trend_acc']:.1%}",
                "Volatility Error":  f"{r['vol_err']:.6f}",
                "News Contribution": news_contrib,
            })
        if table_rows:
            st.dataframe(
                pd.DataFrame(table_rows),
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.info("Full evaluation results not found. Run the training pipeline to generate them.")

    eval_img = PROCESSED / "evaluation_chart.png"
    pred_img = PROCESSED / "prediction_plots.png"
    if eval_img.exists():
        st.image(str(eval_img), caption="Model Comparison: LSTM vs GNN vs Hybrid", use_container_width=True)
    if pred_img.exists():
        st.image(str(pred_img), caption="Actual vs Predicted Prices", use_container_width=True)


# ── Page: Predictions ─────────────────────────────────────────────
def page_predictions():
    st.markdown("# Predictions")
    st.markdown("---")

    model_path = PROCESSED / "hybrid_model.pt"
    graph_path = PROCESSED / "stock_graph.gpickle"
    stock_path = PROCESSED / "stock_processed.csv"

    if not all(p.exists() for p in [model_path, graph_path, stock_path]):
        st.warning("Model or data files missing. Run the full pipeline first.")
        return

    st.markdown("Generate next-day price predictions using the trained Hybrid LSTM+GNN model.")

    if st.button("Run Prediction", type="primary", use_container_width=True):
        with st.spinner("Loading model and generating predictions..."):
            from src.models.hybrid_model import HybridModel
            from src.train import (
                build_sequences,
                build_latest_sequence,
                build_graph_tensors,
                _load_model_state,
                FEATURES,
                SEQ_LEN,
                CLOSE_IDX,
            )

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            st.info(f"Using device: {device}")

            # Load & prepare data
            df = pd.read_csv(stock_path)
            df["Date"] = pd.to_datetime(df["Date"])
            if "has_news" not in df.columns and "news_count" in df.columns:
                df["has_news"] = (pd.to_numeric(df["news_count"], errors="coerce").fillna(0) > 0).astype(int)
            df = df.sort_values("Date")
            df_unscaled = df.copy()

            scale_feats = [f for f in FEATURES if f in df.columns]
            
            with open(PROCESSED / "scalers.pkl", "rb") as f:
                scalers = pickle.load(f)
                
            for company in df["company"].unique():
                mask = df["company"] == company
                scaler = scalers[company]
                df.loc[mask, scale_feats] = scaler.transform(df.loc[mask, scale_feats])

            X, y = build_sequences(df, SEQ_LEN)
            edge_index, edge_attr = build_graph_tensors(graph_path)
            edge_index = edge_index.to(device)
            edge_attr = edge_attr.to(device)

            # Load model
            model = HybridModel(
                num_companies=len(COMPANIES),
                input_size=len(FEATURES),
                edge_attr_dim=edge_attr.shape[1],
            ).to(device)
            model.load_state_dict(_load_model_state(model_path, device))
            model.eval()

            # Predict from the latest 30-day window.
            latest_seq = build_latest_sequence(df, SEQ_LEN)
            last_input = torch.from_numpy(latest_seq).to(device)
            with torch.no_grad():
                pred_rets = model(last_input, edge_index, edge_attr).squeeze(-1)
                prev_close_tensor = last_input[:, :, -1, CLOSE_IDX]
                # Convert return to absolute scaled price: P(t+1) = P(t) * (1 + R(t+1))
                pred = (prev_close_tensor * (1.0 + pred_rets)).cpu().numpy()[0]

            # Get the last actual close prices
            last_date = df["Date"].max()
            actual_last = latest_seq[0, :, -1, CLOSE_IDX]

            close_idx = scale_feats.index("Close")
            
            def invert_price(comp_idx, val):
                scaler = scalers[COMPANIES[comp_idx]]
                dummy = np.zeros((1, len(scale_feats)))
                dummy[0, close_idx] = val
                return scaler.inverse_transform(dummy)[0, close_idx]

            st.success("Prediction complete!")
            st.markdown(f"**Prediction date**: Next trading day after {last_date.strftime('%Y-%m-%d')}")

            # Results
            st.markdown("### Predicted Next-Day Close Prices (INR)")
            for start in range(0, len(COMPANIES), 3):
                cols = st.columns(3)
                for offset, col in enumerate(cols):
                    i = start + offset
                    if i >= len(COMPANIES):
                        continue
                    company = COMPANIES[i]
                    predicted = invert_price(i, pred[i])
                    actual = invert_price(i, actual_last[i])
                    direction = "Up" if predicted > actual else "Down"
                    with col:
                        st.metric(
                            label=f"{company} ({direction})",
                            value=f"INR {predicted:.2f}",
                            delta=f"INR {(predicted - actual):.2f}",
                        )

            # Prediction vs actual chart (last 50 samples)
            st.markdown("### Recent Predictions vs Actual (INR)")
            n_show = min(50, len(X))
            X_recent = torch.from_numpy(X[-n_show:]).to(device)
            with torch.no_grad():
                preds_rets_recent = model(X_recent, edge_index, edge_attr).squeeze(-1)
                prev_recent = X_recent[:, :, -1, CLOSE_IDX]
                preds_recent = (prev_recent * (1.0 + preds_rets_recent)).cpu().numpy()
            all_dates = sorted(df_unscaled["Date"].unique())
            recent_dates = all_dates[-n_show:]

            for company_idx, company in enumerate(COMPANIES):
                if company not in selected_companies:
                    continue
                
                pred_inr = [invert_price(company_idx, val) for val in preds_recent[:, company_idx]]
                comp_df = df_unscaled[df_unscaled["company"] == company].set_index("Date").reindex(recent_dates)

                fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.8, 0.2], vertical_spacing=0.05)
                
                fig.add_trace(go.Candlestick(
                    x=comp_df.index,
                    open=comp_df["Open"],
                    high=comp_df["High"],
                    low=comp_df["Low"],
                    close=comp_df["Close"],
                    name="Actual OHLC",
                    increasing_line_color="#00c853",
                    decreasing_line_color="#ff1744"
                ), row=1, col=1)

                fig.add_trace(go.Scatter(
                    x=comp_df.index,
                    y=pred_inr,
                    mode="lines+markers",
                    name="Predicted Close",
                    line=dict(color="#00d2ff", width=2, dash="dash"),
                    marker=dict(size=5, color="#00d2ff"),
                ), row=1, col=1)

                fig.add_trace(go.Bar(
                    x=comp_df.index, 
                    y=comp_df["Volume"], 
                    name="Volume", 
                    marker_color="rgba(150, 150, 150, 0.3)"
                ), row=2, col=1)

                fig.update_layout(
                    title=f"{company} Price & Volume", 
                    template="plotly_dark", height=400,
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(l=20, r=20, t=40, b=20),
                    legend=dict(orientation="h", y=1.12),
                    xaxis_rangeslider_visible=False
                )
                
                st.plotly_chart(fig, use_container_width=True)


# ── Router ────────────────────────────────────────────────────────
if page == "Overview":
    page_overview()
elif page == "Stock Analysis":
    page_stock_analysis()
elif page == "News and Sentiment":
    page_sentiment()
elif page == "Market Graph":
    page_graph()
elif page == "Model Performance":
    page_model()
elif page == "Predictions":
    page_predictions()
