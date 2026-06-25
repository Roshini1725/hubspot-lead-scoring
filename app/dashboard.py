"""
app/dashboard.py
----------------
HubSpot Lead Scoring Engine — Streamlit Dashboard
D2C E-commerce | Funnel-Stage Marketing Framework

Run: streamlit run app/dashboard.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.scoring_engine import LeadScoringEngine

st.set_page_config(
    page_title="HubSpot Lead Scoring Engine",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background-color: #0f1117; }

    .metric-card {
        background: linear-gradient(135deg, #1a1d2e 0%, #16213e 100%);
        border: 1px solid #2d3561;
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
    }
    .metric-card .label {
        font-size: 12px;
        color: #8892b0;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
        margin-bottom: 6px;
    }
    .metric-card .value {
        font-size: 32px;
        font-weight: 700;
        color: #ccd6f6;
    }
    .metric-card .sub {
        font-size: 12px;
        color: #64ffda;
        margin-top: 4px;
    }

    .hot-badge  { background:#ff4d4d22; color:#ff4d4d; border:1px solid #ff4d4d55;
                  border-radius:6px; padding:2px 10px; font-size:12px; font-weight:600; }
    .warm-badge { background:#ffb30022; color:#ffb300; border:1px solid #ffb30055;
                  border-radius:6px; padding:2px 10px; font-size:12px; font-weight:600; }
    .cold-badge { background:#00b4d822; color:#00b4d8; border:1px solid #00b4d855;
                  border-radius:6px; padding:2px 10px; font-size:12px; font-weight:600; }

    .section-header {
        font-size: 18px;
        font-weight: 700;
        color: #ccd6f6;
        border-left: 4px solid #64ffda;
        padding-left: 12px;
        margin: 28px 0 16px 0;
    }

    div[data-testid="stFileUploader"] {
        border: 2px dashed #2d3561 !important;
        border-radius: 10px !important;
        background: #1a1d2e !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style='padding: 28px 0 8px 0;'>
    <h1 style='color:#ccd6f6; font-size:28px; font-weight:700; margin:0;'>
        🎯 HubSpot Lead Scoring Engine
    </h1>
    <p style='color:#8892b0; font-size:14px; margin:6px 0 0 0;'>
        D2C E-commerce · Funnel-Stage Framework · Automates manual lead qualification
    </p>
</div>
<hr style='border-color:#2d3561; margin:16px 0 24px 0;'>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")

    st.markdown("**Data Source**")
    uploaded = st.file_uploader(
        "Upload HubSpot CRM Export (.csv)",
        type=["csv"],
        help="Upload your HubSpot contact export CSV. The data is processed locally."
    )

    st.markdown("---")
    st.markdown("**Score Filters**")
    min_score = st.slider("Minimum Lead Score", 0, 100, 0)
    bucket_filter = st.multiselect(
        "Lead Bucket",
        ["Hot", "Warm", "Cold"],
        default=["Hot", "Warm", "Cold"]
    )

    st.markdown("---")
    st.markdown("**Funnel Stage**")
    funnel_filter = st.multiselect(
        "Filter by Stage",
        ["Awareness", "Consideration", "Purchase Intent"],
        default=["Awareness", "Consideration", "Purchase Intent"]
    )

    st.markdown("---")
    st.caption("ℹ️ Training uses the full uploaded dataset. Scoring is applied to all contacts.")


@st.cache_resource
def load_engine(data_hash):
    engine = LeadScoringEngine()
    return engine

@st.cache_data
def run_pipeline(csv_bytes):
    df = pd.read_csv(pd.io.common.BytesIO(csv_bytes))
    engine = LeadScoringEngine()
    metrics = engine.train(df)
    scored = engine.score(df)
    fi = engine.feature_importance()
    return df, scored, metrics, fi, engine

sample_path = os.path.join(os.path.dirname(__file__), "..", "data", "hubspot_crm_export.csv")

if uploaded:
    csv_bytes = uploaded.read()
    data_label = f"📂 {uploaded.name}"
else:
    with open(sample_path, "rb") as f:
        csv_bytes = f.read()
    data_label = "📊 Sample: hubspot_crm_export.csv (1,500 contacts)"

df, scored, metrics, fi, engine = run_pipeline(csv_bytes)

filtered = scored[
    (scored["Lead Score"] >= min_score) &
    (scored["Lead Bucket"].isin(bucket_filter)) &
    (scored["Predicted Funnel Stage"].isin(funnel_filter))
]
st.markdown(f"""
<div style='background:#1a1d2e; border:1px solid #2d3561; border-radius:8px;
            padding:10px 18px; margin-bottom:20px; font-size:13px; color:#8892b0;'>
    {data_label} &nbsp;·&nbsp; {len(df):,} contacts loaded &nbsp;·&nbsp;
    Funnel accuracy: <span style='color:#64ffda;'>{metrics['funnel_accuracy']:.1%}</span> &nbsp;·&nbsp;
    Conversion accuracy: <span style='color:#64ffda;'>{metrics['conversion_accuracy']:.1%}</span>
</div>
""", unsafe_allow_html=True)

total = len(scored)
hot = (scored["Lead Bucket"] == "Hot").sum()
warm = (scored["Lead Bucket"] == "Warm").sum()
cold = (scored["Lead Bucket"] == "Cold").sum()
avg_score = scored["Lead Score"].mean()
avg_conv = scored["Conversion Probability (%)"].mean()

c1, c2, c3, c4, c5, c6 = st.columns(6)
cards = [
    (c1, "Total Leads", f"{total:,}", "full dataset"),
    (c2, "🔴 Hot", f"{hot:,}", f"{hot/total:.1%} of leads"),
    (c3, "🟡 Warm", f"{warm:,}", f"{warm/total:.1%} of leads"),
    (c4, "🔵 Cold", f"{cold:,}", f"{cold/total:.1%} of leads"),
    (c5, "Avg Lead Score", f"{avg_score:.1f}", "out of 100"),
    (c6, "Avg Conv. Prob.", f"{avg_conv:.1f}%", "estimated"),
]
for col, label, val, sub in cards:
    with col:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='label'>{label}</div>
            <div class='value'>{val}</div>
            <div class='sub'>{sub}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<div class='section-header'>Funnel Overview</div>", unsafe_allow_html=True)

col1, col2, col3 = st.columns([1.2, 1.2, 1.6])

with col1:
    stage_counts = scored["Predicted Funnel Stage"].value_counts().reset_index()
    stage_counts.columns = ["Stage", "Count"]
    stage_order = ["Awareness", "Consideration", "Purchase Intent"]
    stage_counts["Stage"] = pd.Categorical(stage_counts["Stage"], categories=stage_order, ordered=True)
    stage_counts = stage_counts.sort_values("Stage")

    fig_funnel = go.Figure(go.Funnel(
        y=stage_counts["Stage"],
        x=stage_counts["Count"],
        textinfo="value+percent initial",
        marker=dict(color=["#00b4d8", "#ffb300", "#ff4d4d"]),
        connector=dict(line=dict(color="#2d3561", width=2))
    ))
    fig_funnel.update_layout(
        title="Marketing Funnel",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#ccd6f6", size=12),
        margin=dict(t=40, b=10, l=10, r=10), height=280
    )
    st.plotly_chart(fig_funnel, use_container_width=True)

with col2:
    bucket_counts = scored["Lead Bucket"].value_counts()
    fig_pie = px.pie(
        names=bucket_counts.index,
        values=bucket_counts.values,
        color=bucket_counts.index,
        color_discrete_map={"Hot": "#ff4d4d", "Warm": "#ffb300", "Cold": "#00b4d8"},
        hole=0.5,
        title="Lead Bucket Distribution"
    )
    fig_pie.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#ccd6f6", size=12),
        margin=dict(t=40, b=10, l=10, r=10), height=280,
        showlegend=True, legend=dict(orientation="h", yanchor="bottom", y=-0.2)
    )
    st.plotly_chart(fig_pie, use_container_width=True)

with col3:
    fig_score = px.histogram(
        scored, x="Lead Score", nbins=30,
        color="Lead Bucket",
        color_discrete_map={"Hot": "#ff4d4d", "Warm": "#ffb300", "Cold": "#00b4d8"},
        title="Lead Score Distribution by Bucket",
        barmode="overlay",
    )
    fig_score.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#ccd6f6", size=12),
        margin=dict(t=40, b=10, l=10, r=10), height=280,
        xaxis=dict(gridcolor="#2d3561"), yaxis=dict(gridcolor="#2d3561"),
        legend_title_text=""
    )
    st.plotly_chart(fig_score, use_container_width=True)


st.markdown("<div class='section-header'>Channel & Behavioral Insights</div>", unsafe_allow_html=True)

col4, col5 = st.columns([1.4, 1.6])

with col4:
    fi_top = fi.head(8).copy()
    fi_top["Importance"] = (fi_top["Importance"] * 100).round(1)
    fig_fi = px.bar(
        fi_top.sort_values("Importance"),
        x="Importance", y="Feature",
        orientation="h",
        title="Top Scoring Signals (Feature Importance)",
        color="Importance",
        color_continuous_scale=["#2d3561", "#64ffda"]
    )
    fig_fi.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#ccd6f6", size=12),
        margin=dict(t=40, b=10, l=10, r=10), height=320,
        coloraxis_showscale=False,
        xaxis=dict(gridcolor="#2d3561"), yaxis=dict(gridcolor="rgba(0,0,0,0)")
    )
    st.plotly_chart(fig_fi, use_container_width=True)

with col5:
    source_stage = scored.groupby(["Lead Source", "Predicted Funnel Stage"]).size().reset_index(name="Count")
    fig_src = px.bar(
        source_stage, x="Lead Source", y="Count",
        color="Predicted Funnel Stage",
        title="Leads by Source & Funnel Stage",
        color_discrete_map={
            "Awareness": "#00b4d8",
            "Consideration": "#ffb300",
            "Purchase Intent": "#ff4d4d"
        },
        barmode="stack"
    )
    fig_src.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#ccd6f6", size=12),
        margin=dict(t=40, b=10, l=10, r=10), height=320,
        xaxis=dict(gridcolor="rgba(0,0,0,0)", tickangle=-25),
        yaxis=dict(gridcolor="#2d3561"),
        legend_title_text="", legend=dict(orientation="h", yanchor="bottom", y=-0.35)
    )
    st.plotly_chart(fig_src, use_container_width=True)

st.markdown("<div class='section-header'>Scored Lead Table</div>", unsafe_allow_html=True)

st.caption(f"Showing {len(filtered):,} leads after filters · sorted by Lead Score ↓")

display_cols = [
    "Contact ID", "First Name", "Last Name", "Email",
    "Lead Source", "Country", "Predicted Funnel Stage",
    "Lead Bucket", "Lead Score", "Conversion Probability (%)"
]

display_df = filtered[display_cols].sort_values("Lead Score", ascending=False).reset_index(drop=True)

def style_bucket(val):
    colors = {"Hot": "#ff4d4d", "Warm": "#ffb300", "Cold": "#00b4d8"}
    c = colors.get(val, "white")
    return f"color: {c}; font-weight: 600;"

def style_score(val):
    if val >= 60:
        return "color: #ff4d4d; font-weight:700;"
    elif val >= 30:
        return "color: #ffb300; font-weight:600;"
    return "color: #8892b0;"

styled = display_df.style \
    .applymap(style_bucket, subset=["Lead Bucket"]) \
    .applymap(style_score, subset=["Lead Score"]) \
    .format({"Lead Score": "{:.0f}", "Conversion Probability (%)": "{:.1f}%"}) \
    .set_properties(**{"background-color": "#1a1d2e", "color": "#ccd6f6", "font-size": "13px"})

st.dataframe(styled, use_container_width=True, height=420)


csv_out = display_df.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Export Scored Leads as CSV",
    data=csv_out,
    file_name="scored_leads_output.csv",
    mime="text/csv",
)
st.markdown("---")
st.caption("HubSpot Lead Scoring Engine · D2C E-commerce · Built with Streamlit + scikit-learn")
