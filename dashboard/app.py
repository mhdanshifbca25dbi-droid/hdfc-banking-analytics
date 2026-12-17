import base64
import sqlite3
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="HDFC Retention Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "hdfc.db"
BG_PATH = Path(__file__).resolve().parent / "hdfc_bg.png"

bg_b64 = base64.b64encode(BG_PATH.read_bytes()).decode() if BG_PATH.exists() else ""

# Banking / analytics themed background + no-scroll compact layout + fade-in animations
st.markdown(
    """
    <style>
    /* Background image with medium blur and dark overlay */
    .stApp {
        background: transparent;
        color: #f0f4f8;
    }
    .stApp::before {
        content: "";
        position: fixed;
        inset: -12px;
        z-index: -1;
        background-image: linear-gradient(rgba(10, 18, 36, 0.72), rgba(10, 18, 36, 0.80)),
                          url("data:image/png;base64,__BG_B64__");
        background-size: cover;
        background-position: center;
        filter: blur(5px);
    }

    /* Make Streamlit top header bar transparent */
    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    /* Compact padding to fit viewport without vertical scrolling */
    .block-container {
        padding-top: 2.2rem !important;
        padding-bottom: 0.5rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
        max-width: 100% !important;
    }

    /* Entrance animations */
    @keyframes fadeSlideUp {
        0% {
            opacity: 0;
            transform: translateY(14px);
        }
        100% {
            opacity: 1;
            transform: translateY(0);
        }
    }

    @keyframes pulseGlow {
        0%, 100% { box-shadow: 0 0 8px rgba(56, 189, 248, 0.2); }
        50% { box-shadow: 0 0 18px rgba(56, 189, 248, 0.45); }
    }

    div[data-testid="stMetric"] {
        background: rgba(20, 32, 58, 0.78);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 10px;
        padding: 0.55rem 0.85rem;
        animation: fadeSlideUp 0.55s ease-out forwards, pulseGlow 4s infinite ease-in-out;
        backdrop-filter: blur(8px);
    }

    /* Glassmorphic chart cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(15, 23, 42, 0.82);
        border: 1px solid rgba(56, 189, 248, 0.22) !important;
        border-radius: 12px !important;
        padding: 0.55rem 0.75rem 0.25rem 0.75rem !important;
        backdrop-filter: blur(10px);
        animation: fadeSlideUp 0.65s ease-out forwards;
    }

    /* Compact selectbox spacing */
    div[data-testid="stSelectbox"] {
        margin-bottom: 0.15rem !important;
    }

    /* Compact headers & tabs */
    h1 {
        font-size: 1.55rem !important;
        margin-bottom: 0.1rem !important;
        animation: fadeSlideUp 0.4s ease-out forwards;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        margin-bottom: 0.4rem;
    }
    .stTabs [data-baseweb="tab"] {
        background: rgba(20, 32, 58, 0.7);
        border-radius: 8px 8px 0 0;
        padding: 6px 16px;
        color: #cbd5e1;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(56, 189, 248, 0.22) !important;
        color: #ffffff !important;
        border-bottom: 2px solid #38bdf8 !important;
    }
    </style>
    """.replace("__BG_B64__", bg_b64),
    unsafe_allow_html=True,
)


@st.cache_data
def load_customers() -> pd.DataFrame:
    if DB_PATH.exists():
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query("SELECT * FROM customers", conn)
        conn.close()
    else:
        # Fallback synthetic dataset when hdfc.db is not present (e.g. Streamlit Cloud)
        import numpy as np
        rng = np.random.default_rng(42)
        n = 5000
        segments = rng.choice(["Mass", "Affluent", "HNI", "Youth"], size=n, p=[0.45, 0.30, 0.10, 0.15])
        age_bands = rng.choice(["18-25", "26-35", "36-45", "46-55", "56+"], size=n, p=[0.18, 0.32, 0.25, 0.15, 0.10])
        income_bands = rng.choice(["<5L", "5L-10L", "10L-25L", "25L+"], size=n, p=[0.35, 0.35, 0.20, 0.10])
        ab_groups = rng.choice(["A", "B"], size=n)
        genders = rng.choice(["Male", "Female", "Other"], size=n, p=[0.54, 0.44, 0.02])
        num_products = rng.integers(1, 6, size=n)
        balances = np.round(rng.lognormal(mean=10.5, sigma=0.9, size=n), 2)
        churn_prob = np.clip(0.28 - 0.03 * num_products + np.where(ab_groups == "B", -0.03, 0.02), 0.05, 0.45)
        is_churned = rng.binomial(1, churn_prob)
        join_dates = pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 1400, size=n), unit="D")
        churn_dates = pd.Series(pd.NaT, index=range(n))
        churned_idx = np.where(is_churned == 1)[0]
        churn_dates.iloc[churned_idx] = pd.to_datetime("2024-01-01") + pd.to_timedelta(
            rng.integers(0, 365, size=len(churned_idx)), unit="D"
        )
        df = pd.DataFrame({
            "customer_id": [f"CUST{i:06d}" for i in range(1, n + 1)],
            "join_date": join_dates,
            "age_band": age_bands,
            "gender": genders,
            "segment": segments,
            "income_band": income_bands,
            "avg_monthly_balance_inr": balances,
            "num_products": num_products,
            "ab_group": ab_groups,
            "is_churned": is_churned,
            "churn_date": churn_dates,
        })
    df["status"] = df["is_churned"].map({0: "Retained", 1: "Churned"})
    df["join_date"] = pd.to_datetime(df["join_date"], errors="coerce")
    df["churn_date"] = pd.to_datetime(df["churn_date"], errors="coerce")
    return df


df = load_customers()

# --- Header & KPIs ---
LOGO_PATH = Path(__file__).resolve().parent / "hdfc_logo.png"
h_logo, h_title = st.columns([0.07, 0.93])
with h_logo:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=56)
with h_title:
    st.title("HDFC Retail Banking — Customer Retention Dashboard")

total_cust = len(df)
churned_cust = int(df["is_churned"].sum())
retained_cust = total_cust - churned_cust
retention_rate = (retained_cust / total_cust) * 100
churn_rate = (churned_cust / total_cust) * 100

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Customers", f"{total_cust:,}")
k2.metric("Retained Customers", f"{retained_cust:,}")
k3.metric("Churned Customers", f"{churned_cust:,}")
k4.metric("Retention Rate", f"{retention_rate:.1f}%", delta=f"-{churn_rate:.1f}% churn", delta_color="inverse")

# --- 2 Tabs ---
tab1, tab2 = st.tabs(["📊 Retention Overview", "🔍 Segment & Balance Drivers"])

# ==================== TAB 1 ====================
with tab1:
    r1c1, r1c2 = st.columns(2)

    # Chart 1: Donut Chart with its own Segment filter
    with r1c1:
        with st.container(border=True):
            h1, f1 = st.columns([0.62, 0.38])
            h1.markdown("**Chart 1: Retained vs Churned (Donut)**")
            seg_opt_1 = f1.selectbox("Segment", ["All"] + sorted(df["segment"].dropna().unique()), key="f1", label_visibility="collapsed")
            d1 = df if seg_opt_1 == "All" else df[df["segment"] == seg_opt_1]
            status_counts = d1["status"].value_counts().reset_index()
            status_counts.columns = ["status", "count"]
            status_counts["pct"] = status_counts["count"] / status_counts["count"].sum() * 100
            status_counts["pct_label"] = status_counts["pct"].map(lambda x: f"{x:.1f}%")
            base_donut = alt.Chart(status_counts).encode(
                theta=alt.Theta("count:Q", stack=True),
                color=alt.Color("status:N", scale=alt.Scale(domain=["Retained", "Churned"], range=["#22c55e", "#ef4444"])),
                tooltip=["status", "count", alt.Tooltip("pct:Q", format=".1f", title="Percentage (%)")],
            )
            arc = base_donut.mark_arc(innerRadius=38, outerRadius=72)
            text = base_donut.mark_text(radius=55, color="#ffffff", fontWeight="bold", fontSize=11).encode(
                text="pct_label:N"
            )
            st.altair_chart((arc + text).properties(height=165).configure(background="transparent"), use_container_width=True)

    # Chart 2: Monthly Churn Area/Line with its own A/B Group filter
    with r1c2:
        with st.container(border=True):
            h2, f2 = st.columns([0.62, 0.38])
            h2.markdown("**Chart 2: Monthly Churn Trend (Area)**")
            ab_opt_2 = f2.selectbox("A/B Group", ["All"] + sorted(df["ab_group"].dropna().unique()), key="f2", label_visibility="collapsed")
            d2 = df if ab_opt_2 == "All" else df[df["ab_group"] == ab_opt_2]
            churn_monthly = (
                d2.dropna(subset=["churn_date"])
                .assign(churn_month=lambda x: x["churn_date"].dt.to_period("M").dt.to_timestamp())
                .groupby("churn_month")
                .size()
                .reset_index(name="churned_count")
            )
            if not churn_monthly.empty:
                area = (
                    alt.Chart(churn_monthly)
                    .mark_area(
                        line={"color": "#ef4444"},
                        color=alt.Gradient(
                            gradient="linear",
                            stops=[alt.GradientStop(color="#ef4444", offset=0), alt.GradientStop(color="rgba(239,68,68,0.05)", offset=1)],
                            x1=1, x2=1, y1=1, y2=0,
                        ),
                    )
                    .encode(
                        x=alt.X("churn_month:T", title="Month"),
                        y=alt.Y("churned_count:Q", title="Churned"),
                        tooltip=["churn_month:T", "churned_count:Q"],
                    )
                    .properties(height=165)
                    .configure(background="transparent")
                )
                st.altair_chart(area, use_container_width=True)
            else:
                st.info("No churn dates for this filter.")

    r2c1, r2c2 = st.columns(2)

    # Chart 3: A/B Group Retention Bar with its own Income Band filter
    with r2c1:
        with st.container(border=True):
            h3, f3 = st.columns([0.62, 0.38])
            h3.markdown("**Chart 3: Retention by A/B Group (Bar)**")
            inc_opt_3 = f3.selectbox("Income Band", ["All"] + sorted(df["income_band"].dropna().unique()), key="f3", label_visibility="collapsed")
            d3 = df if inc_opt_3 == "All" else df[df["income_band"] == inc_opt_3]
            ab_df = d3.groupby("ab_group")["is_churned"].agg(total="count", churned="sum").reset_index()
            ab_df["retention_rate"] = (1 - ab_df["churned"] / ab_df["total"]) * 100
            ab_bar = (
                alt.Chart(ab_df)
                .mark_bar(color="#f59e0b", cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("ab_group:N", title="A/B Group"),
                    y=alt.Y("retention_rate:Q", title="Retention (%)", scale=alt.Scale(domain=[0, 100])),
                    tooltip=["ab_group", "total", "churned", alt.Tooltip("retention_rate:Q", format=".1f")],
                )
                .properties(height=165)
                .configure(background="transparent")
            )
            st.altair_chart(ab_bar, use_container_width=True)

    # Chart 4: Lollipop / Dot Plot by Gender with its own Segment filter
    with r2c2:
        with st.container(border=True):
            h4, f4b = st.columns([0.62, 0.38])
            h4.markdown("**Chart 4: Retention by Gender (Lollipop)**")
            seg_opt_4b = f4b.selectbox("Segment", ["All"] + sorted(df["segment"].dropna().unique()), key="f4b", label_visibility="collapsed")
            d4b = df if seg_opt_4b == "All" else df[df["segment"] == seg_opt_4b]
            gen_df = d4b.groupby("gender")["is_churned"].agg(total="count", churned="sum").reset_index()
            gen_df["retention_rate"] = (1 - gen_df["churned"] / gen_df["total"]) * 100
            rule = alt.Chart(gen_df).mark_rule(color="#a855f7", strokeWidth=3).encode(
                x=alt.X("gender:N", title="Gender"),
                y=alt.Y("retention_rate:Q", title="Retention (%)", scale=alt.Scale(domain=[0, 100])),
            )
            pts = alt.Chart(gen_df).mark_point(color="#e879f9", filled=True, size=150).encode(
                x=alt.X("gender:N"),
                y=alt.Y("retention_rate:Q"),
                tooltip=["gender", "total", "churned", alt.Tooltip("retention_rate:Q", format=".1f")],
            )
            st.altair_chart((rule + pts).properties(height=165).configure(background="transparent"), use_container_width=True)

# ==================== TAB 2 ====================
with tab2:
    t2r1c1, t2r1c2 = st.columns(2)

    # Chart 5: Line Chart by Age Band with its own Segment filter
    with t2r1c1:
        with st.container(border=True):
            h5, f4 = st.columns([0.62, 0.38])
            h5.markdown("**Chart 5: Retention by Age Band (Line)**")
            seg_opt_4 = f4.selectbox("Segment", ["All"] + sorted(df["segment"].dropna().unique()), key="f4", label_visibility="collapsed")
            d4 = df if seg_opt_4 == "All" else df[df["segment"] == seg_opt_4]
            age_df = d4.groupby("age_band")["is_churned"].agg(total="count", churned="sum").reset_index()
            age_df["retention_rate"] = (1 - age_df["churned"] / age_df["total"]) * 100
            age_line = (
                alt.Chart(age_df)
                .mark_line(color="#38bdf8", point=alt.OverlayMarkDef(color="#38bdf8", size=70), strokeWidth=3)
                .encode(
                    x=alt.X("age_band:N", title="Age Band"),
                    y=alt.Y("retention_rate:Q", title="Retention (%)", scale=alt.Scale(domain=[0, 100])),
                    tooltip=["age_band", "total", "churned", alt.Tooltip("retention_rate:Q", format=".1f")],
                )
                .properties(height=165)
                .configure(background="transparent")
            )
            st.altair_chart(age_line, use_container_width=True)

    # Chart 6: Heatmap Segment x Products with its own Age Band filter
    with t2r1c2:
        with st.container(border=True):
            h6, f5 = st.columns([0.62, 0.38])
            h6.markdown("**Chart 6: Churn % Segment × Products (Heatmap)**")
            age_opt_5 = f5.selectbox("Age Band", ["All"] + sorted(df["age_band"].dropna().unique()), key="f5", label_visibility="collapsed")
            d5 = df if age_opt_5 == "All" else df[df["age_band"] == age_opt_5]
            heat_df = d5.groupby(["segment", "num_products"])["is_churned"].mean().mul(100).reset_index(name="churn_rate")
            heatmap = (
                alt.Chart(heat_df)
                .mark_rect()
                .encode(
                    x=alt.X("num_products:O", title="Products Held"),
                    y=alt.Y("segment:N", title="Segment"),
                    color=alt.Color("churn_rate:Q", title="Churn %", scale=alt.Scale(scheme="reds")),
                    tooltip=["segment", "num_products", alt.Tooltip("churn_rate:Q", format=".1f")],
                )
                .properties(height=165)
                .configure(background="transparent")
            )
            st.altair_chart(heatmap, use_container_width=True)

    t2r2c1, t2r2c2 = st.columns(2)

    # Chart 7: Boxplot Balance vs Status with its own Segment filter
    with t2r2c1:
        with st.container(border=True):
            h7, f6 = st.columns([0.62, 0.38])
            h7.markdown("**Chart 7: Avg Balance: Retained vs Churned (Boxplot)**")
            seg_opt_6 = f6.selectbox("Segment", ["All"] + sorted(df["segment"].dropna().unique()), key="f6", label_visibility="collapsed")
            d6 = df if seg_opt_6 == "All" else df[df["segment"] == seg_opt_6]
            box = (
                alt.Chart(d6.sample(min(len(d6), 4000), random_state=42))
                .mark_boxplot(extent="min-max")
                .encode(
                    x=alt.X("status:N", title="Status"),
                    y=alt.Y("avg_monthly_balance_inr:Q", title="Avg Balance (INR)"),
                    color=alt.Color("status:N", scale=alt.Scale(domain=["Retained", "Churned"], range=["#22c55e", "#ef4444"]), legend=None),
                )
                .properties(height=165)
                .configure(background="transparent")
            )
            st.altair_chart(box, use_container_width=True)

    # Chart 8: Scatter Plot (Balance vs Products) with its own A/B Group filter
    with t2r2c2:
        with st.container(border=True):
            h8, f8 = st.columns([0.62, 0.38])
            h8.markdown("**Chart 8: Balance vs Products (Scatter)**")
            ab_opt_8 = f8.selectbox("A/B Group", ["All"] + sorted(df["ab_group"].dropna().unique()), key="f8", label_visibility="collapsed")
            d8 = df if ab_opt_8 == "All" else df[df["ab_group"] == ab_opt_8]
            scatter = (
                alt.Chart(d8.sample(min(len(d8), 1500), random_state=42))
                .mark_circle(size=35, opacity=0.65)
                .encode(
                    x=alt.X("num_products:Q", title="Products Held"),
                    y=alt.Y("avg_monthly_balance_inr:Q", title="Avg Balance (INR)"),
                    color=alt.Color("status:N", scale=alt.Scale(domain=["Retained", "Churned"], range=["#22c55e", "#ef4444"])),
                    tooltip=["segment", "num_products", "avg_monthly_balance_inr", "status"],
                )
                .properties(height=165)
                .configure(background="transparent")
            )
            st.altair_chart(scatter, use_container_width=True)
