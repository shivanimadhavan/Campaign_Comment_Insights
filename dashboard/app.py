"""WEFRA LIFE | Campaign Comment Insights

Run from repository root:
    python -m streamlit run dashboard/app.py

Read-only dashboard. Does NOT call an LLM, refresh openFDA, or ingest deliveries.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import select

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.database import (  # noqa: E402
    SessionLocal, Product, Campaign, Post, Comment, CommentAnalysis, FDAReaction
)

NAV_ITEMS = [
    "Overview", "Campaign Analytics", "Safety Monitoring", "Human Review",
]
SENTIMENT_COLORS = {"positive": "#179C75", "neutral": "#94A3B8", "negative": "#E25858"}

st.set_page_config(page_title="WEFRA | Campaign Intelligence", page_icon="💬", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
:root { --ink: #10213B; }
.block-container {max-width: 1550px; padding-top: 1.3rem; padding-bottom: 3rem;}
[data-testid="stAppViewContainer"] {background: #F6F8FC;}
[data-testid="stSidebar"] {background: #10233F;}
/* Restrict light typography to actual sidebar text, not the light select fields. */
section[data-testid="stSidebar"] {color: #F4F7FD;}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *,
section[data-testid="stSidebar"] [role="radiogroup"] label *,
section[data-testid="stSidebar"] label[data-baseweb="radio"] * {
    color: #F4F7FD !important;
    -webkit-text-fill-color: #F4F7FD !important;
}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {line-height: 1.4;}
section[data-testid="stSidebar"] label {font-weight: 550;}
/* Product and Campaign selectboxes: dark text on white, including after selection. */
section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border-color: #CFD8E5 !important;
    color: #10213B !important;
    -webkit-text-fill-color: #10213B !important;
}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] *,
section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] input,
section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] input::placeholder {
    color: #10213B !important;
    -webkit-text-fill-color: #10213B !important;
    opacity: 1 !important;
}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] svg {
    color: #10213B !important;
    fill: #10213B !important;
}
/* Dropdown menus may be rendered outside the sidebar. */
[data-baseweb="popover"] [role="listbox"],
[data-baseweb="popover"] [role="option"] {
    background-color: #FFFFFF;
    color: #10213B !important;
    -webkit-text-fill-color: #10213B !important;
}
[data-baseweb="popover"] [role="option"] * {
    color: #10213B !important;
    -webkit-text-fill-color: #10213B !important;
}
h1,h2,h3 {color: #142844; letter-spacing: -.025em;}
h1 {font-size: 2rem !important; margin-bottom: .2rem !important;}
h2 {font-size: 1.35rem !important; margin-bottom: .5rem !important;}
[data-testid="stMetric"] {background:#FFFFFF; border:1px solid #E6EAF2; border-radius:14px; padding: 1rem 1.1rem; min-height: 120px; box-shadow:0 2px 9px rgba(16,35,63,.035);}
[data-testid="stMetricLabel"] {font-weight:600; color:#53647C;}
[data-testid="stMetricValue"] {font-size:1.9rem; color:#152944;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color:#E4EAF1 !important; border-radius: 15px;}
.stButton button, .stDownloadButton button {border-radius:9px;}
div[data-testid="stDataFrame"] {border:1px solid #E5EAF0; border-radius:12px; overflow:hidden;}
.kicker {color:#64748B; font-size:.91rem; margin-top:-.4rem; margin-bottom:1.4rem;}
.section-note {color:#718096; font-size:.84rem;}
.logo {font-size:1.22rem; font-weight:750; margin: .8rem 0 1.5rem;}
@media(max-width:900px) {.block-container {padding-left:1rem; padding-right:1rem;}}
</style>
""", unsafe_allow_html=True)

@st.cache_data(ttl=45, show_spinner="Loading campaign data...")
def load_data():
    with SessionLocal() as session:
        results = session.execute(
            select(
                Comment.comment_id.label("comment_id"), Comment.comment_text.label("comment_text"),
                Comment.source_post_id.label("source_post_id"), Comment.post_id.label("post_id"),
                Post.platform.label("platform"),
                Comment.text_hash.label("text_hash"),
                Campaign.campaign_name.label("campaign_name"),
                Product.product_name.label("product_name"),
                CommentAnalysis.topic.label("topic"), CommentAnalysis.sentiment.label("sentiment"),
                CommentAnalysis.side_effect_flag.label("side_effect_flag"), CommentAnalysis.reason.label("reason"),
                CommentAnalysis.analysed_hash.label("analysed_hash"),
            )
            .select_from(Comment)
            .outerjoin(Post, Comment.post_id == Post.post_id)
            .outerjoin(Campaign, Post.campaign_id == Campaign.campaign_id)
            .outerjoin(Product, Campaign.product_id == Product.product_id)
            .outerjoin(CommentAnalysis, Comment.comment_id == CommentAnalysis.comment_id)
            .order_by(Comment.comment_id)
        ).mappings().all()
        reaction_rows = session.execute(
            select(Product.product_name.label("Product"), Product.active_ingredient.label("Ingredient"),
                   FDAReaction.reaction.label("Reaction"), FDAReaction.report_count.label("Reports"))
            .select_from(FDAReaction).join(Product, FDAReaction.product_id == Product.product_id)
            .order_by(Product.product_name, FDAReaction.report_count.desc())
        ).mappings().all()
        product_rows = session.execute(select(Product.product_name, Product.active_ingredient)).all()
    comments = pd.DataFrame(results)
    fda = pd.DataFrame(reaction_rows, columns=["Product", "Ingredient", "Reaction", "Reports"])
    products = pd.DataFrame(product_rows, columns=["Product", "Ingredient"])
    return comments, fda, products

try:
    df, fda, product_reference = load_data()
except Exception as exc:
    st.error("Could not load the local SQLite database. Run the ingestion pipeline first, then refresh this page.")
    st.exception(exc)
    st.stop()

if df.empty:
    st.info("There are no comments in SQLite yet. Run `python main.py data/delivery_1` from the repository root.")
    st.stop()

# A saved label is valid only if it describes the current text version.
df["current"] = df["topic"].notna() & df["analysed_hash"].notna() & df["analysed_hash"].eq(df["text_hash"])
df["flagged"] = df["current"] & df["side_effect_flag"].fillna(False).astype(bool)

with st.sidebar:
    st.markdown('<div class="logo">🟠 WEFRA LIFE<br><small style="font-size:.76rem;font-weight:400">Innovation Hub · Analytics</small></div>', unsafe_allow_html=True)
    page = st.radio("Navigate", NAV_ITEMS, label_visibility="collapsed")
    product_choice = "All products"
    campaign_choice = "All campaigns"
    if page == "Overview":
        st.divider()
        st.markdown("**Filters**")
        product_names = sorted(df["product_name"].dropna().unique().tolist())
        product_choice = st.selectbox("Product", ["All products"] + product_names)
        if product_choice == "All products":
            available_campaigns = sorted(df["campaign_name"].dropna().unique().tolist())
        else:
            available_campaigns = sorted(df.loc[df["product_name"].eq(product_choice), "campaign_name"].dropna().unique().tolist())
        campaign_choice = st.selectbox("Campaign", ["All campaigns"] + available_campaigns)
    st.caption("Read-only dashboard")

selected = df.copy()
if product_choice != "All products":
    selected = selected[selected["product_name"].eq(product_choice)]
if campaign_choice != "All campaigns":
    selected = selected[selected["campaign_name"].eq(campaign_choice)]
valid = selected[selected["current"]].copy()


def heading(title: str, subtitle: str):
    st.title(title)
    st.markdown(f'<div class="kicker">{subtitle}</div>', unsafe_allow_html=True)


def plot(fig, height=360):
    fig.update_layout(
        height=height, margin=dict(l=12, r=16, t=16, b=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial", size=12, color="#304158"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def product_summary(data):
    summaries = []
    for _, product in product_reference.iterrows():
        name = product["Product"]
        if product_choice != "All products" and name != product_choice:
            continue
        sub = data[data["product_name"].eq(name) & data["current"]]
        count = len(sub)
        flagged = int(sub["flagged"].sum())
        reaction_subset = fda[fda["Product"].eq(name)].head(2)
        reactions = ", ".join(f"{r.Reaction} ({int(r.Reports):,})" for r in reaction_subset.itertuples()) or "Not available"
        summaries.append({"Product": name, "Ingredient": product["Ingredient"], "Classified comments": count,
                          "Possible side effects": flagged, "Flagged %": round(flagged / count * 100, 1) if count else 0.0,
                          "Top openFDA reactions (report counts)": reactions})
    return pd.DataFrame(summaries)


def table(data, columns=None, height=340):
    st.dataframe(data if columns is None else data[columns], use_container_width=True, hide_index=True, height=height)


if page == "Overview":
    heading("Campaign Comment Insights", "WEFRA LIFE  /  Halvoria Pharma  /  Campaign overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total comments", f"{len(selected):,}")
    c2.metric("Classified (current)", f"{int(selected['current'].sum()):,}")
    c3.metric("Possible side effects", f"{int(selected['flagged'].sum()):,}")
    c4.metric("Blank/Pending comments", f"{int((~selected['current']).sum()):,}")
    st.write("")
    with st.container(border=True):
        st.subheader("Product summary")
        st.caption("Percentages use the number of current, classified comments linked to each product as the denominator. FDA counts are separate reports, not incidence rates.")
        summary = product_summary(selected)
        if summary.empty: st.info("No products match the selection.")
        else:
            st.dataframe(summary, hide_index=True, use_container_width=True,
                         column_config={"Flagged %": st.column_config.NumberColumn("Flagged %", format="%.1f%%")})
    if selected["product_name"].isna().any():
        st.caption(f"{int(selected['product_name'].isna().sum()):,}")

elif page == "Campaign Analytics":
    heading("Campaign Analytics", "Positive, neutral and negative comments across campaigns")
    campaign_data = valid[valid["campaign_name"].notna()]
    if campaign_data.empty:
        st.info("No currently classified comments are linked to campaigns in this selection.")
    else:
        counts = campaign_data.groupby(["campaign_name", "sentiment"]).size().unstack(fill_value=0)
        counts = counts.reindex(columns=["positive", "neutral", "negative"], fill_value=0)
        counts = counts.sort_values(by=list(counts.columns), ascending=False)
        with st.container(border=True):
            st.subheader("Sentiment by campaign")
            fig = go.Figure()
            for s in ["positive", "neutral", "negative"]:
                fig.add_bar(name=s.capitalize(), y=counts.index.tolist(), x=counts[s], orientation="h", marker_color=SENTIMENT_COLORS[s])
            fig.update_layout(barmode="stack", xaxis_title="Comments", yaxis_title="", yaxis=dict(autorange="reversed"))
            plot(fig, height=max(350, 45 * len(counts) + 90))

elif page == "Safety Monitoring":
    heading("Safety Monitoring", "Possible side effects by product alongside openFDA reactions")
    for product in product_reference.itertuples(index=False):
        name = product.Product
        flagged_count = int((df["product_name"].eq(name) & df["flagged"]).sum())
        reactions = fda[fda["Product"].eq(name)].head(10)

        with st.container(border=True):
            st.subheader(name)
            st.caption(f"Active ingredient: {product.Ingredient}")
            left, right = st.columns([1, 2])
            with left:
                st.metric("Possible side-effect comments", flagged_count)
            with right:
                st.markdown("**Most-reported openFDA reactions**")
                if reactions.empty:
                    st.info("No openFDA reactions available for this ingredient.")
                else:
                    table(reactions, ["Reaction", "Reports"], height=300)

elif page == "Human Review":
    heading("Human Review", "Comments flagged as possibly describing adverse effects")
    flagged = df[df["flagged"]].copy()
    flagged["post_id"] = flagged["post_id"].fillna(flagged["source_post_id"])

    display_columns = [
        "comment_id", "post_id", "platform", "comment_text", "reason", "campaign_name", "product_name",
    ]
    with st.container(border=True):
        st.subheader("Needs human review")
        if flagged.empty:
            st.info("No current flagged comments are available.")
        else:
            labels = {
                "comment_id": "Comment ID", "post_id": "Post ID", "platform": "Platform",
                "comment_text": "Comment text",
                "reason": "Reason", "campaign_name": "Campaign", "product_name": "Product",
            }
            from st_aggrid import AgGrid, GridOptionsBuilder

            review_data = flagged[display_columns].rename(columns=labels)
            review_data = review_data.fillna("Unlinked").astype(str)

            builder = GridOptionsBuilder.from_dataframe(review_data)
            builder.configure_default_column(
                sortable=True,
                filter="agTextColumnFilter",
                resizable=True,
                floatingFilter=False,
                suppressHeaderFilterButton=False,
            )
            builder.configure_column("Comment ID", width=145)
            builder.configure_column("Post ID", width=145)
            builder.configure_column("Platform", width=145)
            builder.configure_column("Comment text", width=420, wrapText=True, autoHeight=True)
            builder.configure_column("Reason", width=420, wrapText=True, autoHeight=True)
            builder.configure_column("Campaign", width=240)
            builder.configure_column("Product", width=180)
            builder.configure_grid_options(tooltipShowDelay=300)

            AgGrid(
                review_data,
                gridOptions=builder.build(),
                height=540,
                theme="streamlit",
                enable_enterprise_modules=False,
                key="human_review_grid",
            )
