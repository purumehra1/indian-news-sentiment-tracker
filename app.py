import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from datetime import datetime, timedelta
import random
import re
from collections import Counter

st.set_page_config(page_title="Indian News Sentiment Tracker", layout="wide", page_icon="📰")
st.title("📰 Indian News Sentiment Tracker")
st.caption("Track sentiment trends across Indian news topics — no API keys needed.")

TOPICS = ["Politics", "Economy", "Tech", "Cricket", "Bollywood", "Markets", "Defence", "Health"]
SOURCES = ["Times of India", "NDTV", "Hindu", "Hindustan Times", "Economic Times", "Mint", "India Today"]

SAMPLE_HEADLINES = {
    "Politics": [
        "PM Modi announces new welfare scheme for farmers",
        "Opposition party holds protest march in Delhi",
        "Parliament passes key infrastructure bill",
        "State elections: BJP leads in early trends",
        "Rahul Gandhi addresses rally in UP",
        "Govt approves ₹50,000 Cr development package",
        "Cabinet reshuffle expected after budget session",
    ],
    "Economy": [
        "India GDP growth hits 7.2% in Q3",
        "RBI keeps repo rate unchanged at 6.5%",
        "Inflation eases to 4.1%, lowest in 18 months",
        "FDI inflows surge 23% year-on-year",
        "Rupee strengthens against dollar",
        "Manufacturing PMI expands for 8th straight month",
        "Fiscal deficit target likely to be met: Finance Ministry",
    ],
    "Tech": [
        "Indian startup raises $200M Series C",
        "ISRO launches communication satellite successfully",
        "Govt launches AI skilling program for 1 lakh youth",
        "TCS, Infosys report strong Q4 results",
        "UPI crosses 10 billion transactions in March",
        "India ranks 3rd in global startup ecosystem",
        "Semiconductor plant groundbreaking in Gujarat",
    ],
    "Cricket": [
        "Virat Kohli smashes century against Australia",
        "Team India wins T20 series 3-1",
        "IPL auction: Pandya sold for ₹16 crore",
        "India qualify for Champions Trophy final",
        "Rohit Sharma reaches 10,000 ODI runs",
        "India vs Pakistan: Match preview",
        "Bumrah takes 5-wicket haul in Test",
    ],
    "Bollywood": [
        "Shah Rukh Khan's new film crosses ₹500 Cr",
        "Ranveer Singh announces next project",
        "Cannes 2026: Indian films in spotlight",
        "OTT platform bags rights for Salman's next",
        "Deepika Padukone to produce biopic",
        "Alia Bhatt wins National Award",
        "Bollywood box office sets new record this summer",
    ],
    "Markets": [
        "Sensex rallies 600 points on FII buying",
        "Nifty50 crosses 24,000 for first time",
        "Adani group stocks surge after Q4 results",
        "Reliance Industries hits all-time high",
        "Small-cap rally: investors eye mid-term gains",
        "FIIs pour ₹8,000 Cr into Indian equities",
        "Pharma sector outperforms broader market",
    ],
    "Defence": [
        "India signs ₹25,000 Cr fighter jet deal",
        "DRDO successfully tests hypersonic missile",
        "Navy commissions new stealth destroyer",
        "India-US defence cooperation strengthened",
        "Make in India: Defence exports hit record high",
        "Army inducts indigenous drone regiment",
        "Tejas Mk2 gets cabinet approval",
    ],
    "Health": [
        "ICMR launches nationwide cancer screening drive",
        "India eradicates wild polio: WHO confirms",
        "New AIIMS campus inaugurated in tier-2 city",
        "Health ministry targets TB elimination by 2025",
        "Ayushman Bharat covers 55 Cr beneficiaries",
        "India approves indigenous COVID booster",
        "Mental health policy to be tabled in Parliament",
    ],
}

POSITIVE_WORDS = {"wins", "surge", "record", "high", "success", "growth", "strong", "best", "approve", "rally", "cross", "new", "launches", "hit", "achieve"}
NEGATIVE_WORDS = {"protest", "deficit", "decline", "loss", "falls", "crash", "fail", "crisis", "problem", "concern", "drop", "cut", "delay", "risk"}

def get_sentiment(text):
    words = set(text.lower().split())
    pos = len(words & POSITIVE_WORDS)
    neg = len(words & NEGATIVE_WORDS)
    score = (pos - neg) / max(pos + neg, 1)
    if score > 0.2: return "Positive", score
    if score < -0.2: return "Negative", score
    return "Neutral", score

np.random.seed(42)
random.seed(42)

@st.cache_data
def generate_data(days=30):
    rows = []
    base = datetime.today() - timedelta(days=days)
    for i in range(days):
        date = base + timedelta(days=i)
        for topic in TOPICS:
            for _ in range(random.randint(3, 7)):
                headline = random.choice(SAMPLE_HEADLINES[topic])
                source = random.choice(SOURCES)
                label, score = get_sentiment(headline)
                rows.append({
                    "date": date.date(),
                    "topic": topic,
                    "source": source,
                    "headline": headline,
                    "sentiment": label,
                    "score": round(score + np.random.normal(0, 0.15), 2),
                })
    return pd.DataFrame(rows)

df = generate_data(30)

# Sidebar
st.sidebar.header("Filters")
topic_filter = st.sidebar.multiselect("Topics", TOPICS, default=TOPICS[:4])
source_filter = st.sidebar.multiselect("Sources", SOURCES, default=SOURCES)
days_back = st.sidebar.slider("Days", 7, 30, 14)

cutoff = (datetime.today() - timedelta(days=days_back)).date()
fdf = df[(df["topic"].isin(topic_filter)) & (df["source"].isin(source_filter)) & (df["date"] >= cutoff)]

tab1, tab2, tab3 = st.tabs(["📊 Overview", "📈 Trends", "📰 Headlines"])

with tab1:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Articles", len(fdf))
    col2.metric("Positive", f"{(fdf['sentiment']=='Positive').mean():.0%}")
    col3.metric("Negative", f"{(fdf['sentiment']=='Negative').mean():.0%}")
    col4.metric("Neutral", f"{(fdf['sentiment']=='Neutral').mean():.0%}")

    st.markdown("**Sentiment by Topic**")
    pivot = fdf.groupby(["topic", "sentiment"]).size().unstack(fill_value=0)
    for col in ["Positive", "Neutral", "Negative"]:
        if col not in pivot.columns:
            pivot[col] = 0
    pivot = pivot[["Positive", "Neutral", "Negative"]]
    fig, ax = plt.subplots(figsize=(10, 4))
    pivot.plot(kind="bar", ax=ax, color=["#2ecc71", "#f39c12", "#e74c3c"], edgecolor="none")
    ax.set_xlabel("")
    ax.set_ylabel("Articles")
    ax.legend(loc="upper right")
    plt.xticks(rotation=30)
    st.pyplot(fig)

with tab2:
    st.markdown("**Daily Sentiment Score by Topic**")
    topic_select = st.selectbox("Select Topic", topic_filter if topic_filter else TOPICS)
    tdf = fdf[fdf["topic"] == topic_select].groupby("date")["score"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(tdf["date"], tdf["score"], marker="o", color="#3498db", linewidth=2)
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.fill_between(tdf["date"], tdf["score"], 0,
                    where=(tdf["score"] > 0), color="#2ecc71", alpha=0.2)
    ax.fill_between(tdf["date"], tdf["score"], 0,
                    where=(tdf["score"] <= 0), color="#e74c3c", alpha=0.2)
    ax.set_ylabel("Avg Sentiment Score")
    plt.xticks(rotation=30)
    st.pyplot(fig)

    st.markdown("**Source Bias Comparison**")
    src_df = fdf.groupby("source")["score"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, 3))
    colors = ["#e74c3c" if v < 0 else "#2ecc71" for v in src_df.values]
    ax.barh(src_df.index, src_df.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Avg Sentiment Score")
    st.pyplot(fig)

with tab3:
    st.markdown("**Latest Headlines**")
    sent_filter = st.radio("Filter", ["All", "Positive", "Negative", "Neutral"], horizontal=True)
    display_df = fdf if sent_filter == "All" else fdf[fdf["sentiment"] == sent_filter]
    display_df = display_df.sort_values("date", ascending=False).head(50)
    for _, row in display_df.iterrows():
        color = "🟢" if row["sentiment"] == "Positive" else ("🔴" if row["sentiment"] == "Negative" else "🟡")
        st.markdown(f"{color} **{row['topic']}** · {row['source']} · {row['date']}  \n_{row['headline']}_")
