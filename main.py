# ==========================================
# AI LogSense - Intelligent Log Analyzer
# Modern Interactive UI Version
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np
import os
import re
from dotenv import load_dotenv
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from datetime import datetime
import plotly.express as px
from langchain_google_genai import ChatGoogleGenerativeAI

# ==========================================
# 1. Page Configuration
# ==========================================

st.set_page_config(
    page_title="AI LogSense",
    page_icon="🧠",
    layout="wide"
)

# ==========================================
# Custom Styling
# ==========================================

st.markdown("""
<style>

.main-title{
font-size:38px;
font-weight:700;
color:#2c3e50;
}

.sub-title{
font-size:18px;
color:gray;
margin-bottom:20px;
}

.metric-card{
background:#f7f9fc;
padding:20px;
border-radius:12px;
border:1px solid #e6e9ef;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. Environment Setup
# ==========================================

load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2
)

# ==========================================
# Utility
# ==========================================

def sanitize_output(text):
    if not text:
        return ""
    text = text.replace("*","").replace("#","").replace("`","")
    return text.strip()

# ==========================================
# Log Loader
# ==========================================

def load_logs(file):
    content = file.read().decode("utf-8")
    return content.split("\n")

# ==========================================
# Log Parser
# ==========================================

def parse_logs(log_lines):

    structured_data = []

    for line in log_lines:

        match = re.match(r"(.*?)\s+(INFO|ERROR|WARNING|DEBUG)\s+(.*)", line)

        if match:

            timestamp, level, message = match.groups()

            try:
                timestamp = pd.to_datetime(timestamp)
            except:
                timestamp = None

            structured_data.append({
                "timestamp": timestamp,
                "level": level,
                "message": message
            })

    return pd.DataFrame(structured_data)

# ==========================================
# Feature Engineering
# ==========================================

def generate_features(df):

    df["error_flag"] = df["level"].apply(lambda x: 1 if x=="ERROR" else 0)

    df["minute"] = df["timestamp"].dt.floor("min")

    error_counts = df.groupby("minute")["error_flag"].sum().reset_index()

    error_counts.rename(columns={"error_flag":"error_count"}, inplace=True)

    return error_counts

# ==========================================
# Anomaly Detection
# ==========================================

def detect_anomalies(feature_df):

    if len(feature_df) < 5:
        feature_df["anomaly"] = 1
        return feature_df

    model = IsolationForest(contamination=0.1, random_state=42)

    feature_df["anomaly"] = model.fit_predict(feature_df[["error_count"]])

    return feature_df

# ==========================================
# Error Clustering
# ==========================================

def cluster_errors(df):

    if df.empty:
        return df

    df = df.copy()

    df["msg_length"] = df["message"].apply(len)

    clustering = DBSCAN(eps=5, min_samples=2)

    df["cluster"] = clustering.fit_predict(df[["msg_length"]])

    return df

# ==========================================
# Root Cause Analysis
# ==========================================

def analyze_root_cause(summary_text):

    prompt = f"""
You are a Principal DevOps Engineer investigating a production incident.

Return professional structured explanation.

Root Cause Analysis
Technical Breakdown
Failure Pattern Observed
Impact Assessment
Severity Classification

Log Summary:
{summary_text}
"""

    response = llm.invoke(prompt)

    return sanitize_output(response.content)

# ==========================================
# Fix Suggestion
# ==========================================

def suggest_fix(root_cause_text):

    prompt = f"""
You are a Senior SRE preparing remediation documentation.

Return sections:

Immediate Debugging Steps
Code Level Fix Recommendations
Infrastructure Verification
Monitoring Improvements
Long Term Preventive Measures

Root Cause:
{root_cause_text}
"""

    response = llm.invoke(prompt)

    return sanitize_output(response.content)

# ==========================================
# Report Generator
# ==========================================

def generate_report(root_cause, fix):

    report = f"""

PRODUCTION INCIDENT REPORT

Incident ID:
AUTO-{datetime.now().strftime('%Y%m%d%H%M%S')}

Incident Summary:
System anomaly detected via automated log analysis.

Root Cause Analysis:
{root_cause}

Remediation Plan:
{fix}

Generated On:
{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

    return report

# ==========================================
# Sidebar
# ==========================================

st.sidebar.title("AI LogSense")

st.sidebar.write("AI Powered Log Investigation")

uploaded_file = st.sidebar.file_uploader(
    "Upload Log File",
    type=["txt","log"]
)

# ==========================================
# Header
# ==========================================

st.markdown('<p class="main-title">AI LogSense Dashboard</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">AI Powered Enterprise Log Analytics Platform</p>', unsafe_allow_html=True)

# ==========================================
# Main Logic
# ==========================================

if uploaded_file:

    with st.spinner("Processing Logs..."):

        log_lines = load_logs(uploaded_file)

        df = parse_logs(log_lines)

        if df.empty:
            st.error("No valid logs detected")
            st.stop()

        feature_df = generate_features(df)

        anomaly_df = detect_anomalies(feature_df)

        clustered_df = cluster_errors(df[df["level"]=="ERROR"])

        total_logs = len(df)

        total_errors = df[df["level"]=="ERROR"].shape[0]

        anomaly_count = anomaly_df[anomaly_df["anomaly"]==-1].shape[0]

        unique_error_types = df[df["level"]=="ERROR"]["message"].nunique()

# ==========================================
# Metrics Dashboard
# ==========================================

    col1,col2,col3,col4 = st.columns(4)

    col1.metric("Total Logs", total_logs)

    col2.metric("Total Errors", total_errors)

    col3.metric("Anomaly Windows", anomaly_count)

    col4.metric("Unique Errors", unique_error_types)

# ==========================================
# Charts
# ==========================================

    st.divider()

    col1,col2 = st.columns(2)

    with col1:

        level_counts = df["level"].value_counts()

        fig = px.pie(
            values=level_counts.values,
            names=level_counts.index,
            title="Log Level Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        timeline = feature_df

        fig2 = px.line(
            timeline,
            x="minute",
            y="error_count",
            title="Error Timeline"
        )

        st.plotly_chart(fig2, use_container_width=True)

# ==========================================
# Tabs
# ==========================================

    tab1,tab2,tab3,tab4 = st.tabs([
        "Log Explorer",
        "Anomaly Detection",
        "AI Root Cause",
        "Incident Report"
    ])

# ==========================================
# Tab 1
# ==========================================

    with tab1:

        st.subheader("Parsed Logs")

        st.dataframe(df, use_container_width=True)

# ==========================================
# Tab 2
# ==========================================

    with tab2:

        st.subheader("Anomaly Detection")

        st.dataframe(anomaly_df, use_container_width=True)

        if not clustered_df.empty:

            st.subheader("Error Clusters")

            st.dataframe(
                clustered_df[["message","cluster"]],
                use_container_width=True
            )

# ==========================================
# Tab 3
# ==========================================

    with tab3:

        summary_text = f"""

Total Logs: {total_logs}

Total Errors: {total_errors}

Anomaly Minutes: {anomaly_count}

Top Errors:
{df[df['level']=='ERROR']['message'].value_counts().head().to_string()}

"""

        if st.button("Run AI Root Cause Analysis"):

            with st.spinner("AI Investigating Incident..."):

                root_cause = analyze_root_cause(summary_text)

                fix = suggest_fix(root_cause)

                st.session_state["root_cause"] = root_cause

                st.session_state["fix"] = fix

                st.text_area("Root Cause", root_cause, height=300)

                st.text_area("Fix Recommendations", fix, height=300)

# ==========================================
# Tab 4
# ==========================================

    with tab4:

        if "root_cause" in st.session_state:

            report = generate_report(
                st.session_state["root_cause"],
                st.session_state["fix"]
            )

            st.text_area("Incident Report", report, height=400)

            st.download_button(
                "Download Report",
                data=report,
                file_name="incident_report.txt"
            )