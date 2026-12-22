
import streamlit as st
import requests
import pandas as pd
import os

API_URL = st.secrets.get(
    "API_URL",
    os.getenv("API_URL", "http://127.0.0.1:8000")
).rstrip("/")

st.set_page_config(
    page_title="FinSight",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
.main {
    background-color: #0E1117;
}

.block-container {
    padding-top: 2rem;
}

h1 {
    font-size: 2.8rem !important;
    font-weight: 700 !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 20px;
}

.stTabs [data-baseweb="tab"] {
    font-size: 16px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

st.title("FinSight")
st.markdown("#### AI-Powered Financial Intelligence Platform")
st.caption("Document Intelligence  |  Sentiment Analysis  |  Risk Prediction")
st.caption(f"Connected API: {API_URL}")

st.divider()

tab1, tab2, tab3 = st.tabs([
    "Document Intelligence",
    "Sentiment Analysis",
    "Financial Risk"
])


# Document Intelligence

with tab1:
    st.subheader("Ask Financial Documents")

    question = st.text_area(
        "Enter your question",
        placeholder="What was Apple's total revenue in 2026?"
    )

    if st.button("Generate Answer"):
        if question.strip():
            with st.spinner("Searching financial documents..."):
                try:
                    response = requests.post(
                        f"{API_URL}/ask",
                        json={"question": question},
                        timeout=120
                    )

                    response.raise_for_status()
                    result = response.json()

                    with st.container(border=True):
                        st.markdown("### Generated Answer")
                        st.markdown(result["answer"])

                    with st.container(border=True):
                        st.markdown("### Retrieved Sources")

                        for source in result["sources"]:
                            st.markdown(
                                f"- **{source['file']}** — Page {source['page']}"
                            )

                except requests.exceptions.RequestException as e:
                    st.error(f"API Error: {e}")

                    if e.response is not None:
                        st.code(e.response.text)

        else:
            st.warning("Please enter a question.")


# Sentiment Analysis

with tab2:
    st.subheader("Financial News Sentiment")

    text = st.text_area(
        "Enter financial news or text",
        placeholder="The company's revenue increased significantly this quarter."
    )

    if st.button("Analyze Sentiment"):
        if text.strip():
            with st.spinner("Analyzing sentiment..."):
                try:
                    response = requests.post(
                        f"{API_URL}/sentiment",
                        json={"text": text},
                        timeout=120
                    )

                    response.raise_for_status()
                    result = response.json()

                    with st.container(border=True):
                        st.markdown("### Analysis Result")

                        col1, col2 = st.columns(2)

                        with col1:
                            st.metric(
                                "Predicted Sentiment",
                                result["sentiment"].capitalize()
                            )

                        with col2:
                            st.metric(
                                "Confidence Score",
                                f"{result['confidence']}%"
                            )

                        st.progress(result["confidence"] / 100)

                except requests.exceptions.RequestException as e:
                    st.error(f"API Error: {e}")

                    if e.response is not None:
                        st.code(e.response.text)

        else:
            st.warning("Please enter some text.")


# Financial Risk Prediction

with tab3:
    st.subheader("Financial Distress Prediction")

    st.write("Upload a CSV containing financial features x1 to x83.")

    file = st.file_uploader(
        "Upload CSV",
        type=["csv"]
    )

    if file is not None:
        try:
            df = pd.read_csv(file)

            st.dataframe(df.head(), use_container_width=True)

            if st.button("Predict Risk"):
                required_features = [
                    f"x{i}" for i in range(1, 84)
                ]

                if not all(col in df.columns for col in required_features):
                    st.error("CSV must contain all 83 features (x1 to x83).")

                elif df.empty:
                    st.error("The uploaded CSV is empty.")

                elif df[required_features].isnull().any().any():
                    st.error("CSV contains missing feature values.")

                else:
                    try:
                        with st.spinner("Predicting financial risk..."):
                            results = []

                            for _, row in df.iterrows():
                                response = requests.post(
                                    f"{API_URL}/risk",
                                    json={
                                        "features": row[required_features].to_dict()
                                    },
                                    timeout=120
                                )

                                response.raise_for_status()
                                results.append(response.json())

                            predictions = pd.DataFrame(results)

                        st.markdown("### Prediction Summary")

                        healthy = int(
                            (predictions["risk"] == "Healthy").sum()
                        )

                        distressed = int(
                            (predictions["risk"] == "Distressed").sum()
                        )

                        col1, col2, col3 = st.columns(3)

                        with col1:
                            st.metric("Total Companies", len(predictions))

                        with col2:
                            st.metric("Healthy", healthy)

                        with col3:
                            st.metric("Distressed", distressed)

                        st.markdown("### Risk Distribution")

                        risk_chart = pd.DataFrame(
                            {"Companies": [healthy, distressed]},
                            index=["Healthy", "Distressed"]
                        )

                        st.bar_chart(risk_chart)

                        st.markdown("### Detailed Predictions")

                        st.dataframe(
                            predictions,
                            use_container_width=True
                        )

                        st.download_button(
                            "Download Predictions",
                            data=predictions.to_csv(index=False),
                            file_name="finsight_predictions.csv",
                            mime="text/csv"
                        )

                    except requests.exceptions.RequestException as e:
                        st.error(f"API Error: {e}")

                        if e.response is not None:
                            st.code(e.response.text)

                    except (ValueError, KeyError) as e:
                        st.error(f"Prediction error: {e}")

        except Exception as e:
            st.error(f"CSV processing error: {e}")
