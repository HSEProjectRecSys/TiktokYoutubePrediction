
import os
import pandas as pd
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="TikTok Views Prediction", layout="wide")
st.title("TikTok Views Prediction")
st.caption("LightGBM + TF-IDF | Shofo dataset")

def get_data(path, params=None):
    try:
        response = requests.get(API + path, params=params, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as e:
        st.error(str(e))
        return None

tab1, tab2, tab3 = st.tabs(["Prediction", "History", "Statistics"])

with tab1:
    st.header("Video features")

    with st.form("prediction"):
        description = st.text_area("Description with hashtags")
        sticker = st.text_area("Text on video")
        transcript = st.text_area("Transcript")

        col1, col2 = st.columns(2)

        with col1:
            duration = st.number_input("Duration (seconds)", min_value=0.0, value=15.0)
            fps = st.number_input("FPS", min_value=0.0, value=30.0)
            width = st.number_input("Width", min_value=1, value=1080)
            height = st.number_input("Height", min_value=1, value=1920)
            hour = st.slider("Publication hour (UTC)", 0, 23, 12)
            days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            day = st.selectbox("Day of week (UTC)", days)

        with col2:
            region = st.text_input("Video region", "US")
            author_region = st.text_input("Author region", "US")
            language = st.text_input("Description language", "en")
            sticker_language = st.text_input("Sticker language", "")
            audio_language = st.text_input("Audio language", "en")

        is_ad = st.checkbox("Advertisement")
        is_ai = st.checkbox("AI generated")
        submitted = st.form_submit_button("Predict views")

    if submitted:
        description_length = len(description)
        sticker_length = len(sticker)
        transcript_length = len(transcript)

        hashtag_count = 0
        for word in description.split():
            if word.startswith("#") and len(word) > 1:
                hashtag_count += 1

        payload = {
            "tabular": {
                "duration_ms": duration * 1000,
                "fps": fps,
                "is_ad": is_ad,
                "is_ai_generated": is_ai,
                "has_description": bool(description.strip()),
                "has_hashtags": hashtag_count > 0,
                "has_sticker_text": bool(sticker.strip()),
                "width": width,
                "height": height,
                "desc_language": language or None,
                "sticker_language": sticker_language or None,
                "region": region or None,
                "author_region": author_region or None,
                "original_audio_language": audio_language or None,
                "hour_utc": hour,
                "day_of_week": days.index(day),
                "description_length": description_length,
                "hashtag_count": hashtag_count,
                "sticker_text_length": sticker_length,
                "transcript_length": transcript_length
            },
            "text": {
                "description_text": description,
                "sticker_text": sticker,
                "transcript": transcript
            }
        }

        try:
            with st.spinner("Predicting..."):
                response = requests.post(API + "/forward", json=payload, timeout=30)
                response.raise_for_status()
                result = response.json()

            st.metric("Predicted views", f"{result['predicted_views']:,.0f}")
            st.write("Model:", result["model_version"])
            st.write("Latency (ms):", result["latency_ms"])
            st.caption("Experimental prediction, not guaranteed views.")

        except requests.RequestException as e:
            st.error(str(e))

        with st.expander("Features sent to the model"):
            st.json(payload)

with tab2:
    st.header("Prediction history")

    if st.button("Load history"):
        history = get_data("/history", {"offset": 0, "limit": 100})

        if history is not None:
            st.session_state["history"] = history

    if "history" in st.session_state:
        history = st.session_state["history"]
        st.write("Total predictions:", history["total"])
        df = pd.DataFrame(history["items"])

        if not df.empty:
            col1, col2, col3 = st.columns(3)
            col1.metric("Average views", f"{df['predicted_views'].mean():,.0f}")
            col2.metric("Maximum views", f"{df['predicted_views'].max():,.0f}")
            col3.metric("Minimum views", f"{df['predicted_views'].min():,.0f}")
            st.caption("Statistics for loaded predictions")
            st.dataframe(df)
            st.line_chart(df.sort_values("id").set_index("id")["predicted_views"])
            st.download_button("Download CSV", df.to_csv(index=False), "predictions.csv", "text/csv")
        else:
            st.info("No predictions yet")

with tab3:
    st.header("Service statistics")

    if st.button("Load statistics"):
        stats = get_data("/stats")

        if stats is not None:
            st.metric("Total requests", stats["total_calls"])
            st.write("Latency p50 (ms):", stats["latency_p50_ms"])
            st.write("Latency p95 (ms):", stats["latency_p95_ms"])

        info = get_data("/info")

        if info is not None:
            st.write("Model:", info["model_version"])
            st.write("Dataset:", info["dataset"])
            st.write("Target:", info["target"])

        health = get_data("/health")

        if health is not None:
            st.success(health["status"])
            st.write("Database:", health["database"])
            st.write("Model:", health["model"])
