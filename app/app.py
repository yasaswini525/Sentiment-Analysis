"""A small Streamlit front end for the trained sentiment classifier."""

import streamlit as st

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from predict_sentiment import predict_sentiment  # noqa: E402


st.set_page_config(page_title="Review Sentiment Checker", page_icon="🎬", layout="centered")
st.title("🎬 Review Sentiment Checker")
st.write("Enter a movie or customer review and the trained model will estimate its sentiment.")

review = st.text_area("Your review", placeholder="For example: The story was engaging and the acting was excellent.")
if st.button("Analyze sentiment", type="primary"):
    if not review.strip():
        st.warning("Please enter a review first.")
    else:
        try:
            prediction = predict_sentiment(review)
        except (RuntimeError, OSError, ValueError) as error:
            st.error(f"Could not analyze the review: {error}")
        else:
            if prediction == "Positive":
                st.success(f"Predicted sentiment: **{prediction}**")
            else:
                st.error(f"Predicted sentiment: **{prediction}**")

st.caption("Educational demonstration only. Predictions may be incorrect, especially for sarcasm or mixed opinions.")
