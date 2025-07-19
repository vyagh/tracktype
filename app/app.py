"""Streamlit web app for genre classification."""

import sys
import os
import tempfile

import streamlit as st
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.feature_extractor import extract_features  # noqa: E402
from src.model import predict  # noqa: E402
from src.config import SAMPLE_RATE  # noqa: E402

st.set_page_config(page_title="Genre Classifier", layout="centered")

st.title("Genre Classifier")
st.caption("Upload a song and find out what genre it is.")

uploaded_file = st.file_uploader(
    "Drop an audio file here",
    type=["wav", "mp3", "ogg", "flac"],
    label_visibility="collapsed",
)

if uploaded_file is not None:
    suffix = os.path.splitext(uploaded_file.name)[1]
    audio_bytes = uploaded_file.read()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    st.audio(audio_bytes, format=f"audio/{suffix.lstrip('.')}")

    with st.spinner("Analyzing..."):
        try:
            features_df = extract_features(tmp_path)
            result = predict(features_df)
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.stop()
        except Exception as exc:
            st.error(f"Could not process this file: {exc}")
            st.stop()

    genre = result["label"]
    confidence = result["confidence"]
    proba = result["probabilities"]
    classes = result["all_classes"]

    # main result
    st.divider()
    col1, col2 = st.columns([1, 1])
    col1.metric("Genre", genre.capitalize())
    col2.metric("Confidence", f"{confidence:.1f}%")

    # genre breakdown - horizontal bar chart
    sorted_idx = np.argsort(proba)
    sorted_labels = [classes[i].capitalize() for i in sorted_idx]
    sorted_probs = [proba[i] * 100 for i in sorted_idx]

    fig_bar, ax_bar = plt.subplots(figsize=(6, 3.2))
    colors = ["#4a90d9" if classes[i] == genre else "#d0d0d0" for i in sorted_idx]
    ax_bar.barh(sorted_labels, sorted_probs, color=colors)
    ax_bar.set_xlim(0, 105)
    ax_bar.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.0f%%"))
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.tick_params(left=False)
    fig_bar.tight_layout()
    st.pyplot(fig_bar)

    # spectrogram
    y, sr = librosa.load(tmp_path, sr=SAMPLE_RATE, duration=None)
    S = librosa.feature.melspectrogram(y=y, sr=sr)
    S_dB = librosa.power_to_db(S, ref=np.max)

    fig_spec, ax_spec = plt.subplots(figsize=(8, 2.5))
    img = librosa.display.specshow(S_dB, sr=sr, x_axis="time", y_axis="mel", ax=ax_spec)
    fig_spec.colorbar(img, ax=ax_spec, format="%+.0f dB")
    ax_spec.set_title("")
    ax_spec.set_ylabel("Hz")
    fig_spec.tight_layout()

    with st.expander("Mel spectrogram"):
        st.pyplot(fig_spec)

    os.unlink(tmp_path)
