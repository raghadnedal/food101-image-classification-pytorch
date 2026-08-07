import os

import requests
import streamlit as st
from PIL import Image


API_URL = os.getenv(
    "FOOD101_API_URL",
    "https://food101-image-classification-pytorch.onrender.com",
)


st.set_page_config(
    page_title="Food-101 Classifier",
    page_icon="🍽️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-title {
        font-size: 3rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    .subtitle {
    color: #777;
    font-size: 1.1rem;
    margin-bottom: 2rem;
    }
    .stButton > button {
    border-radius: 12px;
    font-weight: 600;
    }
    [data-testid="stFileUploader"] {
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 16px;
    padding: 1rem;
    }
    .result-card {
    padding: 1.5rem;
    border-radius: 18px;
    border: 1px solid rgba(128, 128, 128, 0.25);
    background: rgba(128, 128, 128, 0.06);
    }
    .prediction-name {
    color: #ff4b4b;
    font-weight: 800;
    }
    [data-testid="stImage"] img {
    border-radius: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


st.markdown(
    '<div class="main-title">Food-101 Image Classifier</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<dev class ="subtitle"> '
    'Upload a food image and let ConvNeXt-Tiny classify it.'
    '<dev/>',
    unsafe_allow_html=True,
)

info_col1, info_col2, info_col3 = st.columns(3)

with info_col1:
    st.metric("Classes", "101")

with info_col2:
    st.metric("Model", "ConvNeXt-Tiny")

with info_col3:
    st.metric("API", "Cloud Hosted")


uploaded_file = st.file_uploader(
    "Upload a food image",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    image_column, result_column = st.columns([1, 1])

    with image_column:
        st.image(
            image,
            caption="Uploaded image",
            use_container_width=True,
        )

    with result_column:
        analyze_clicked = st.button(
            "Analyze Image",
            type="primary",

        )
        if analyze_clicked:
            with st.spinner("Analyzing image..."):
                uploaded_file.seek(0)

        try:
            response = requests.post(
                f"{API_URL}/predict",
                files={
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type,
                    )
                },
                timeout=120,
            )

            response.raise_for_status()
            result = response.json()

            with st.container(border=True):
                predicted_class = (
                    result["predicted_class"]
                    .replace("_", " ")
                    .title()
                )

                confidence = float(result["confidence"])

                st.subheader("Prediction")
                st.markdown(
                    f'<div class="prediction-name">{predicted_class}</div>',
                    unsafe_allow_html=True,
                )

                st.metric(
                    "Confidence",
                    f"{confidence * 100:.2f}%",
                )

                st.progress(confidence)

                st.subheader("Top-5 Predictions")

                for item in result["top_k"]:
                    class_name = (
                        item["class_name"]
                        .replace("_", " ")
                        .title()
                    )

                    item_confidence = float(
                        item["confidence"]
                    )

                    st.write(
                        f"**{class_name}** — "
                        f"{item_confidence * 100:.2f}%"
                    )

                    st.progress(item_confidence)
                    if confidence < 0.50:
                        st.warning(
                            "The model is not confident enough. "
                            "Try a clearer image."
                        )

        except requests.Timeout:
            st.error(
                "The API took too long to respond. "
                "The free service may be waking up."
            )

        except requests.RequestException as error:
            st.error(
                f"Prediction request failed: {error}"
            )
