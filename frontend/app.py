# ============================================================
# DEEPFAKE EVIDENCE VERIFICATION
# STREAMLIT FRONTEND
# ============================================================

import os
import sys
import tempfile

import streamlit as st
import torch
from torchvision import transforms
from PIL import Image


# ============================================================
# PATHS
# ============================================================

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(CURRENT_DIR)
MODELS_DIR = os.path.join(PROJECT_DIR, "models")

MODEL_PATH = os.path.join(
    MODELS_DIR,
    "best_model.pth"
)


# ============================================================
# IMPORT MODEL
# ============================================================

if MODELS_DIR not in sys.path:
    sys.path.insert(0, MODELS_DIR)

from model import DeepfakeDetector


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Deepfake Evidence Verification",
    page_icon="🔍",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main {
        background-color: #0e1117;
    }

    .title {
        font-size: 42px;
        font-weight: 700;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #9aa0a6;
        font-size: 18px;
        margin-bottom: 30px;
    }

    .result-real {
        background-color: #123d28;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        border: 1px solid #2ea043;
    }

    .result-fake {
        background-color: #451a1a;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        border: 1px solid #f85149;
    }

    .result-title {
        font-size: 30px;
        font-weight: 700;
    }

    .confidence {
        font-size: 42px;
        font-weight: 700;
        text-align: center;
    }

    .evidence {
        background-color: #172b43;
        border-radius: 10px;
        padding: 20px;
        font-size: 17px;
    }

    .warning {
        background-color: #302b18;
        border-radius: 10px;
        padding: 15px;
        color: #d9c36c;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="title">🔍 Deepfake Evidence Verification</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Based Visual Analysis for Image Authenticity Verification'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# DEVICE
# ============================================================

if torch.backends.mps.is_available():
    device = torch.device("mps")

elif torch.cuda.is_available():
    device = torch.device("cuda")

else:
    device = torch.device("cpu")


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    model = DeepfakeDetector()
    model = model.to(device)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device
    )

    # Your current checkpoint format
    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

    else:

        # Fallback
        model.load_state_dict(
            checkpoint,
            strict=True
        )

    model.eval()

    return model


# ============================================================
# LOAD MODEL SAFELY
# ============================================================

try:

    model = load_model()

    model_status = True

except Exception as e:

    model_status = False

    st.error(
        f"❌ Model loading failed:\n\n{e}"
    )


# ============================================================
# IMAGE TRANSFORMATION
# ============================================================

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_image(image):

    image = image.convert("RGB")

    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(device)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted_class = torch.max(
            probabilities,
            dim=1
        )

    predicted_class = predicted_class.item()

    confidence = confidence.item()

    fake_probability = probabilities[0][0].item()

    real_probability = probabilities[0][1].item()

    if predicted_class == 0:
        prediction = "FAKE"
    else:
        prediction = "REAL"

    return (
        prediction,
        confidence,
        fake_probability,
        real_probability
    )


# ============================================================
# UPLOAD SECTION
# ============================================================

st.divider()

st.subheader("📤 Upload Image")

uploaded_file = st.file_uploader(
    "Choose an image for verification",
    type=[
        "jpg",
        "jpeg",
        "png",
        "webp"
    ]
)


# ============================================================
# ANALYSIS
# ============================================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.session_state["uploaded_image"] = image

    st.subheader("🖼️ Submitted Image")

    st.image(
        image,
        caption="Image submitted for verification",
        use_container_width=True
    )

    st.divider()

    analyze = st.button(
        "🔍 Analyze Image",
        use_container_width=True
    )

    if analyze:

        if not model_status:

            st.error(
                "Model is not available."
            )

        else:

            with st.spinner(
                "Analyzing image with trained model..."
            ):

                try:

                    (
                        prediction,
                        confidence,
                        fake_probability,
                        real_probability
                    ) = predict_image(image)

                except Exception as e:

                    st.error(
                        f"Prediction failed:\n\n{e}"
                    )

                    st.stop()


            # =================================================
            # RESULT
            # =================================================

            st.divider()

            st.header("🔎 Model Prediction")

            if prediction == "REAL":

                st.markdown(
                    f"""
                    <div class="result-real">
                        <div class="result-title">
                            ✅ Prediction: REAL
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    f"""
                    <div class="result-fake">
                        <div class="result-title">
                            ❌ Prediction: FAKE
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )


            # =================================================
            # CONFIDENCE
            # =================================================

            st.subheader("🎯 Model Confidence")

            st.markdown(
                f"""
                <div class="confidence">
                    {confidence * 100:.2f}%
                </div>
                """,
                unsafe_allow_html=True
            )


            # =================================================
            # PROBABILITIES
            # =================================================

            st.divider()

            st.header("📊 Prediction Probability")

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("❌ Fake Probability")

                st.metric(
                    "FAKE",
                    f"{fake_probability * 100:.2f}%"
                )

                st.progress(
                    fake_probability
                )

            with col2:

                st.subheader("✅ Real Probability")

                st.metric(
                    "REAL",
                    f"{real_probability * 100:.2f}%"
                )

                st.progress(
                    real_probability
                )


            # =================================================
            # EVIDENCE SUMMARY
            # =================================================

            st.divider()

            st.header("📋 Evidence Summary")

            if prediction == "REAL":

                evidence_text = (
                    "The trained deep learning model detected "
                    "visual patterns that are more consistent "
                    "with the REAL class. The model assigns "
                    f"{real_probability * 100:.2f}% probability "
                    "to the real class."
                )

            else:

                evidence_text = (
                    "The trained deep learning model detected "
                    "visual patterns that are more consistent "
                    "with the FAKE class. The model assigns "
                    f"{fake_probability * 100:.2f}% probability "
                    "to the fake class."
                )

            st.markdown(
                f"""
                <div class="evidence">
                    {evidence_text}
                </div>
                """,
                unsafe_allow_html=True
            )


            # =================================================
            # INTERPRETATION
            # =================================================

            st.subheader("🧠 Model Interpretation")

            if confidence >= 0.90:

                interpretation = (
                    f"The model shows a high-confidence "
                    f"{prediction} classification "
                    f"({confidence * 100:.2f}%)."
                )

            elif confidence >= 0.70:

                interpretation = (
                    f"The model shows a moderate-confidence "
                    f"{prediction} classification "
                    f"({confidence * 100:.2f}%)."
                )

            else:

                interpretation = (
                    f"The model's confidence is relatively low "
                    f"({confidence * 100:.2f}%). The result should "
                    "be treated cautiously."
                )

            st.info(interpretation)


            # =================================================
            # IMPORTANT DISCLAIMER
            # =================================================

            st.divider()

            st.markdown(
                """
                <div class="warning">
                ⚠️ <b>Important:</b><br><br>
                This result is an AI model prediction based on
                learned visual patterns. It should be treated as
                supporting evidence and not as absolute proof of
                authenticity.
                </div>
                """,
                unsafe_allow_html=True
            )


# ============================================================
# NO IMAGE
# ============================================================

else:

    st.info(
        "👆 Upload an image above to begin analysis."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Deepfake Evidence Verification • "
    "AI-Based Visual Analysis"
)