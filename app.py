import streamlit as st
import numpy as np
import mediapipe as mp
import pickle
from pathlib import Path
from PIL import Image

BASE = Path(__file__).parent
MODEL_DIR = BASE / "static" / "files" / "models"
st.set_page_config(page_title="ASL Sign Translator", page_icon="🤟", layout="centered")
st.title("🤟 AI-Powered ASL Sign Translator")
st.write("Recognize an ASL hand sign from a webcam snapshot or uploaded image.")

@st.cache_resource
def load_hands():
    return mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

@st.cache_resource
def load_model(path):
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data.get("model") if isinstance(data, dict) else data

def get_landmarks(image):
    rgb = np.array(image.convert("RGB"))
    results = load_hands().process(rgb)
    if not results.multi_hand_landmarks:
        return None
    hand = results.multi_hand_landmarks[0]
    features = [v for lm in hand.landmark for v in (lm.x, lm.y)]
    if len(features) != 42:
        return None
    return np.asarray(features, dtype=np.float32).reshape(1, -1)

model_files = sorted(MODEL_DIR.glob("*.pkl")) if MODEL_DIR.exists() else []
if not model_files:
    st.error("No model files were found in static/files/models.")
    st.stop()
selected = st.selectbox("Choose a trained model", model_files, format_func=lambda p: p.name)
source = st.radio("Image source", ["Webcam snapshot", "Upload image"], horizontal=True)
image = None
if source == "Webcam snapshot":
    captured = st.camera_input("Position your hand and capture")
    if captured:
        image = Image.open(captured)
else:
    uploaded = st.file_uploader("Upload a hand-sign image", type=["png", "jpg", "jpeg"])
    if uploaded:
        image = Image.open(uploaded)
if image:
    st.image(image, caption="Input image", use_container_width=True)
    if st.button("Recognize sign", type="primary"):
        with st.spinner("Detecting hand landmarks..."):
            features = get_landmarks(image)
            if features is None:
                st.warning("No hand detected. Try a clearer image with your hand fully visible.")
            else:
                try:
                    prediction = load_model(str(selected)).predict(features)[0]
                    st.success(f"Predicted sign: **{str(prediction).upper()}**")
                except Exception as e:
                    st.error(f"Prediction failed: {e}")
st.caption("Snapshot-based recognition. The original continuous real-time interface, training page and model-comparison page are not included in this Streamlit version.")
