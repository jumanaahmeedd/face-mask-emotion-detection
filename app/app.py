import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import numpy as np
import tempfile
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Face Mask & Emotion Detection",
    page_icon="😷",
    layout="wide"
)

st.title("😷 Face Mask & Emotion Detection System")
st.write("Upload an image or use your webcam to detect masks and emotions.")

# ---------------- PATHS ----------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MASK_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "mask_best.pt")
EMOTION_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "emotion_best.pt")

# ---------------- LOAD MODELS ----------------
@st.cache_resource
def load_models():
    mask_model = YOLO(MASK_MODEL_PATH)
    emotion_model = YOLO(EMOTION_MODEL_PATH)
    return mask_model, emotion_model

mask_model, emotion_model = load_models()

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙ Settings")

conf = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.4, 0.05)

mode = st.sidebar.radio("Mode", ["Image Upload", "Live Camera"])

# ---------------- UTILS ----------------
def count_results(results, model):
    counts = {}
    for box in results[0].boxes:
        cls = int(box.cls[0])
        name = model.names[cls]
        counts[name] = counts.get(name, 0) + 1
    return counts

# ---------------- IMAGE MODE ----------------
if mode == "Image Upload":

    uploaded = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

    if uploaded:

        image = Image.open(uploaded).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(image, use_container_width=True)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            image.save(tmp.name)
            img_path = tmp.name

        # Run models
        mask_results = mask_model.predict(img_path, conf=conf)
        emotion_results = emotion_model.predict(img_path, conf=conf)

        # Load image for drawing
        img = cv2.imread(img_path)

        img = mask_results[0].plot(img=img)
        img = emotion_results[0].plot(img=img)

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        with col2:
            st.subheader("Detection Result")
            st.image(img, use_container_width=True)

        st.divider()

        # ---------------- SUMMARY ----------------
        st.subheader("📊 Detection Summary")

        mask_counts = count_results(mask_results, mask_model)
        emotion_counts = count_results(emotion_results, emotion_model)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 😷 Mask Results")
            if mask_counts:
                for k, v in mask_counts.items():
                    st.success(f"{k}: {v}")
            else:
                st.info("No mask detected")

        with col2:
            st.markdown("### 😊 Emotion Results")
            if emotion_counts:
                for k, v in emotion_counts.items():
                    st.info(f"{k}: {v}")
            else:
                st.warning("No emotions detected")

# ---------------- LIVE CAMERA ----------------
else:

    st.warning("Press 'Stop' to end camera")

    start = st.button("Start Camera")

    frame_window = st.empty()

    if start:

        cap = cv2.VideoCapture(0)

        while cap.isOpened():

            ret, frame = cap.read()
            if not ret:
                break

            mask_results = mask_model.predict(frame, conf=conf, verbose=False)
            emotion_results = emotion_model.predict(frame, conf=conf, verbose=False)

            frame = mask_results[0].plot(img=frame)
            frame = emotion_results[0].plot(img=frame)

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            frame_window.image(frame, channels="RGB", use_container_width=True)

        cap.release()