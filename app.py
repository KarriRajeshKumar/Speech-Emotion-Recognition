import streamlit as st
import tensorflow as tf
import librosa
import numpy as np
import pickle

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎤",
    layout="centered"
)

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_model():

    model = tf.keras.models.load_model("models/Final_model.keras")

    with open("models/scaler.pkl","rb") as f:
        scaler = pickle.load(f)

    with open("models/encoder.pkl","rb") as f:
        encoder = pickle.load(f)

    return model, scaler, encoder


model, scaler, encoder = load_model()

# -----------------------------
# Feature Extraction
# -----------------------------
def extract_features(audio_file):

    data, sr = librosa.load(audio_file, duration=2.5, offset=0.6)

    zcr = librosa.feature.zero_crossing_rate(y=data)
    rmse = librosa.feature.rms(y=data)
    mfcc = librosa.feature.mfcc(y=data, sr=sr)

    features = np.hstack((
        np.ravel(zcr),
        np.ravel(rmse),
        np.ravel(mfcc.T)
    ))

    if len(features) < 2376:
        features = np.pad(features,(0,2376-len(features)))
    else:
        features = features[:2376]

    return features


# -----------------------------
# Prediction
# -----------------------------
def predict_emotion(audio_file):

    features = extract_features(audio_file)

    features = features.reshape(1,-1)

    features = scaler.transform(features)

    features = np.expand_dims(features, axis=2)

    prediction = model.predict(features)

    class_index = np.argmax(prediction)

    emotion = encoder.categories_[0][class_index]

    return emotion


# -----------------------------
# UI
# -----------------------------

st.markdown(
"""
<h1 style='text-align: center; color: #FF4B4B;'>
🎤 Speech Emotion Recognition
</h1>
""",
unsafe_allow_html=True
)

st.write("")
st.write("Upload a speech audio file and the model will detect the emotion from the voice.")

st.write("")

audio_file = st.file_uploader(
    "Upload a WAV audio file",
    type=["wav"]
)

if audio_file is not None:

    st.audio(audio_file)

    st.write("")

    if st.button("🔍 Predict Emotion"):

        with st.spinner("Analyzing emotion..."):

            emotion = predict_emotion(audio_file)

        st.success(f"Detected Emotion: **{emotion.upper()}**")

        st.balloons()