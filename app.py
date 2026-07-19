import streamlit as st
import tensorflow as tf
import numpy as np
import pickle

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# =====================================

# PAGE CONFIG

# =====================================

st.set_page_config(
page_title="Intel Image Classification",
page_icon="🖼️",
layout="centered"
)

st.title("🖼️ Intel Image Classification")
st.write("Upload an image and predict its scene category.")

# =====================================

# LOAD MODEL

# =====================================

@st.cache_resource
def load_prediction_model():

    model = load_model("models/intel_scene_classifier.keras")

    with open("models/class_names.pkl", "rb") as f:
        class_names = pickle.load(f)

    return model, class_names

model, class_names = load_prediction_model()

# =====================================

# FILE UPLOADER

# =====================================

uploaded_file = st.file_uploader(
"Choose an Image",
type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    img = Image.open(uploaded_file)

    st.image(
        img,
        caption="Uploaded Image",
        use_container_width=True
    )

    # =====================================
    # PREPROCESS IMAGE
    # =====================================

    img = img.resize((150, 150))

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    # =====================================
    # PREDICTION
    # =====================================

    predictions = model.predict(img_array)

    predicted_index = np.argmax(predictions)

    predicted_class = class_names[predicted_index]

    confidence = np.max(predictions) * 100

    # =====================================
    # DISPLAY RESULTS
    # =====================================

    st.success(
        f"Prediction: {predicted_class}"
    )

    st.info(
        f"Confidence: {confidence:.2f}%"
    )

    # =====================================
    # TOP 3 PREDICTIONS
    # =====================================

    st.subheader("Top 3 Predictions")

    top3_indices = np.argsort(
        predictions[0]
    )[::-1][:3]

    for idx in top3_indices:

        probability = predictions[0][idx] * 100

        st.write(
            f"{class_names[idx]} : {probability:.2f}%"
        )

    # =====================================
    # PROBABILITY CHART
    # =====================================

    st.subheader("Class Probabilities")

    chart_data = {
        class_names[i]: float(predictions[0][i])
        for i in range(len(class_names))
    }

    st.bar_chart(chart_data)
