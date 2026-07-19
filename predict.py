import tensorflow as tf
import numpy as np
import pickle

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# =====================================
# LOAD MODEL
# =====================================

model = load_model("models/intel_scene_classifier.keras")

with open("models/class_names.pkl", "rb") as f:
    class_names = pickle.load(f)

print("Classes:", class_names)

# =====================================
# IMAGE PATH
# =====================================

IMAGE_PATH = r"dataset/archive (5)/seg_pred/seg_pred/84.jpg"

# =====================================
# LOAD IMAGE
# =====================================

img = image.load_img(
    IMAGE_PATH,
    target_size=(150, 150)
)

img_array = image.img_to_array(img)

img_array = np.expand_dims(img_array, axis=0)

# =====================================
# PREDICTION
# =====================================

predictions = model.predict(img_array)

predicted_class_index = np.argmax(predictions)

predicted_class = class_names[predicted_class_index]

confidence = np.max(predictions) * 100

print("\nPrediction Result")
print("-------------------")

print(f"Predicted Class : {predicted_class}")
print(f"Confidence      : {confidence:.2f}%")

# =====================================
# TOP 3 PREDICTIONS
# =====================================

top3_indices = np.argsort(predictions[0])[::-1][:3]

print("\nTop 3 Predictions")

for idx in top3_indices:
    print(
        f"{class_names[idx]} : {predictions[0][idx]*100:.2f}%"
    )


