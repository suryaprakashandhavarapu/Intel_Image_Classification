import tensorflow as tf
import numpy as np
import pickle
import seaborn as sns
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

# =====================================
# LOAD MODEL
# =====================================

model = load_model(
    "models/intel_scene_classifier.keras"
)

with open("models/class_names.pkl", "rb") as f:
    class_names = pickle.load(f)

print("Classes:", class_names)

# =====================================
# TEST DATASET
# =====================================

TEST_PATH = r"dataset/archive (5)/seg_test/seg_test"

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_PATH,
    image_size=(150, 150),
    batch_size=32,
    shuffle=False
)

# =====================================
# TRUE LABELS
# =====================================

y_true = np.concatenate(
    [y for x, y in test_ds],
    axis=0
)

# =====================================
# PREDICTIONS
# =====================================

predictions = model.predict(test_ds)

y_pred = np.argmax(
    predictions,
    axis=1
)

# =====================================
# ACCURACY
# =====================================

accuracy = np.mean(y_true == y_pred)

print("\nTest Accuracy")
print("-------------------")

print(f"Accuracy : {accuracy*100:.2f}%")

# =====================================
# CLASSIFICATION REPORT
# =====================================

print("\nClassification Report")
print("-------------------")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=class_names
    )
)

# =====================================
# CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
    y_true,
    y_pred
)

plt.figure(figsize=(8,6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.title("Confusion Matrix")

plt.tight_layout()

plt.savefig(
    "results/confusion_matrix.png"
)

plt.show()