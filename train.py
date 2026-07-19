import tensorflow as tf
import pickle

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Dense,
    Dropout,
    BatchNormalization,
    Rescaling,
    GlobalAveragePooling2D
)

from tensorflow.keras.callbacks import EarlyStopping

# =====================================
# DATASET PATH
# =====================================

TRAIN_PATH = r"dataset/archive (5)/seg_train/seg_train"

# =====================================
# LOAD DATASET
# =====================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_PATH,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(150, 150),
    batch_size=32
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_PATH,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(150, 150),
    batch_size=32
)

class_names = train_ds.class_names

print("Classes:", class_names)

# =====================================
# PERFORMANCE OPTIMIZATION
# =====================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)

# =====================================
# CNN MODEL
# =====================================

model = Sequential([

    Rescaling(1./255, input_shape=(150, 150, 3)),

    Conv2D(32, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(),

    Conv2D(64, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(),

    Conv2D(128, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(),

    GlobalAveragePooling2D(),

    Dense(256, activation='relu'),
    Dropout(0.5),

    Dense(128, activation='relu'),
    Dropout(0.3),

    Dense(len(class_names), activation='softmax')
])

# =====================================
# COMPILE MODEL
# =====================================

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# =====================================
# EARLY STOPPING
# =====================================

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

# =====================================
# TRAIN MODEL
# =====================================

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=30,
    callbacks=[early_stop]
)

# =====================================
# SAVE MODEL
# =====================================

model.save("models/intel_scene_classifier.keras")

# =====================================
# SAVE CLASS NAMES
# =====================================

with open("models/class_names.pkl", "wb") as f:
    pickle.dump(class_names, f)

# =====================================
# SAVE MODEL INFO
# =====================================

model_info = {
    "image_size": (150, 150),
    "classes": class_names,
    "num_classes": len(class_names)
}

with open("models/model_info.pkl", "wb") as f:
    pickle.dump(model_info, f)

print("\nModel Saved Successfully!")