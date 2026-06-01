import pandas as pd
import cv2
import numpy as np
import os

from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)

from sklearn.model_selection import train_test_split

import tensorflow as tf
import pickle

# -------------------------
# LOAD LABELS
# -------------------------

df = pd.read_excel("cleaned_labels.xlsx")

# -------------------------
# VOCAB
# -------------------------

all_text = ""

for text in df['Label']:
    all_text += str(text)

vocab = sorted(set(all_text))

char_to_num = {
    char: idx
    for idx, char in enumerate(vocab)
}

num_to_char = {
    idx: char
    for idx, char in enumerate(vocab)
}

vocab_size = len(vocab)

print("Vocabulary Size:", vocab_size)

# -------------------------
# PREPARE DATA
# -------------------------

images = []
labels = []
label_lengths = []

for i in range(len(df)):

    image_name = df.iloc[i]['Image Name']

    text = str(df.iloc[i]['Label'])

    folder_name, file_name = image_name.split("_", 1)

    img_path = f"dataset/{folder_name}/{file_name}"

    if not os.path.exists(img_path):

        print("Missing:", img_path)
        continue

    img = cv2.imread(
        img_path,
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:
        continue

    # -------------------------
    # PREPROCESSING
    # -------------------------

    img = cv2.resize(
        img,
        (512,64)
    )

    img = cv2.GaussianBlur(
        img,
        (3,3),
        0
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8,8)
    )

    img = clahe.apply(img)

    img = cv2.convertScaleAbs(
        img,
        alpha=1.2,
        beta=0
    )

    img = img.astype(np.float32) / 255.0

    img = np.expand_dims(
        img,
        axis=-1
    )

    # -------------------------
    # DEBUG SAVE
    # -------------------------

    if i < 5:

        debug_img = (img * 255).astype(np.uint8)

        cv2.imwrite(
            f"debug_gru_{i}.png",
            debug_img
        )

    # -------------------------
    # ENCODE LABEL
    # -------------------------

    encoded = [
        char_to_num[c]
        for c in text
    ]

    images.append(img)

    labels.append(encoded)

    label_lengths.append(len(encoded))

# -------------------------
# PAD LABELS
# -------------------------

labels = pad_sequences(
    labels,
    padding='post'
)

# -------------------------
# ARRAYS
# -------------------------

X = np.array(images)

y = np.array(labels)

label_lengths = np.array(
    label_lengths
).reshape(-1,1)

print("\nTotal Samples:", len(images))

print("X shape:", X.shape)

print("y shape:", y.shape)

# -------------------------
# SAVE INDICES
# -------------------------

indices = np.arange(len(X))

# -------------------------
# TRAIN TEST SPLIT
# -------------------------

(
    X_train,
    X_test,
    y_train,
    y_test,
    train_label_len,
    test_label_len,
    train_idx,
    test_idx

) = train_test_split(
    X,
    y,
    label_lengths,
    indices,
    test_size=0.2,
    random_state=42
)

# -------------------------
# SAVE TEST INDICES
# -------------------------

np.save(
    "test_indices_gru.npy",
    test_idx
)

# -------------------------
# MODEL INPUTS
# -------------------------

input_img = layers.Input(
    shape=(64,512,1),
    name="image"
)

labels_input = layers.Input(
    name="labels",
    shape=(None,),
    dtype="int32"
)

input_length = layers.Input(
    name="input_length",
    shape=(1,),
    dtype="int64"
)

label_length = layers.Input(
    name="label_length",
    shape=(1,),
    dtype="int64"
)

# =====================================================
# CNN
# =====================================================

# -------------------------
# BLOCK 1
# -------------------------

x = layers.Conv2D(
    64,
    (3,3),
    padding="same",
    activation="relu"
)(input_img)

x = layers.BatchNormalization()(x)

x = layers.MaxPooling2D(
    (2,2)
)(x)

# -------------------------
# BLOCK 2
# -------------------------

x = layers.Conv2D(
    128,
    (3,3),
    padding="same",
    activation="relu"
)(x)

x = layers.BatchNormalization()(x)

x = layers.MaxPooling2D(
    (2,2)
)(x)

# -------------------------
# BLOCK 3
# -------------------------

x = layers.Conv2D(
    256,
    (3,3),
    padding="same",
    activation="relu"
)(x)

x = layers.BatchNormalization()(x)

x = layers.MaxPooling2D(
    (2,1)
)(x)

# -------------------------
# BLOCK 4
# -------------------------

x = layers.Conv2D(
    512,
    (3,3),
    padding="same",
    activation="relu"
)(x)

x = layers.BatchNormalization()(x)

x = layers.MaxPooling2D(
    (2,1)
)(x)

print("\nCNN Output Shape:", x.shape)

# =====================================================
# RESHAPE
# =====================================================

shape = x.shape

x = layers.Reshape(
    target_shape=(
        int(shape[2]),
        int(shape[1] * shape[3])
    )
)(x)

# =====================================================
# BiGRU
# =====================================================

x = layers.Bidirectional(
    layers.GRU(
        256,
        return_sequences=True,
        dropout=0.2
    )
)(x)

x = layers.Bidirectional(
    layers.GRU(
        128,
        return_sequences=True,
        dropout=0.2
    )
)(x)

# =====================================================
# OUTPUT
# =====================================================

y_pred = layers.Dense(
    vocab_size + 1,
    activation="softmax",
    name="y_pred"
)(x)

# =====================================================
# PREDICTION MODEL
# =====================================================

prediction_model = models.Model(
    inputs=input_img,
    outputs=y_pred
)

prediction_model.summary()

# =====================================================
# INPUT LENGTHS
# =====================================================

output_timesteps = prediction_model.output_shape[1]

print("\nOutput Timesteps:", output_timesteps)

train_input_len = np.ones(
    (len(X_train), 1)
) * output_timesteps

test_input_len = np.ones(
    (len(X_test), 1)
) * output_timesteps

# =====================================================
# CTC LOSS
# =====================================================

loss_out = layers.Lambda(
    lambda args: tf.keras.backend.ctc_batch_cost(*args),
    output_shape=(1,),
    name="ctc"
)(
    [
        labels_input,
        y_pred,
        input_length,
        label_length
    ]
)

# =====================================================
# TRAINING MODEL
# =====================================================

training_model = models.Model(
    inputs=[
        input_img,
        labels_input,
        input_length,
        label_length
    ],
    outputs=loss_out
)

# =====================================================
# COMPILE
# =====================================================

training_model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0005
    ),
    loss=lambda y_true, y_pred: y_pred
)

training_model.summary()

# =====================================================
# DUMMY TARGETS
# =====================================================

dummy_train = np.zeros(
    (len(X_train), 1)
)

dummy_test = np.zeros(
    (len(X_test), 1)
)

# =====================================================
# CALLBACKS
# =====================================================

checkpoint = ModelCheckpoint(
    "best_crnn_gru.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=7,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=2,
    verbose=1,
    min_lr=1e-6
)

# =====================================================
# TRAIN
# =====================================================

history = training_model.fit(
    x=[
        X_train,
        y_train,
        train_input_len,
        train_label_len
    ],

    y=dummy_train,

    validation_data=(
        [
            X_test,
            y_test,
            test_input_len,
            test_label_len
        ],
        dummy_test
    ),

    batch_size=8,

    epochs=40,

    callbacks=[
        checkpoint,
        early_stop,
        reduce_lr
    ]
)

print("\nTraining Complete!")

# =====================================================
# COPY WEIGHTS
# =====================================================

prediction_model.set_weights(
    training_model.get_weights()[
        :len(prediction_model.get_weights())
    ]
)

# =====================================================
# SAVE MODELS
# =====================================================

training_model.save(
    "training_model_gru.keras"
)

prediction_model.save(
    "prediction_model_gru.keras"
)

print("\nModels Saved!")

# =====================================================
# SAVE HISTORY
# =====================================================

with open(
    "custom_history_gru.pkl",
    "wb"
) as f:

    pickle.dump(
        history.history,
        f
    )
