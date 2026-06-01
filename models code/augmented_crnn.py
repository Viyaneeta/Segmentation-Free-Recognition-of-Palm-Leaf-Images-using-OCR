import pandas as pd
import cv2
import numpy as np
import os
import pickle

from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import ModelCheckpoint
from sklearn.model_selection import train_test_split
import tensorflow as tf
import unicodedata

# -------------------------
# LOAD LABELS
# -------------------------

df = pd.read_excel("cleaned_labels.xlsx")

df['Label'] = df['Label'].apply(
    lambda x: unicodedata.normalize("NFC", str(x))
)

# -------------------------
# VOCAB
# -------------------------

all_text = ""

for text in df['Label']:

    all_text += str(text)

vocab = sorted(set(all_text))

char_to_num = {
    char: idx + 1
    for idx, char in enumerate(vocab)
}

num_to_char = {
    idx + 1: char
    for idx, char in enumerate(vocab)
}

vocab_size = len(vocab) + 2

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

    # -------------------------
    # CORRECT DATASET PATH
    # -------------------------

    folder_name, file_name = image_name.split("_", 1)

    img_path = f"dataset/{folder_name}/{file_name}"

    if not os.path.exists(img_path):

        print("Missing:", img_path)

        continue

    # -------------------------
    # LOAD IMAGE
    # -------------------------

    img = cv2.imread(
        img_path,
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:

        continue

    # -------------------------
    # FINAL OCR PREPROCESSING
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
        alpha=1.3,
        beta=-20
    )

    img = img.astype(np.float32) / 255.0

    img = np.expand_dims(
        img,
        axis=-1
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
# INPUT LENGTHS
# -------------------------

input_lengths = np.ones(
    (len(images), 1)
) * 128

label_lengths = np.array(
    label_lengths
).reshape(-1,1)

# -------------------------
# CONVERT ARRAYS
# -------------------------

X = np.array(images)

y = np.array(labels)

print("\nTotal Samples:", len(images))

print("X shape:", X.shape)

print("y shape:", y.shape)

# -------------------------
# SAVE INDICES
# -------------------------

indices = np.arange(
    len(X)
)

# -------------------------
# TRAIN TEST SPLIT
# -------------------------

(
    X_train,
    X_test,
    y_train,
    y_test,
    train_input_len,
    test_input_len,
    train_label_len,
    test_label_len,
    train_idx,
    test_idx

) = train_test_split(
    X,
    y,
    input_lengths,
    label_lengths,
    indices,
    test_size=0.2,
    random_state=42
)

# -------------------------
# SAVE TEST INDICES
# -------------------------

np.save(
    "test_indices.npy",
    test_idx
)
# =====================================
# AUGMENT TRAINING DATA ONLY
# =====================================

augmented_images = []

augmented_labels = []

augmented_label_lengths = []

for i in range(len(X_train)):

    img = X_train[i]

    label = y_train[i]

    label_len = train_label_len[i]

    # ORIGINAL

    augmented_images.append(img)

    augmented_labels.append(label)

    augmented_label_lengths.append(label_len)

    img_uint8 = (
        img.squeeze() * 255
    ).astype(np.uint8)

    rows, cols = img_uint8.shape

    # ROTATION AUGMENTATION

    M = cv2.getRotationMatrix2D(
        (cols / 2, rows / 2),
        2,
        1
    )

    rotated = cv2.warpAffine(
        img_uint8,
        M,
        (cols, rows)
    )

    rotated = rotated.astype(np.float32) / 255.0

    rotated = np.expand_dims(
        rotated,
        axis=-1
    )

    augmented_images.append(rotated)

    augmented_labels.append(label)

    augmented_label_lengths.append(label_len)

# -------------------------
# CONVERT BACK
# -------------------------

X_train = np.array(
    augmented_images
)

y_train = np.array(
    augmented_labels
)

train_label_len = np.array(
    augmented_label_lengths
)

train_input_len = np.ones(
    (len(X_train), 1)
) * 128

print(
    "\nTraining samples after augmentation:",
    len(X_train)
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
    dtype="float32"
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

# -------------------------
# CNN BLOCKS
# -------------------------

x = layers.Conv2D(
    64,
    (3,3),
    activation="relu",
    padding="same"
)(input_img)

x = layers.MaxPooling2D((2,2))(x)

x = layers.Conv2D(
    128,
    (3,3),
    activation="relu",
    padding="same"
)(x)

x = layers.MaxPooling2D((2,2))(x)

print("\nCNN Output Shape:", x.shape)

# -------------------------
# RESHAPE
# -------------------------

x = layers.Permute((2, 1, 3))(x)
x = layers.Reshape(
    target_shape=(128,2048)
)(x)

# -------------------------
# BiGRU
# -------------------------

x = layers.Bidirectional(
    layers.GRU(
        128,
        return_sequences=True
    )
)(x)

x = layers.Bidirectional(
    layers.GRU(
        64,
        return_sequences=True
    )
)(x)

# -------------------------
# OUTPUT
# -------------------------

y_pred = layers.Dense(
    vocab_size,
    activation="softmax"
)(x)

# -------------------------
# CTC LOSS
# -------------------------

loss_out = layers.Lambda(
    lambda args:
    tf.keras.backend.ctc_batch_cost(*args),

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

# -------------------------
# FINAL MODEL
# -------------------------

model = models.Model(
    inputs=[
        input_img,
        labels_input,
        input_length,
        label_length
    ],
    outputs=loss_out
)

# -------------------------
# COMPILE
# -------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0005
    ),
    loss=lambda y_true, y_pred: y_pred
)

model.summary()

# -------------------------
# DUMMY TARGETS
# -------------------------

dummy_train = np.zeros(
    (len(X_train), 1)
)

dummy_test = np.zeros(
    (len(X_test), 1)
)

# -------------------------
# TRAIN
# -------------------------

checkpoint = ModelCheckpoint(
    "best_augmented_crnn_v2.h5",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

history = model.fit(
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

    epochs=25,

    callbacks=[checkpoint]
)

print("\nTraining Complete!")

# -------------------------
# SAVE MODEL
# -------------------------

model.save(
    "augmented_crnn.h5"
)

print("\nModel Saved!")

# -------------------------
# SAVE HISTORY
# -------------------------

with open(
    "augmented_history.pkl",
    "wb"
) as f:

    pickle.dump(
        history.history,
        f
    )
