import pandas as pd
import cv2
import numpy as np
import os
import pickle
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.applications import EfficientNetB0

from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)

from sklearn.model_selection import train_test_split

# =====================================
# LOAD LABELS
# =====================================

df = pd.read_excel(
    "cleaned_labels.xlsx"
)

# =====================================
# BUILD VOCAB
# =====================================

all_text = ""

for text in df['Label']:

    all_text += str(text)

vocab = sorted(set(all_text))

# =====================================
# LABEL MAPPING
# =====================================

# 0 RESERVED FOR PADDING

char_to_num = {
    char: idx + 1
    for idx, char in enumerate(vocab)
}

num_to_char = {
    idx + 1: char
    for idx, char in enumerate(vocab)
}

# +1 FOR PADDING
# +1 FOR CTC BLANK

vocab_size = len(vocab) + 2

print(
    "Vocabulary Size:",
    vocab_size
)

# =====================================
# IMAGE PREPROCESSING
# =====================================

def preprocess_image(img_path):

    img = cv2.imread(
        img_path,
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:
        return None

    img = cv2.resize(
        img,
        (512, 64)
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
        alpha=1.4,
        beta=-10
    )

    img = img.astype(
        np.float32
    ) / 255.0

    # GRAYSCALE -> RGB

    img = np.stack(
        [img, img, img],
        axis=-1
    )

    return img

# =====================================
# PREPARE DATA
# =====================================

images = []

labels = []

label_lengths = []

missing = 0

for i in range(len(df)):

    image_name = df.iloc[i]['Image Name']

    text = str(
        df.iloc[i]['Label']
    )

    try:

        folder_name, file_name = image_name.split(
            "_",
            1
        )

    except:

        continue

    img_path = (
        f"dataset/{folder_name}/{file_name}"
    )

    if not os.path.exists(img_path):

        missing += 1

        continue

    img = preprocess_image(img_path)

    if img is None:

        missing += 1

        continue

    encoded = [
        char_to_num[c]
        for c in text
    ]

    # IMPORTANT
    # EfficientNet has low output timesteps

    if len(encoded) > 15:

        continue

    images.append(img)

    labels.append(encoded)

    label_lengths.append(
        len(encoded)
    )

print(
    "\nMissing Images:",
    missing
)

# =====================================
# PAD LABELS
# =====================================

labels = pad_sequences(
    labels,
    padding='post',
    value=0
)

# =====================================
# ARRAYS
# =====================================

X = np.array(
    images,
    dtype=np.float32
)

y = np.array(
    labels,
    dtype=np.int32
)

label_lengths = np.array(
    label_lengths
).reshape(-1,1)

print(
    "\nTotal Samples:",
    len(X)
)

print(
    "X shape:",
    X.shape
)

print(
    "y shape:",
    y.shape
)

# =====================================
# SAVE INDICES
# =====================================

indices = np.arange(
    len(X)
)

# =====================================
# TRAIN TEST SPLIT
# =====================================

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

    test_size=0.1,

    random_state=42
)

# =====================================
# SAVE TEST INDICES
# =====================================

np.save(
    "test_indices_efficientnet_bilstm.npy",
    test_idx
)

# =====================================
# INPUTS
# =====================================

input_img = layers.Input(
    shape=(64,512,3),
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

# =====================================
# EFFICIENTNET BACKBONE
# =====================================

base_model = EfficientNetB0(

    include_top=False,

    weights="imagenet",

    input_tensor=input_img
)

# =====================================
# FREEZE MOST LAYERS
# =====================================

for layer in base_model.layers[:-20]:

    layer.trainable = False

x = base_model.output

print(
    "\nEfficientNet Output Shape:",
    x.shape
)

# =====================================
# RESHAPE
# =====================================

_, h, w, c = x.shape

x = layers.Reshape(

    target_shape=(
        int(w),
        int(h * c)
    )

)(x)

# =====================================
# BiLSTM
# =====================================

x = layers.Bidirectional(

    layers.LSTM(
        256,
        return_sequences=True,
        dropout=0.3
    )

)(x)

x = layers.Bidirectional(

    layers.LSTM(
        128,
        return_sequences=True,
        dropout=0.3
    )

)(x)

# =====================================
# OUTPUT
# =====================================

y_pred = layers.Dense(

    vocab_size,

    activation="softmax",

    name="softmax"

)(x)

# =====================================
# OUTPUT TIMESTEPS
# =====================================

output_timesteps = int(
    y_pred.shape[1]
)

print(
    "\nOutput Timesteps:",
    output_timesteps
)

train_input_len = np.ones(
    (len(X_train),1)
) * output_timesteps

test_input_len = np.ones(
    (len(X_test),1)
) * output_timesteps

# =====================================
# CTC LOSS
# =====================================

loss_out = layers.Lambda(

    lambda args:
    tf.keras.backend.ctc_batch_cost(
        *args
    ),

    output_shape=(1,),
    name="ctc_loss"

)(
    [
        labels_input,
        y_pred,
        input_length,
        label_length
    ]
)

# =====================================
# TRAINING MODEL
# =====================================

model = models.Model(

    inputs=[
        input_img,
        labels_input,
        input_length,
        label_length
    ],

    outputs=loss_out
)

# =====================================
# PREDICTION MODEL
# =====================================

prediction_model = models.Model(
    inputs=input_img,
    outputs=y_pred
)

# =====================================
# COMPILE
# =====================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-4
    ),

    loss=lambda y_true, y_pred: y_pred
)

model.summary()

# =====================================
# DUMMY OUTPUTS
# =====================================

dummy_train = np.zeros(
    (len(X_train),1)
)

dummy_test = np.zeros(
    (len(X_test),1)
)

# =====================================
# CALLBACKS
# =====================================

checkpoint = ModelCheckpoint(

    "best_efficientnet_bilstm.keras",

    monitor="val_loss",

    save_best_only=True,

    verbose=1
)

earlystop = EarlyStopping(

    monitor="val_loss",

    patience=10,

    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=3,

    verbose=1,

    min_lr=1e-6
)

# =====================================
# TRAIN
# =====================================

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

    batch_size=4,

    epochs=40,

    callbacks=[
        checkpoint,
        earlystop,
        reduce_lr
    ]
)

print(
    "\nTraining Complete!"
)

# =====================================
# SAVE HISTORY
# =====================================

with open(
    "efficientnet_bilstm_history.pkl",
    "wb"
) as f:

    pickle.dump(
        history.history,
        f
    )

# =====================================
# SAVE TRAINING MODEL
# =====================================

model.save(
    "efficientnet_training_bilstm.keras"
)

# =====================================
# SAVE PREDICTION MODEL
# =====================================

prediction_model.save(
    "efficientnet_prediction_bilstm.keras"
)

print(
    "\nEfficientNet BiLSTM OCR Models Saved!"
)
