import numpy as np
import pandas as pd
import tensorflow as tf
import cv2
import os
import unicodedata
import sys

sys.stdout.reconfigure(
    encoding='utf-8'
)

from tensorflow.keras.models import load_model
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K

from jiwer import cer, wer

# =====================================
# LOAD LABELS
# =====================================

df = pd.read_excel(
    "cleaned_labels.xlsx"
)

# =====================================
# NORMALIZE LABELS
# =====================================

df['Label'] = df['Label'].apply(
    lambda x:
    unicodedata.normalize(
        "NFC",
        str(x)
    )
)

# =====================================
# LOAD TEST INDICES
# =====================================

test_indices = np.load(
    "test_indices_augmented_bilstm.npy"
)

# =====================================
# BUILD VOCAB
# =====================================

all_text = ""

for text in df['Label']:

    all_text += text

vocab = sorted(set(all_text))

char_to_num = {
    char: idx + 1
    for idx, char in enumerate(vocab)
}

num_to_char = {
    idx + 1: char
    for idx, char in enumerate(vocab)
}

# =====================================
# LOAD MODEL
# =====================================

prediction_model = load_model(
    "prediction_model_augmented_bilstm.keras",
    compile=False
)

prediction_model.summary()

# =====================================
# STORAGE
# =====================================

actual_texts = []

predicted_texts = []

exact_matches = 0

# =====================================
# IMAGE SETTINGS
# =====================================

MAX_WIDTH = 512

IMG_HEIGHT = 64

# =====================================
# LOOP THROUGH TEST SET
# =====================================

for idx in test_indices:

    image_name = df.iloc[idx]['Image Name']

    actual_text = str(
        df.iloc[idx]['Label']
    )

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

    # =====================================
    # PRESERVE ASPECT RATIO
    # =====================================

    h, w = img.shape

    new_h = IMG_HEIGHT

    new_w = int(
        w * (IMG_HEIGHT / h)
    )

    if new_w > MAX_WIDTH:

        new_w = MAX_WIDTH

    img = cv2.resize(
        img,
        (new_w, new_h)
    )

    # =====================================
    # PAD IMAGE
    # =====================================

    canvas = np.ones(
        (IMG_HEIGHT, MAX_WIDTH),
        dtype=np.uint8
    ) * 255

    canvas[:, :new_w] = img

    img = canvas

    # =====================================
    # PREPROCESSING
    # =====================================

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

    # =====================================
    # NORMALIZE
    # =====================================

    img = img.astype(
        np.float32
    ) / 255.0

    img = np.expand_dims(
        img,
        axis=-1
    )

    img = np.expand_dims(
        img,
        axis=0
    )

    # =====================================
    # PREDICT
    # =====================================

    pred = prediction_model.predict(

        img,

        verbose=0
    )

    # =====================================
    # CTC DECODE
    # =====================================

    input_len = np.ones(
        pred.shape[0]
    ) * pred.shape[1]

    decoded = K.ctc_decode(

        pred,

        input_length=input_len,

        greedy=True

    )[0][0]

    decoded = decoded.numpy()

    predicted_text = ""

    for num in decoded[0]:

        if num == -1:
            continue

        predicted_text += num_to_char.get(
            num,
            ""
        )

    actual_texts.append(
        actual_text
    )

    predicted_texts.append(
        predicted_text
    )

    if predicted_text == actual_text:

        exact_matches += 1

    print("\n====================")

    print("ACTUAL    :", actual_text)

    print("PREDICTED :", predicted_text)

    print("====================")

# =====================================
# METRICS
# =====================================

average_cer = cer(

    actual_texts,

    predicted_texts
)

average_wer = wer(

    actual_texts,

    predicted_texts
)

accuracy = (

    exact_matches /

    len(actual_texts)

) * 100

char_accuracy = (

    1 - average_cer

) * 100

# =====================================
# FINAL RESULTS
# =====================================

print("\n====================")

print("FINAL RESULTS")

print("====================")

print(
    "CER:",
    round(average_cer,4)
)

print(
    "WER:",
    round(average_wer,4)
)

print(
    "Character Accuracy:",
    round(char_accuracy,2),
    "%"
)

print(
    "Exact Match Accuracy:",
    round(accuracy,2),
    "%"
)