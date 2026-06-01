import numpy as np
import pandas as pd
import tensorflow as tf
import cv2
import os

from tensorflow.keras.models import load_model
from tensorflow.keras import backend as K

from jiwer import cer, wer

# =====================================
# ENABLE LAMBDA DESERIALIZATION
# =====================================

tf.keras.config.enable_unsafe_deserialization()

# =====================================
# LOAD LABEL FILE
# =====================================

df = pd.read_excel(
    "cleaned_labels.xlsx"
)

# =====================================
# LOAD TEST INDICES
# =====================================

test_indices = np.load(
    "test_indices_efficientnet_bilstm.npy"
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

# SAME AS TRAINING

char_to_num = {
    char: idx + 1
    for idx, char in enumerate(vocab)
}

num_to_char = {
    idx + 1: char
    for idx, char in enumerate(vocab)
}

# =====================================
# LOAD PREDICTION MODEL
# =====================================

prediction_model = load_model(

    "efficientnet_prediction_bilstm.keras",

    compile=False,

    safe_mode=False
)

print(
    "\nMODEL LOADED SUCCESSFULLY\n"
)

prediction_model.summary()

# =====================================
# STORAGE VARIABLES
# =====================================

actual_texts = []

predicted_texts = []

exact_matches = 0

# =====================================
# PREPROCESS FUNCTION
# =====================================

def preprocess_image(img_path):

    img = cv2.imread(
        img_path,
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:
        return None

    # =====================================
    # SAME PREPROCESSING AS TRAINING
    # =====================================

    img = cv2.resize(
        img,
        (512, 64)
    )

    img = cv2.GaussianBlur(
        img,
        (3, 3),
        0
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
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

    # =====================================
    # GRAYSCALE -> RGB
    # =====================================

    img = np.stack(
        [img, img, img],
        axis=-1
    )

    # =====================================
    # ADD BATCH DIMENSION
    # =====================================

    img = np.expand_dims(
        img,
        axis=0
    )

    return img

# =====================================
# EVALUATION LOOP
# =====================================

for idx in test_indices:

    image_name = df.iloc[idx]['Image Name']

    actual_text = str(
        df.iloc[idx]['Label']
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

    # =====================================
    # CHECK IMAGE EXISTS
    # =====================================

    if not os.path.exists(img_path):

        print(
            "\nMissing:",
            img_path
        )

        continue

    img = preprocess_image(img_path)

    if img is None:

        continue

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

        # IGNORE BLANKS

        if num == -1:

            continue

        predicted_text += num_to_char.get(
            num,
            ""
        )

    # =====================================
    # STORE RESULTS
    # =====================================

    actual_texts.append(
        actual_text
    )

    predicted_texts.append(
        predicted_text
    )

    if predicted_text == actual_text:

        exact_matches += 1

    # =====================================
    # PRINT RESULTS
    # =====================================

    print("\n===================================")

    print(
        "ACTUAL    :",
        actual_text
    )

    print(
        "PREDICTED :",
        predicted_text
    )

    print("===================================")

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

print("\n===================================")

print("FINAL RESULTS")

print("===================================")

print(
    "CER:",
    round(average_cer, 4)
)

print(
    "WER:",
    round(average_wer, 4)
)

print(
    "Character Accuracy:",
    round(char_accuracy, 2),
    "%"
)

print(
    "Exact Match Accuracy:",
    round(accuracy, 2),
    "%"
)

print("===================================")
