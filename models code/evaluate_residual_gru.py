import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import os

from jiwer import wer
from rapidfuzz.distance import Levenshtein

from tensorflow.keras import backend as K
from tensorflow.keras import layers

IMG_WIDTH = 256
IMG_HEIGHT = 32

MODEL_PATH = "best_residual_gru.keras"

df = pd.read_excel("labels.xlsx")

all_text = ""

for t in df["Label"]:
    all_text += str(t)

characters = sorted(list(set(all_text)))

char_to_num = layers.StringLookup(
    vocabulary=characters,
    mask_token=None
)

num_to_char = layers.StringLookup(
    vocabulary=char_to_num.get_vocabulary(),
    mask_token=None,
    invert=True
)

prediction_model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

def get_image_path(folder_name, file_name):

    possible_paths = [

        f"dataset/{folder_name}/{file_name}.png",
        f"dataset/{folder_name}/{file_name}.PNG",

        f"dataset/{folder_name}/{file_name}.jpg",
        f"dataset/{folder_name}/{file_name}.JPG"
    ]

    for p in possible_paths:

        if os.path.exists(p):
            return p

    return None

def preprocess_image(img_path):

    img = cv2.imread(
        img_path,
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:
        return None

    img = cv2.GaussianBlur(
        img,
        (3,3),
        0
    )

    img = cv2.adaptiveThreshold(
        img,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    img = cv2.resize(
        img,
        (IMG_WIDTH, IMG_HEIGHT)
    )

    img = img.astype(np.float32) / 255.0

    img = np.expand_dims(
        img,
        axis=-1
    )

    return img

def decode_prediction(pred):

    input_len = np.ones(pred.shape[0]) * pred.shape[1]

    decoded = K.ctc_decode(
        pred,
        input_length=input_len,
        greedy=False,
        beam_width=5
    )[0][0]

    decoded = decoded.numpy()

    results = []

    for res in decoded:

        text = ""

        prev = -1

        for num in res:

            if num == -1:
                continue

            if num == prev:
                continue

            prev = num

            try:

                char = num_to_char(num).numpy().decode("utf-8")

                if "[UNK]" not in char:
                    text += char

            except:
                pass

        results.append(text)

    return results

all_actual = []
all_predicted = []

correct = 0
total = 0

char_match = 0
char_total = 0

print("\n===================================")
print("STARTING EVALUATION")
print("===================================")

for i in range(len(df)):

    try:

        image_name = str(df.iloc[i]["Image Name"])
        actual = str(df.iloc[i]["Label"])

        name_without_ext = image_name.split(".")[0]

        folder_name, file_name = name_without_ext.split("_",1)

        img_path = get_image_path(
            folder_name,
            file_name
        )

        if img_path is None:
            continue

        img = preprocess_image(img_path)

        if img is None:
            continue

        img = np.expand_dims(
            img,
            axis=0
        )

        pred = prediction_model.predict(
            img,
            verbose=0
        )

        pred_text = decode_prediction(pred)[0]

        all_actual.append(actual)
        all_predicted.append(pred_text)

        if actual == pred_text:
            correct += 1

        total += 1

        matches = 0

        for a,b in zip(actual,pred_text):

            if a == b:
                matches += 1

        char_match += matches
        char_total += len(actual)

        if i < 20:

            print("\n===================================")

            print("IMAGE     :", image_name)
            print("ACTUAL    :", actual)
            print("PREDICTED :", pred_text)

            print("===================================")

    except:
        continue

cer_total = 0
char_total_cer = 0

for a,p in zip(all_actual, all_predicted):

    cer_total += Levenshtein.distance(a,p)

    char_total_cer += len(a)

cer = cer_total / char_total_cer

word_error = wer(
    all_actual,
    all_predicted
)

char_accuracy = (
    char_match / char_total
) * 100

exact_accuracy = (
    correct / total
) * 100

print("\n===================================")
print("FINAL RESULTS")
print("===================================")

print("CER:", round(cer,4))

print("WER:", round(word_error,4))

print(
    "Character Accuracy:",
    round(char_accuracy,2),
    "%"
)

print(
    "Exact Match Accuracy:",
    round(exact_accuracy,2),
    "%"
)

print("===================================")