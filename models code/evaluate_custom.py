import numpy as np
import pandas as pd
import tensorflow as tf
import cv2
import os

from tensorflow.keras.models import load_model, Model
from tensorflow.keras import backend as K

from jiwer import cer, wer

# ENABLE LAMBDA DESERIALIZATION

tf.keras.config.enable_unsafe_deserialization()


# LOAD LABEL FILE

df = pd.read_excel(
    "cleaned_labels.xlsx"
)


# LOAD TEST INDICES

test_indices = np.load(
    "test_indices.npy"
)


# BUILD VOCAB


all_text = ""

for text in df['Label']:

    all_text += str(text)

vocab = sorted(set(all_text))


# CHARACTER MAPPING


char_to_num = {
    char: idx
    for idx, char in enumerate(vocab)
}

num_to_char = {
    idx: char
    for idx, char in enumerate(vocab)
}

print("\nVOCAB SIZE:", len(vocab))

# LOAD TRAINING MODEL

model = load_model(
    "best_crnn.keras",
    compile=False,
    safe_mode=False
)

print("\nTRAINING MODEL LOADED\n")


# CREATE PREDICTION MODEL

prediction_model = Model(
    inputs=model.input[0],
    outputs=model.get_layer(
        name="y_pred"
    ).output
)

print("\nPREDICTION MODEL CREATED\n")

prediction_model.summary()


# STORAGE VARIABLES

actual_texts = []

predicted_texts = []

exact_matches = 0


# LOOP THROUGH TEST SET

for idx in test_indices:

    image_name = df.iloc[idx]['Image Name']

    actual_text = str(
        df.iloc[idx]['Label']
    )

    # IMAGE PATH
    folder_name, file_name = image_name.split("_", 1)

    img_path = f"dataset/{folder_name}/{file_name}"

    
    # CHECK FILE EXISTS
  

    if not os.path.exists(img_path):

        print("\nMissing File:", img_path)

        continue


    # LOAD IMAGE
  

    img = cv2.imread(
        img_path,
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:

        print("\nCould not load:", img_path)

        continue


    # SAME PREPROCESSING AS TRAINING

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
        alpha=1.3,
        beta=-20
    )

    img = img.astype(np.float32) / 255.0


    # ADD CHANNEL DIMENSION


    img = np.expand_dims(
        img,
        axis=-1
    )

    # ADD BATCH DIMENSION

    img = np.expand_dims(
        img,
        axis=0
    )

    # PREDICT

    pred = prediction_model.predict(
        img,
        verbose=0
    )

    # CTC DECODE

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

    # CONVERT TOKENS TO TEXT

    for num in decoded[0]:

        # IGNORE BLANK TOKENS

        if num == -1:
            continue

        predicted_text += num_to_char.get(
            num,
            ""
        )

    # STORE RESULTS

    actual_texts.append(actual_text)

    predicted_texts.append(predicted_text)

    if predicted_text == actual_text:

        exact_matches += 1

    # PRINT SAMPLE OUTPUT

    print("\n===================================")

    print("ACTUAL    :", actual_text)

    print("PREDICTED :", predicted_text)

    print("===================================")

# FINAL METRICS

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

results_df = pd.DataFrame({

    "Actual Text": actual_texts,

    "Predicted Text": predicted_texts

})

results_df.to_csv(
    "ocr_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nResults saved to ocr_results.csv")


with open(
    "final_metrics.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write("FINAL RESULTS\n")
    f.write("====================\n")

    f.write(f"CER: {round(average_cer,4)}\n")
    f.write(f"WER: {round(average_wer,4)}\n")

    f.write(
        f"Character Accuracy: "
        f"{round(char_accuracy,2)} %\n"
    )

    f.write(
        f"Exact Match Accuracy: "
        f"{round(accuracy,2)} %\n"
    )

print("Metrics saved to final_metrics.txt")
