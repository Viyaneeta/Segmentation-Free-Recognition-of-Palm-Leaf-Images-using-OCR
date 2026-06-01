import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split

from tensorflow.keras import layers
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    ReduceLROnPlateau,
    EarlyStopping
)

from tensorflow.keras import backend as K

IMG_WIDTH = 256
IMG_HEIGHT = 32

BATCH_SIZE = 2
EPOCHS = 60

LEARNING_RATE = 0.0001

MODEL_SAVE_PATH = "best_residual_crnn.keras"

df = pd.read_excel("labels.xlsx")

print("\nTOTAL LABELS :", len(df))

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

VOCAB_SIZE = len(characters)

print("VOCAB SIZE :", VOCAB_SIZE)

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

def augment_image(img):

    if np.random.rand() < 0.3:

        angle = np.random.uniform(-1.5, 1.5)

        h, w = img.shape

        M = cv2.getRotationMatrix2D(
            (w//2, h//2),
            angle,
            1
        )

        img = cv2.warpAffine(
            img,
            M,
            (w,h)
        )

    if np.random.rand() < 0.3:

        brightness = np.random.uniform(0.9, 1.1)

        img = np.clip(
            img * brightness,
            0,
            255
        ).astype(np.uint8)

    return img

def preprocess_image(img_path, augment=False):

    img = cv2.imread(
        img_path,
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:
        return None

    if augment:
        img = augment_image(img)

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

images = []
labels = []
label_lengths = []

loaded = 0

for i in range(len(df)):

    try:

        image_name = str(df.iloc[i]["Image Name"])
        label = str(df.iloc[i]["Label"])

        name_without_ext = image_name.split(".")[0]

        folder_name, file_name = name_without_ext.split("_",1)

        img_path = get_image_path(
            folder_name,
            file_name
        )

        if img_path is None:
            continue

        img = preprocess_image(
            img_path,
            augment=True
        )

        if img is None:
            continue

        encoded_label = char_to_num(
            tf.strings.unicode_split(
                label,
                input_encoding="UTF-8"
            )
        ).numpy()

        images.append(img)
        labels.append(encoded_label)
        label_lengths.append(len(encoded_label))

        loaded += 1

    except:
        continue

print("\nLOADED IMAGES :", loaded)

labels = pad_sequences(
    labels,
    padding="post"
)

X = np.array(images)
y = np.array(labels)

label_lengths = np.array(
    label_lengths
).reshape(-1,1)

(
    X_train,
    X_test,
    y_train,
    y_test,
    train_label_len,
    test_label_len
) = train_test_split(
    X,
    y,
    label_lengths,
    test_size=0.2,
    random_state=42
)

def residual_block(x, filters):

    shortcut = x

    x = layers.Conv2D(
        filters,
        (3,3),
        padding="same",
        activation="relu"
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.Conv2D(
        filters,
        (3,3),
        padding="same"
    )(x)

    x = layers.BatchNormalization()(x)

    if shortcut.shape[-1] != filters:

        shortcut = layers.Conv2D(
            filters,
            (1,1),
            padding="same"
        )(shortcut)

    x = layers.Add()([x, shortcut])

    x = layers.Activation("relu")(x)

    return x

input_img = layers.Input(
    shape=(IMG_HEIGHT, IMG_WIDTH, 1),
    name="image"
)

x = layers.Conv2D(
    32,
    (3,3),
    padding="same",
    activation="relu"
)(input_img)

x = layers.MaxPooling2D((2,2))(x)

x = residual_block(x, 64)

x = layers.MaxPooling2D((2,2))(x)

new_shape = (
    int(x.shape[2]),
    int(x.shape[1] * x.shape[3])
)

x = layers.Reshape(
    target_shape=new_shape
)(x)

x = layers.Bidirectional(
    layers.LSTM(
        128,
        return_sequences=True,
        dropout=0.2
    )
)(x)

x = layers.Dropout(0.2)(x)

output = layers.Dense(
    VOCAB_SIZE + 1,
    activation="softmax"
)(x)

prediction_model = Model(
    input_img,
    output
)

labels_input = layers.Input(
    name="label",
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

ctc_loss = layers.Lambda(
    lambda x: K.ctc_batch_cost(*x),
    output_shape=(1,),
    name="ctc"
)([
    labels_input,
    output,
    input_length,
    label_length
])

model = Model(
    inputs=[
        input_img,
        labels_input,
        input_length,
        label_length
    ],
    outputs=ctc_loss
)

TIME_STEPS = prediction_model.output_shape[1]

train_input_len = np.ones(
    (len(X_train),1)
) * TIME_STEPS

test_input_len = np.ones(
    (len(X_test),1)
) * TIME_STEPS

print("\nTIME STEPS :", TIME_STEPS)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        LEARNING_RATE
    ),
    loss=lambda y_true, y_pred: y_pred
)

checkpoint = ModelCheckpoint(
    MODEL_SAVE_PATH,
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=4,
    verbose=1,
    min_lr=1e-6
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

dummy_train = np.zeros(len(X_train))
dummy_test = np.zeros(len(X_test))

model.fit(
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
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    callbacks=[
        checkpoint,
        reduce_lr,
        early_stop
    ]
)

prediction_model.save(
    MODEL_SAVE_PATH
)

print("\nMODEL SAVED")