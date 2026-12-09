import argparse
import os
import glob
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(SCRIPT_DIR, "dataset")
MODEL_SAVE_PATH = os.path.join(SCRIPT_DIR, "dart_unet_model.keras")
FINE_TUNED_MODEL_SAVE_PATH = os.path.join(DATASET_DIR, "dart_unet_finetuned.keras")

BATCH_SIZE = 4
EPOCHS = 25
LEARNING_RATE = 5e-4
FINE_TUNE_LEARNING_RATE = 5e-5
IMG_SIZE = (512, 512)

# =====================================================================
# 1. Dice Loss + Binary Cross-Entropy (Prevents Zero-Output Collapse)
# =====================================================================
def dice_loss(y_true, y_pred):
    smooth = 1e-5
    # Flatten spatial dimensions
    y_true_f = tf.reshape(y_true, [-1, IMG_SIZE[0] * IMG_SIZE[1]])
    y_pred_f = tf.reshape(y_pred, [-1, IMG_SIZE[0] * IMG_SIZE[1]])

    intersection = tf.reduce_sum(y_true_f * y_pred_f, axis=-1)
    union = tf.reduce_sum(y_true_f, axis=-1) + tf.reduce_sum(y_pred_f, axis=-1)

    dice = (2.0 * intersection + smooth) / (union + smooth)
    return 1.0 - tf.reduce_mean(dice)

def bce_dice_loss(y_true, y_pred):
    # BCE with clip to avoid log(0)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
    bce = -tf.reduce_mean(3.0 * y_true * tf.math.log(y_pred) + (1.0 - y_true) * tf.math.log(1.0 - y_pred))
    dice = dice_loss(y_true, y_pred)
    return bce + 5.0 * dice

def dice_metric(y_true, y_pred):
    smooth = 1e-5
    y_pred_bin = tf.cast(y_pred > 0.3, tf.float32)
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred_bin, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)

# =====================================================================
# 2. U-Net Architecture with BatchNormalization
# =====================================================================
def conv_block(x, filters):
    x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return x

def build_unet(input_shape=(512, 512, 3)):
    inputs = keras.Input(shape=input_shape)

    # --- Encoder ---
    c1 = conv_block(inputs, 32)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = conv_block(p1, 64)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = conv_block(p2, 128)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    # --- Bottleneck ---
    b = conv_block(p3, 256)

    # --- Decoder (with Skip Connections) ---
    u3 = layers.UpSampling2D((2, 2))(b)
    m3 = layers.Concatenate()([u3, c3])
    d3 = conv_block(m3, 128)

    u2 = layers.UpSampling2D((2, 2))(d3)
    m2 = layers.Concatenate()([u2, c2])
    d2 = conv_block(m2, 64)

    u1 = layers.UpSampling2D((2, 2))(d2)
    m1 = layers.Concatenate()([u1, c1])
    d1 = conv_block(m1, 32)

    # Output Layer
    outputs = layers.Conv2D(1, (1, 1), padding="same", activation="sigmoid")(d1)

    model = keras.Model(inputs=inputs, outputs=outputs, name="Dart_UNet")
    return model

# =====================================================================
# 3. tf.data Pipeline
# =====================================================================
def load_sample(img_path, hmap_path):
    img = tf.io.read_file(img_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.convert_image_dtype(img, tf.float32)

    hmap = tf.io.read_file(hmap_path)
    hmap = tf.image.decode_png(hmap, channels=1)
    hmap = tf.image.convert_image_dtype(hmap, tf.float32)

    return img, hmap

def create_tf_dataset(split, batch_size=4, shuffle=True):
    images_dir = os.path.join(DATASET_DIR, split, "images")
    heatmaps_dir = os.path.join(DATASET_DIR, split, "heatmaps")

    img_paths = sorted(glob.glob(os.path.join(images_dir, "*.jpg")))
    hmap_paths = sorted(glob.glob(os.path.join(heatmaps_dir, "*.png")))

    if len(img_paths) == 0:
        raise FileNotFoundError(f"Brak probek w {images_dir}!")

    dataset = tf.data.Dataset.from_tensor_slices((img_paths, hmap_paths))
    dataset = dataset.map(load_sample, num_parallel_calls=tf.data.AUTOTUNE)

    if shuffle:
        dataset = dataset.shuffle(buffer_size=min(len(img_paths), 500))

    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset, len(img_paths)

# =====================================================================
# 4. Main Training
# =====================================================================
def main(*, fine_tune=False):
    print("=" * 65)
    print("    DART-AGNAN - TRENING U-NET (DICE LOSS + BATCHNORM)")
    print("=" * 65)

    train_path = os.path.join(DATASET_DIR, "train")
    if not os.path.exists(train_path):
        print(f"[-] Brak folderu '{train_path}'!")
        return

    train_ds, n_train = create_tf_dataset("train", batch_size=BATCH_SIZE, shuffle=True)
    val_ds, n_val = create_tf_dataset("val", batch_size=BATCH_SIZE, shuffle=False)

    print(f" Wczytano zbior: {n_train} probek Train, {n_val} probek Val")
    print(f" Batch size:     {BATCH_SIZE}")
    print(f" Epoki:          {EPOCHS}")
    print(f" Funkcja straty: Dice Loss + Weighted BCE (Wymusza szukanie grotow!)")
    print("=" * 65)

    if fine_tune:
        model = keras.models.load_model(MODEL_SAVE_PATH, compile=False)
        save_path = FINE_TUNED_MODEL_SAVE_PATH
        learning_rate = FINE_TUNE_LEARNING_RATE
    else:
        model = build_unet(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
        save_path = MODEL_SAVE_PATH
        learning_rate = LEARNING_RATE

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=bce_dice_loss,
        metrics=[dice_metric]
    )

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            save_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1
        )
    ]

    print("\n[+] Rozpoczynanie treningu...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    print(f"\n[SUKCES] Trening zakonczony! Najlepszy model zapisany w: {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trenuj model lokalizujacy groty lotek.")
    parser.add_argument(
        "--fine-tune",
        action="store_true",
        help="Doucz aktualny model i zapisz wynik w osobnym pliku w katalogu dataset.",
    )
    main(fine_tune=parser.parse_args().fine_tune)
