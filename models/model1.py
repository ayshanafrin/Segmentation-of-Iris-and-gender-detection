# ============================================================
# IRIS SEGMENTATION – FULL PIPELINE (UBUNTU + RTX 4090)
# ============================================================

import os
import cv2
import random
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tqdm import tqdm
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models, callbacks

# ============================================================
# GPU CONFIG (MANDATORY FOR RTX 4090)
# ============================================================
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("✅ GPU detected and memory growth enabled")
else:
    print("❌ GPU NOT detected – CUDA issue")

# ============================================================
# SEED & PARAMETERS
# ============================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

IMG_SIZE   = 128
BATCH_SIZE = 32
EPOCHS     = 15

# ============================================================
# PATHS (CHANGE ONLY IF NEEDED)
# ============================================================
ORIGINAL_PATH = "/home/labadmin/Rahilafiroz/Aysha/iris/IrisImage"
MASK_PATH     = "/home/labadmin/Rahilafiroz/Aysha/iris/P1_Mask/P1_mask"
MODEL_OUT     = "/home/labadmin/Rahilafiroz/Aysha/iris/iris_unet_model1.h5"

# ============================================================
# DATASET STRUCTURE CHECK
# ============================================================
def show_dataset_structure(img_root, mask_root):
    folders = sorted(os.listdir(img_root), key=lambda x: int(x))
    print("\n📁 DATASET STRUCTURE")
    print("Subjects found:", len(folders))
    sample = folders[0]

    img_files  = os.listdir(os.path.join(img_root, sample))
    mask_files = os.listdir(os.path.join(mask_root, sample))

    print(f"Sample subject: {sample}")
    print("Image files:", img_files[:5])
    print("Mask files :", mask_files[:5])

show_dataset_structure(ORIGINAL_PATH, MASK_PATH)

# ============================================================
# PREPROCESSING (CLAHE)
# ============================================================
def preprocess_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(2.0, (8,8))
    enhanced = clahe.apply(gray)
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    return enhanced / 255.0

# ============================================================
# IMAGE–MASK LOADER WITH STATUS BAR + REPORT
# ============================================================
def collect_pairs(original_root, mask_root, img_size):
    images, masks = [], []
    skipped = []

    folders = sorted(os.listdir(original_root), key=lambda x: int(x))
    print(f"\n📂 Loading {len(folders)} subject folders")

    for folder in tqdm(folders, desc="📦 Loading dataset"):
        img_folder  = os.path.join(original_root, folder)
        mask_folder = os.path.join(mask_root, folder)

        if not os.path.isdir(img_folder) or not os.path.isdir(mask_folder):
            skipped.append((folder, "-", "folder missing"))
            continue

        for fname in os.listdir(img_folder):
            base, _ = os.path.splitext(fname)
            img_path = os.path.join(img_folder, fname)

            mask_path = None
            for ext in [".png", ".jpg", ".jpeg"]:
                p = os.path.join(mask_folder, base + ext)
                if os.path.exists(p):
                    mask_path = p
                    break

            if mask_path is None:
                skipped.append((folder, fname, "mask not found"))
                continue

            img  = cv2.imread(img_path)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            if img is None or mask is None:
                skipped.append((folder, fname, "corrupted file"))
                continue

            img = cv2.resize(img, (img_size, img_size))
            img = preprocess_image(img)

            mask = cv2.resize(mask, (img_size, img_size),
                              interpolation=cv2.INTER_NEAREST)
            mask = (mask > 127).astype(np.float32)[..., None]

            images.append(img)
            masks.append(mask)

    print("\n✅ DATA LOADING SUMMARY")
    print("Loaded image-mask pairs:", len(images))
    print("Skipped files:", len(skipped))

    return np.array(images), np.array(masks), skipped

X, y, skipped_files = collect_pairs(ORIGINAL_PATH, MASK_PATH, IMG_SIZE)

print("Images shape:", X.shape)
print("Masks  shape:", y.shape)

# ============================================================
# VISUAL CHECK (IMAGE / MASK / OVERLAY)
# ============================================================
def show_samples(X, y, n=5):
    idxs = np.random.choice(len(X), n, replace=False)

    for i in idxs:
        plt.figure(figsize=(10,3))

        plt.subplot(1,3,1)
        plt.imshow(X[i])
        plt.title("Image")
        plt.axis("off")

        plt.subplot(1,3,2)
        plt.imshow(y[i].squeeze(), cmap="gray")
        plt.title("Mask")
        plt.axis("off")

        plt.subplot(1,3,3)
        plt.imshow(X[i])
        plt.imshow(y[i].squeeze(), cmap="jet", alpha=0.5)
        plt.title("Overlay")
        plt.axis("off")

        plt.show()

print("\n🔍 Visual sanity check")
show_samples(X, y)

# ============================================================
# TRAIN / VAL / TEST SPLIT
# ============================================================
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=SEED)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=2/3, random_state=SEED)

print("\n📊 DATA SPLIT")
print("Train:", len(X_train))
print("Val  :", len(X_val))
print("Test :", len(X_test))

# ============================================================
# TF.DATA PIPELINE
# ============================================================
train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)) \
    .shuffle(512) \
    .batch(BATCH_SIZE) \
    .prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)) \
    .batch(BATCH_SIZE)

test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test)) \
    .batch(BATCH_SIZE)

print("\n⚙️ Dataset pipeline ready")
print("Train batches per epoch:", len(train_ds))

# ============================================================
# METRICS
# ============================================================
def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true = tf.reshape(y_true, [-1])
    y_pred = tf.reshape(y_pred, [-1])
    inter = tf.reduce_sum(y_true * y_pred)
    return (2*inter + smooth) / (
        tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth)

def iou_coef(y_true, y_pred, smooth=1e-6):
    y_true = tf.reshape(y_true, [-1])
    y_pred = tf.reshape(y_pred, [-1])
    inter = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - inter
    return (inter + smooth) / (union + smooth)

# ============================================================
# U-NET MODEL
# ============================================================
def conv_block(x, f):
    x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    return x

def build_unet():
    inp = layers.Input((IMG_SIZE, IMG_SIZE, 3))

    c1 = conv_block(inp, 64);  p1 = layers.MaxPool2D()(c1)
    c2 = conv_block(p1, 128); p2 = layers.MaxPool2D()(c2)
    c3 = conv_block(p2, 256); p3 = layers.MaxPool2D()(c3)
    c4 = conv_block(p3, 512); p4 = layers.MaxPool2D()(c4)

    bn = conv_block(p4, 1024)

    d1 = layers.Conv2DTranspose(512, 2, 2, "same")(bn)
    d1 = conv_block(layers.Concatenate()([d1, c4]), 512)

    d2 = layers.Conv2DTranspose(256, 2, 2, "same")(d1)
    d2 = conv_block(layers.Concatenate()([d2, c3]), 256)

    d3 = layers.Conv2DTranspose(128, 2, 2, "same")(d2)
    d3 = conv_block(layers.Concatenate()([d3, c2]), 128)

    d4 = layers.Conv2DTranspose(64, 2, 2, "same")(d3)
    d4 = conv_block(layers.Concatenate()([d4, c1]), 64)

    out = layers.Conv2D(1, 1, activation="sigmoid")(d4)
    return models.Model(inp, out)

model = build_unet()
model.summary()

# ============================================================
# TRAINING
# ============================================================
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="binary_crossentropy",
    metrics=[dice_coef, iou_coef, "accuracy"]
)

print("\n🚀 TRAINING STARTED")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[
        callbacks.ModelCheckpoint(MODEL_OUT, save_best_only=True),
        callbacks.EarlyStopping(patience=7, restore_best_weights=True)
    ]
)

# ============================================================
# TRAINING CURVES
# ============================================================
plt.figure(figsize=(15,4))

plt.subplot(1,3,1)
plt.plot(history.history["dice_coef"])
plt.plot(history.history["val_dice_coef"])
plt.title("Dice")

plt.subplot(1,3,2)
plt.plot(history.history["iou_coef"])
plt.plot(history.history["val_iou_coef"])
plt.title("IoU")

plt.subplot(1,3,3)
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("Accuracy")

plt.show()

# ============================================================
# FINAL EVALUATION
# ============================================================
loss, dice, iou, acc = model.evaluate(test_ds, verbose=0)
print("\n🏁 FINAL TEST PERFORMANCE")
print("Dice:", dice)
print("IoU :", iou)
print("Acc :", acc)