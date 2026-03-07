"""
test_preprocess.py
Quickly compares 4 preprocessing methods on your data
to find which gives best features before full training.
Run: python test_preprocess.py
"""
import os, cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50V2

FEATURE_DIR = "output/normalized"
EXCEL_PATH  = "METADATA.xlsx"
IMG_SIZE    = 224
BATCH_SIZE  = 32
EPOCHS      = 15   # quick test only
SEED        = 42
AUTO        = tf.data.AUTOTUNE

# ── Load labels ──
df = pd.read_excel(EXCEL_PATH, header=None, nrows=705).head(704)
df.columns = ["gender"]
df["folder"] = (df.index + 1).astype(str)
df["label"]  = df["gender"].astype(str).str.strip().str.upper().map({"M":0,"F":1})
df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)
disk = set(f for f in os.listdir(FEATURE_DIR)
           if os.path.isdir(os.path.join(FEATURE_DIR, f)))
df   = df[df["folder"].isin(disk)]
label_map = dict(zip(df["folder"], df["label"]))

# ── Split ──
folders = sorted(df["folder"].tolist(), key=lambda x: int(x) if x.isdigit() else x)
labels  = [label_map[f] for f in folders]
tr_f, va_f = train_test_split(folders, test_size=0.15,
                               random_state=SEED, stratify=labels)

# ── 4 preprocessing methods ──
def method1(img_gray):
    """Current: grayscale CLAHE clip=2.0"""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    img   = clahe.apply(img_gray)
    img   = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img   = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img.astype(np.float32) / 255.0

def method2(img_gray):
    """Paper: HSV CLAHE clip=10.0"""
    img     = cv2.resize(img_gray, (IMG_SIZE, IMG_SIZE))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    clahe   = cv2.createCLAHE(clipLimit=10.0, tileGridSize=(8,8))
    img_hsv[:,:,2] = clahe.apply(img_hsv[:,:,2])
    img_rgb = cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB)
    return img_rgb.astype(np.float32) / 255.0

def method3(img_gray):
    """Grayscale CLAHE clip=5.0 (middle ground)"""
    clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8,8))
    img   = clahe.apply(img_gray)
    img   = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img   = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img.astype(np.float32) / 255.0

def method4(img_gray):
    """HSV CLAHE clip=5.0"""
    img     = cv2.resize(img_gray, (IMG_SIZE, IMG_SIZE))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    clahe   = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8,8))
    img_hsv[:,:,2] = clahe.apply(img_hsv[:,:,2])
    img_rgb = cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB)
    return img_rgb.astype(np.float32) / 255.0

METHODS = {
    "M1: Gray CLAHE clip=2.0": method1,
    "M2: HSV  CLAHE clip=10.0": method2,
    "M3: Gray CLAHE clip=5.0": method3,
    "M4: HSV  CLAHE clip=5.0": method4,
}

def load_data(folder_list, method_fn):
    imgs, labs = [], []
    for folder in tqdm(folder_list, desc="  Loading", leave=False):
        fp = os.path.join(FEATURE_DIR, folder)
        for f in sorted(os.listdir(fp)):
            if not f.lower().endswith(".png"): continue
            img = cv2.imread(os.path.join(fp, f), cv2.IMREAD_GRAYSCALE)
            if img is None: continue
            imgs.append(method_fn(img))
            labs.append(label_map[folder])
    return np.array(imgs, dtype=np.float32), np.array(labs, dtype=np.int32)

def build_quick_model():
    backbone = ResNet50V2(include_top=False, weights="imagenet",
                          input_shape=(IMG_SIZE, IMG_SIZE, 3))
    backbone.trainable = False
    inp = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x   = backbone(inp, training=False)
    x   = layers.GlobalAveragePooling2D()(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dense(256, activation="relu")(x)
    x   = layers.Dropout(0.4)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return models.Model(inp, out)

results = {}

for name, fn in METHODS.items():
    print(f"\n{'='*55}")
    print(f"  Testing: {name}")
    print(f"{'='*55}")

    X_tr, y_tr = load_data(tr_f, fn)
    X_va, y_va = load_data(va_f, fn)

    cw  = compute_class_weight("balanced", classes=np.array([0,1]), y=y_tr)
    CW  = {0: float(cw[0]), 1: float(cw[1])}

    tr_ds = (tf.data.Dataset.from_tensor_slices((X_tr, y_tr))
             .shuffle(len(X_tr)).batch(BATCH_SIZE).prefetch(AUTO))
    va_ds = (tf.data.Dataset.from_tensor_slices((X_va, y_va))
             .batch(BATCH_SIZE).prefetch(AUTO))

    model = build_quick_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])

    hist = model.fit(tr_ds, validation_data=va_ds,
                     epochs=EPOCHS, class_weight=CW, verbose=0,
                     callbacks=[tf.keras.callbacks.EarlyStopping(
                         monitor="val_auc", patience=5,
                         restore_best_weights=True, mode="max")])

    proba = model.predict(va_ds, verbose=0).ravel()
    pred  = (proba > 0.5).astype(int)
    acc   = accuracy_score(y_va, pred) * 100
    auc   = roc_auc_score(y_va, proba) * 100
    results[name] = (acc, auc)
    print(f"  Accuracy: {acc:.2f}%   AUC: {auc:.2f}%")

print("\n" + "═"*55)
print("  PREPROCESSING COMPARISON RESULTS")
print("═"*55)
print(f"  {'Method':<28} {'Accuracy':>10} {'AUC':>10}")
print(f"  {'─'*50}")
best = max(results, key=lambda k: results[k][0])
for name, (acc, auc) in results.items():
    tag = "  ← BEST" if name == best else ""
    print(f"  {name:<28} {acc:>9.2f}% {auc:>9.2f}%{tag}")
print("═"*55)
print(f"\n  USE THIS METHOD IN iris_gender_train.py: {best}")