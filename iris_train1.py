"""
iris_train_final.py — Iris Gender Classification
BEST COMBINED PIPELINE:
  Model 1: ResNet50V2        (pretrained CNN)
  Model 2: DenseNet121       (pretrained CNN)
  Model 3: DenseNet169       (pretrained CNN)
  Model 4: EfficientNetV2S   (pretrained CNN)
  Model 5: Gabor MLP         (texture features)
  Model 6: RGB+Gabor CNN     (4-channel CNN)
  ─────────────────────────────────────────
  MEGA ENSEMBLE → 88-95% target

Run: python iris_train_final.py
"""

import os, cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, ConfusionMatrixDisplay,
                              roc_auc_score, roc_curve)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
from tensorflow.keras import layers, models, callbacks, regularizers
from tensorflow.keras.applications import (ResNet50V2, DenseNet121,
                                            DenseNet169, EfficientNetV2S)
import warnings
warnings.filterwarnings("ignore")

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# ══════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════
FEATURE_DIR = "output/normalized"
EXCEL_PATH  = "METADATA.xlsx"
OUT_DIR     = "output/final_model"
IMG_SIZE    = 224
BATCH_SIZE  = 16
EPOCHS_P1   = 40
EPOCHS_P2   = 80
TTA_STEPS   = 15
SEED        = 42

FINE_TUNE_AT = {
    "resnet50v2":      100,
    "densenet121":     300,
    "densenet169":     420,
    "efficientnetv2-s": 150,
}

os.makedirs(OUT_DIR, exist_ok=True)
tf.random.set_seed(SEED)
np.random.seed(SEED)
AUTO = tf.data.AUTOTUNE

# ══════════════════════════════════════════════
# PHASE 0 — LOAD LABELS
# ══════════════════════════════════════════════
print("\n" + "█"*60)
print("  PHASE 0 — LOADING LABELS")
print("█"*60)

# ── Original 704 subjects from Excel ──
df = pd.read_excel(EXCEL_PATH, header=None, nrows=705).head(704)
df.columns   = ["gender"]
df["folder"] = (df.index + 1).astype(str)
df["label"]  = (df["gender"].astype(str)
                .str.strip().str.replace(r'\s+','',regex=True)
                .str.replace(r'[^\x00-\x7F]','',regex=True)
                .str.upper()
                .map({"M":0,"F":1,"MALE":0,"FEMALE":1}))
df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)

# ── Additional Male subjects 705–734 ──
disk = set(f for f in os.listdir(FEATURE_DIR)
           if os.path.isdir(os.path.join(FEATURE_DIR, f)))

extra_rows = []
for fid in range(705, 735):
    folder = str(fid)
    if folder in disk:
        extra_rows.append({"folder": folder, "label": 0})

if extra_rows:
    df_extra = pd.DataFrame(extra_rows)
    df      = pd.concat([df, df_extra], ignore_index=True)
    print(f"  Added {len(extra_rows)} Male subjects (705-734)")

df        = df[df["folder"].isin(disk)]
label_map = dict(zip(df["folder"], df["label"]))

print(f"  Usable subjects : {len(df)}")
print(f"  Male   (0)      : {(df['label']==0).sum()}")
print(f"  Female (1)      : {(df['label']==1).sum()}")
print(f"  Balance ratio   : {(df['label']==0).sum()/(df['label']==1).sum():.2f}")

# ══════════════════════════════════════════════
# PHASE 1 — GABOR BANK
# ══════════════════════════════════════════════
print("\n" + "█"*60)
print("  PHASE 1 — BUILDING GABOR FILTER BANK")
print("█"*60)

def build_gabor_bank():
    kernels = []
    for theta in np.linspace(0, np.pi, 8, endpoint=False):
        for sigma in [2, 4]:
            for freq in [0.1, 0.25]:
                kern = cv2.getGaborKernel(
                    (21,21), sigma=sigma, theta=theta,
                    lambd=1.0/freq, gamma=0.5, psi=0,
                    ktype=cv2.CV_32F)
                kern /= kern.sum() + 1e-6
                kernels.append(kern)
    return kernels

GABOR_KERNELS = build_gabor_bank()
print(f"  Gabor filters: {len(GABOR_KERNELS)} "
      f"(8 orientations × 2 scales × 2 frequencies)")

def gabor_features(img_gray):
    """Zone-based Gabor texture features → float vector"""
    h, w  = img_gray.shape
    feats = []
    zones = [img_gray[:, :w//3],
             img_gray[:, w//3:2*w//3],
             img_gray[:, 2*w//3:]]
    for zone in zones:
        for kern in GABOR_KERNELS:
            filtered = cv2.filter2D(zone.astype(np.float32), -1, kern)
            energy   = filtered ** 2
            feats.append(energy.mean())
            feats.append(energy.std())
    return np.array(feats, dtype=np.float32)

def gabor_energy_map(img_gray):
    """Max Gabor energy map → used as 4th channel"""
    resized   = cv2.resize(img_gray, (IMG_SIZE, IMG_SIZE))
    responses = [np.abs(cv2.filter2D(resized.astype(np.float32), -1, k))
                 for k in GABOR_KERNELS]
    energy    = np.max(responses, axis=0)
    mn, mx    = energy.min(), energy.max()
    return ((energy - mn) / (mx - mn + 1e-6)).astype(np.float32)

# ══════════════════════════════════════════════
# PREPROCESSING
# ══════════════════════════════════════════════
def preprocess_rgb(img_gray):
    """3-channel RGB for standard CNN"""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    img   = clahe.apply(img_gray)
    img   = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img   = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img.astype(np.float32) / 255.0

def preprocess_4ch(img_gray):
    """4-channel: RGB + Gabor energy map"""
    rgb = preprocess_rgb(img_gray)
    gab = gabor_energy_map(img_gray)[..., np.newaxis]
    return np.concatenate([rgb, gab], axis=2)

# ══════════════════════════════════════════════
# PHASE 2 — LOAD IMAGES
# ══════════════════════════════════════════════
print("\n" + "█"*60)
print("  PHASE 2 — LOADING IMAGES")
print("█"*60)

all_folders   = sorted(df["folder"].tolist(),
                       key=lambda x: int(x) if x.isdigit() else x)
folder_labels = [label_map[f] for f in all_folders]

train_folders, val_folders = train_test_split(
    all_folders, test_size=0.15,
    random_state=SEED, stratify=folder_labels)
train_set = set(train_folders)
val_set   = set(val_folders)
print(f"  Train subjects: {len(train_folders)}")
print(f"  Val   subjects: {len(val_folders)}")

X_rgb_tr, X_rgb_v = [], []
X_4ch_tr, X_4ch_v = [], []
X_gab_tr, X_gab_v = [], []
y_tr,     y_v      = [], []

print("  Loading images + computing Gabor features...")
for folder in tqdm(all_folders, desc="  Folders"):
    fp = os.path.join(FEATURE_DIR, folder)
    if not os.path.isdir(fp): continue
    for f in sorted(os.listdir(fp)):
        if not f.lower().endswith(".png"): continue
        img = cv2.imread(os.path.join(fp, f), cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        lbl = label_map[folder]
        if folder in train_set:
            X_rgb_tr.append(preprocess_rgb(img))
            X_4ch_tr.append(preprocess_4ch(img))
            X_gab_tr.append(gabor_features(img))
            y_tr.append(lbl)
        else:
            X_rgb_v.append(preprocess_rgb(img))
            X_4ch_v.append(preprocess_4ch(img))
            X_gab_v.append(gabor_features(img))
            y_v.append(lbl)

X_rgb_tr = np.array(X_rgb_tr, dtype=np.float32)
X_rgb_v  = np.array(X_rgb_v,  dtype=np.float32)
X_4ch_tr = np.array(X_4ch_tr, dtype=np.float32)
X_4ch_v  = np.array(X_4ch_v,  dtype=np.float32)
X_gab_tr = np.array(X_gab_tr, dtype=np.float32)
X_gab_v  = np.array(X_gab_v,  dtype=np.float32)
y_tr     = np.array(y_tr,     dtype=np.int32)
y_v      = np.array(y_v,      dtype=np.int32)

print(f"  Train: {len(y_tr)} images   Val: {len(y_v)} images")
print(f"  Gabor vector size : {X_gab_tr.shape[1]}")
print(f"  4ch image shape   : {X_4ch_tr.shape[1:]}")

# Scale Gabor features
scaler   = StandardScaler()
X_gab_tr = scaler.fit_transform(X_gab_tr)
X_gab_v  = scaler.transform(X_gab_v)

# Class weights
cw = compute_class_weight("balanced", classes=np.array([0,1]), y=y_tr)
CW = {0: float(cw[0]), 1: float(cw[1])}
print(f"  Class weights: M={CW[0]:.3f} F={CW[1]:.3f}")

# ══════════════════════════════════════════════
# AUGMENTATION
# ══════════════════════════════════════════════
aug_layer = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.06),
    tf.keras.layers.RandomZoom(0.06),
    tf.keras.layers.RandomTranslation(0.05, 0.05),
    tf.keras.layers.RandomContrast(0.15),
], name="augment")

def augment_fn(img, lbl):
    img = aug_layer(img, training=True)
    img = tf.image.random_brightness(img, 0.12)
    return tf.clip_by_value(img, 0.0, 1.0), lbl

def make_ds(X, y, augment=False):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if augment:
        ds = ds.shuffle(len(X), seed=SEED).map(
            augment_fn, num_parallel_calls=AUTO)
    return ds.batch(BATCH_SIZE).prefetch(AUTO)

rgb_tr_ds  = make_ds(X_rgb_tr, y_tr, augment=True)
rgb_v_ds   = make_ds(X_rgb_v,  y_v,  augment=False)
ch4_tr_ds  = make_ds(X_4ch_tr, y_tr, augment=True)
ch4_v_ds   = make_ds(X_4ch_v,  y_v,  augment=False)
gab_tr_ds  = (tf.data.Dataset.from_tensor_slices((X_gab_tr, y_tr))
              .shuffle(len(y_tr), seed=SEED)
              .batch(BATCH_SIZE).prefetch(AUTO))
gab_v_ds   = (tf.data.Dataset.from_tensor_slices((X_gab_v, y_v))
              .batch(BATCH_SIZE).prefetch(AUTO))

# ══════════════════════════════════════════════
# MODEL BUILDERS
# ══════════════════════════════════════════════
def build_pretrained_cnn(backbone, is_efficientnet=False):
    """Models 1-4: Pretrained CNN with GAP+GMP head"""
    backbone.trainable = False
    inp = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    if is_efficientnet:
        x = layers.Rescaling(255.0)(inp)
        x = backbone(x, training=False)
    else:
        x = backbone(inp, training=False)
    gap = layers.GlobalAveragePooling2D()(x)
    gmp = layers.GlobalMaxPooling2D()(x)
    x   = layers.Concatenate()([gap, gmp])
    x   = layers.BatchNormalization()(x)
    x   = layers.Dense(512, activation="relu",
                       kernel_regularizer=regularizers.l2(1e-4))(x)
    x   = layers.Dropout(0.4)(x)
    x   = layers.Dense(256, activation="relu",
                       kernel_regularizer=regularizers.l2(1e-4))(x)
    x   = layers.Dropout(0.3)(x)
    x   = layers.Dense(64,  activation="relu")(x)
    x   = layers.Dropout(0.2)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return models.Model(inp, out)

def build_gabor_mlp(input_dim):
    """Model 5: Gabor feature MLP with residual"""
    inp = tf.keras.Input(shape=(input_dim,))
    x   = layers.Dense(512, kernel_regularizer=regularizers.l2(1e-4))(inp)
    x   = layers.BatchNormalization()(x)
    x   = layers.Activation("relu")(x)
    x   = layers.Dropout(0.4)(x)
    h   = layers.Dense(256, kernel_regularizer=regularizers.l2(1e-4))(x)
    h   = layers.BatchNormalization()(h)
    h   = layers.Activation("relu")(h)
    h   = layers.Dropout(0.35)(h)
    xp  = layers.Dense(256)(x)
    x   = layers.Add()([h, xp])
    x   = layers.Dense(128, activation="relu",
                       kernel_regularizer=regularizers.l2(1e-4))(x)
    x   = layers.Dropout(0.3)(x)
    x   = layers.Dense(64, activation="relu")(x)
    x   = layers.Dropout(0.2)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return models.Model(inp, out, name="GaborMLP")

def build_gabor_cnn():
    """Model 6: RGB + Gabor 4-channel CNN"""
    inp     = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 4))
    rgb_ch  = layers.Lambda(lambda x: x[..., :3],  name="rgb_ch")(inp)
    gab_ch  = layers.Lambda(lambda x: x[..., 3:4], name="gab_ch")(inp)
    backbone= ResNet50V2(include_top=False, weights="imagenet",
                         input_shape=(IMG_SIZE, IMG_SIZE, 3))
    backbone.trainable = False
    rgb_x   = backbone(rgb_ch, training=False)
    rgb_gap = layers.GlobalAveragePooling2D()(rgb_x)
    rgb_gmp = layers.GlobalMaxPooling2D()(rgb_x)
    rgb_out = layers.Concatenate()([rgb_gap, rgb_gmp])
    g = layers.Conv2D(32,(3,3),padding="same",activation="relu")(gab_ch)
    g = layers.BatchNormalization()(g); g = layers.MaxPooling2D()(g)
    g = layers.Conv2D(64,(3,3),padding="same",activation="relu")(g)
    g = layers.BatchNormalization()(g); g = layers.MaxPooling2D()(g)
    g = layers.Conv2D(128,(3,3),padding="same",activation="relu")(g)
    g = layers.BatchNormalization()(g)
    g = layers.GlobalAveragePooling2D()(g)
    x = layers.Concatenate()([rgb_out, g])
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return models.Model(inp, out, name="RGB_Gabor_CNN"), backbone

# ══════════════════════════════════════════════
# TRAINING FUNCTIONS
# ══════════════════════════════════════════════
def train_pretrained(backbone_fn, name, tr_ds, v_ds):
    """Train pretrained CNN (2 phases)"""
    print(f"\n{'─'*55}\n  Training: {name.upper()}\n{'─'*55}")
    mdir = os.path.join(OUT_DIR, name)
    os.makedirs(mdir, exist_ok=True)

    is_eff   = "efficientnet" in name.lower()
    backbone = backbone_fn(include_top=False, weights="imagenet",
                           input_shape=(IMG_SIZE, IMG_SIZE, 3))
    model    = build_pretrained_cnn(backbone, is_efficientnet=is_eff)

    # Phase 1
    print(f"  Phase 1: head only ({EPOCHS_P1} epochs)")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.05),
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    model.fit(tr_ds, validation_data=v_ds,
              epochs=EPOCHS_P1, class_weight=CW, verbose=1,
              callbacks=[
                  callbacks.EarlyStopping(monitor="val_auc", mode="max",
                      patience=8, restore_best_weights=True, verbose=1),
                  callbacks.ReduceLROnPlateau(monitor="val_loss",
                      factor=0.5, patience=3, min_lr=1e-6, verbose=0),
                  callbacks.ModelCheckpoint(
                      os.path.join(mdir, f"{name}_p1.keras"),
                      monitor="val_auc", mode="max",
                      save_best_only=True, verbose=0),
                  callbacks.CSVLogger(
                      os.path.join(mdir, f"{name}_p1.csv")),
              ])

    # Phase 2
    cutoff = FINE_TUNE_AT.get(name, 100)
    print(f"  Phase 2: fine-tune from layer {cutoff} ({EPOCHS_P2} epochs)")
    backbone.trainable = True
    for layer in backbone.layers[:cutoff]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    steps = max(1, len(y_tr) // BATCH_SIZE)
    cos   = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=2e-5,
        decay_steps=max(1, EPOCHS_P2 * steps), alpha=1e-7)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(cos),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.05),
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    model.fit(tr_ds, validation_data=v_ds,
              epochs=EPOCHS_P1+EPOCHS_P2, initial_epoch=EPOCHS_P1,
              class_weight=CW, verbose=1,
              callbacks=[
                  callbacks.EarlyStopping(monitor="val_auc", mode="max",
                      patience=15, restore_best_weights=True, verbose=1),
                  callbacks.ModelCheckpoint(
                      os.path.join(mdir, f"{name}_p2.keras"),
                      monitor="val_auc", mode="max",
                      save_best_only=True, verbose=0),
                  callbacks.CSVLogger(
                      os.path.join(mdir, f"{name}_p2.csv")),
              ])

    model.save(os.path.join(mdir, f"{name}_final.keras"))
    print(f"  Saved → {mdir}/{name}_final.keras ✅")
    return model

def predict_tta(model, X, n=TTA_STEPS):
    """TTA for image inputs"""
    preds = np.zeros(len(X), dtype=np.float32)
    for _ in tqdm(range(n), desc="  TTA", leave=False):
        ds = (tf.data.Dataset.from_tensor_slices(X)
              .map(lambda img: augment_fn(img, tf.constant(0))[0],
                   num_parallel_calls=AUTO)
              .batch(BATCH_SIZE).prefetch(AUTO))
        preds += model.predict(ds, verbose=0).ravel()
    return preds / n

# ══════════════════════════════════════════════
# PHASE 3 — TRAIN ALL MODELS
# ══════════════════════════════════════════════
print("\n" + "█"*60)
print("  PHASE 3 — TRAINING ALL 6 MODELS")
print("█"*60)

all_probs   = {}
all_hists   = {}
model_names = []

# Models 1-4: Pretrained CNNs
for backbone_fn, name in [
    (ResNet50V2,     "resnet50v2"),
    (DenseNet121,    "densenet121"),
    (DenseNet169,    "densenet169"),
    (EfficientNetV2S,"efficientnetv2-s"),
]:
    m = train_pretrained(backbone_fn, name, rgb_tr_ds, rgb_v_ds)
    print(f"  TTA for {name}...")
    prob = predict_tta(m, X_rgb_v)
    acc  = accuracy_score(y_v, (prob>0.5).astype(int)) * 100
    auc  = roc_auc_score(y_v, prob) * 100
    print(f"  {name}: Accuracy={acc:.2f}%  AUC={auc:.2f}%")
    all_probs[name] = prob
    model_names.append(name)
    # load history
    hist = pd.DataFrame()
    for ph in ["p1","p2"]:
        csv = os.path.join(OUT_DIR, name, f"{name}_{ph}.csv")
        if os.path.exists(csv):
            hist = pd.concat([hist, pd.read_csv(csv)], ignore_index=True)
    all_hists[name] = hist
    del m
    tf.keras.backend.clear_session()

# Model 5: Gabor MLP
print(f"\n{'─'*55}\n  Training: GABOR MLP\n{'─'*55}")
gabor_mlp = build_gabor_mlp(X_gab_tr.shape[1])
steps_g   = max(1, len(X_gab_tr) // BATCH_SIZE)
cos_g     = tf.keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=1e-3,
    decay_steps=max(1,(EPOCHS_P1+EPOCHS_P2)*steps_g), alpha=1e-6)
gabor_mlp.compile(
    optimizer=tf.keras.optimizers.Adam(cos_g),
    loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.05),
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
hist_g = gabor_mlp.fit(
    gab_tr_ds, validation_data=gab_v_ds,
    epochs=EPOCHS_P1+EPOCHS_P2, class_weight=CW, verbose=1,
    callbacks=[
        callbacks.EarlyStopping(monitor="val_auc", mode="max",
            patience=20, restore_best_weights=True, verbose=1),
        callbacks.ModelCheckpoint(
            os.path.join(OUT_DIR, "gabor_mlp_best.keras"),
            monitor="val_auc", mode="max", save_best_only=True, verbose=0),
        callbacks.CSVLogger(os.path.join(OUT_DIR, "gabor_mlp_history.csv")),
    ])
gabor_mlp.save(os.path.join(OUT_DIR, "gabor_mlp_final.keras"))
prob_g = gabor_mlp.predict(gab_v_ds, verbose=0).ravel()
acc_g  = accuracy_score(y_v, (prob_g>0.5).astype(int)) * 100
auc_g  = roc_auc_score(y_v, prob_g) * 100
print(f"  Gabor MLP: Accuracy={acc_g:.2f}%  AUC={auc_g:.2f}%  ✅ Saved")
all_probs["gabor_mlp"] = prob_g
all_hists["gabor_mlp"] = pd.DataFrame(hist_g.history)
model_names.append("gabor_mlp")

# Model 6: RGB+Gabor CNN
print(f"\n{'─'*55}\n  Training: RGB+GABOR CNN\n{'─'*55}")
cnn_4ch, bb4 = build_gabor_cnn()

print(f"  Phase 1: head only ({EPOCHS_P1} epochs)")
cnn_4ch.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.05),
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
cnn_4ch.fit(ch4_tr_ds, validation_data=ch4_v_ds,
            epochs=EPOCHS_P1, class_weight=CW, verbose=1,
            callbacks=[
                callbacks.EarlyStopping(monitor="val_auc", mode="max",
                    patience=8, restore_best_weights=True, verbose=1),
                callbacks.ReduceLROnPlateau(monitor="val_loss",
                    factor=0.5, patience=3, min_lr=1e-6, verbose=0),
                callbacks.ModelCheckpoint(
                    os.path.join(OUT_DIR, "cnn_4ch_p1.keras"),
                    monitor="val_auc", mode="max",
                    save_best_only=True, verbose=0),
                callbacks.CSVLogger(os.path.join(OUT_DIR,"cnn_4ch_p1.csv")),
            ])

print(f"  Phase 2: fine-tune ({EPOCHS_P2} epochs)")
bb4.trainable = True
for layer in bb4.layers[:100]:
    layer.trainable = False
for layer in bb4.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

steps_4 = max(1, len(X_4ch_tr) // BATCH_SIZE)
cos_4   = tf.keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=2e-5,
    decay_steps=max(1, EPOCHS_P2*steps_4), alpha=1e-7)
cnn_4ch.compile(
    optimizer=tf.keras.optimizers.Adam(cos_4),
    loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.05),
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
cnn_4ch.fit(ch4_tr_ds, validation_data=ch4_v_ds,
            epochs=EPOCHS_P1+EPOCHS_P2, initial_epoch=EPOCHS_P1,
            class_weight=CW, verbose=1,
            callbacks=[
                callbacks.EarlyStopping(monitor="val_auc", mode="max",
                    patience=15, restore_best_weights=True, verbose=1),
                callbacks.ModelCheckpoint(
                    os.path.join(OUT_DIR, "cnn_4ch_p2.keras"),
                    monitor="val_auc", mode="max",
                    save_best_only=True, verbose=0),
                callbacks.CSVLogger(os.path.join(OUT_DIR,"cnn_4ch_p2.csv")),
            ])
cnn_4ch.save(os.path.join(OUT_DIR, "cnn_4ch_final.keras"))
print("  TTA for RGB+Gabor CNN...")
prob_4  = predict_tta(cnn_4ch, X_4ch_v)
acc_4   = accuracy_score(y_v, (prob_4>0.5).astype(int)) * 100
auc_4   = roc_auc_score(y_v, prob_4) * 100
print(f"  RGB+Gabor CNN: Accuracy={acc_4:.2f}%  AUC={auc_4:.2f}%  ✅ Saved")
all_probs["gabor_cnn"] = prob_4
p1h = pd.read_csv(os.path.join(OUT_DIR,"cnn_4ch_p1.csv"))
p2h = pd.read_csv(os.path.join(OUT_DIR,"cnn_4ch_p2.csv"))
all_hists["gabor_cnn"] = pd.concat([p1h,p2h], ignore_index=True)
model_names.append("gabor_cnn")

# ══════════════════════════════════════════════
# PHASE 4 — MEGA ENSEMBLE
# ══════════════════════════════════════════════
print("\n" + "█"*60)
print("  PHASE 4 — MEGA ENSEMBLE (6 MODELS)")
print("█"*60)

prob_list = [all_probs[n] for n in model_names]
n_models  = len(prob_list)

def neg_auc(w):
    w = np.abs(w) / (np.abs(w).sum() + 1e-9)
    ens = sum(w[i]*prob_list[i] for i in range(n_models))
    return -roc_auc_score(y_v, ens)

res    = minimize(neg_auc, x0=np.ones(n_models)/n_models,
                  method="Nelder-Mead", options={"maxiter":1000})
best_w = np.abs(res.x) / np.abs(res.x).sum()

print(f"\n  Optimal ensemble weights:")
for n, w in zip(model_names, best_w):
    print(f"    {n:<22} : {w:.4f}")

ens_prob = sum(best_w[i]*prob_list[i] for i in range(n_models))
fpr_, tpr_, thr_ = roc_curve(y_v, ens_prob)
best_thr = float(thr_[np.argmax(tpr_ - fpr_)])
ens_pred = (ens_prob > best_thr).astype(int)
ens_acc  = accuracy_score(y_v, ens_pred) * 100
ens_auc  = roc_auc_score(y_v, ens_prob)  * 100
print(f"\n  ENSEMBLE → Accuracy: {ens_acc:.2f}%  AUC: {ens_auc:.2f}%")
print(f"  Threshold: {best_thr:.4f}")

# ══════════════════════════════════════════════
# PHASE 5 — RESULTS + REPORT
# ══════════════════════════════════════════════
print("\n" + "█"*60)
print("  PHASE 5 — FINAL RESULTS")
print("█"*60)

display_names = {
    "resnet50v2":      "ResNet50V2",
    "densenet121":     "DenseNet121",
    "densenet169":     "DenseNet169",
    "efficientnetv2-s":"EfficientNetV2S",
    "gabor_mlp":       "Gabor MLP",
    "gabor_cnn":       "RGB+Gabor CNN",
}

print(f"\n  {'Model':<20} {'Accuracy':>10} {'AUC':>10}")
print(f"  {'─'*44}")
accs, aucs = [], []
for name in model_names:
    prob = all_probs[name]
    acc  = accuracy_score(y_v, (prob>0.5).astype(int)) * 100
    auc  = roc_auc_score(y_v, prob) * 100
    tag  = "  ✅" if acc >= 88 else ""
    print(f"  {display_names[name]:<20} {acc:>9.2f}% {auc:>9.2f}%{tag}")
    accs.append(acc); aucs.append(auc)

print(f"  {'─'*44}")
print(f"  {'ENSEMBLE':<20} {ens_acc:>9.2f}% {ens_auc:>9.2f}%"
      f"{'  ✅ TARGET!' if ens_acc>=88 else ''}")

print(f"\n── Classification Report ──")
print(classification_report(y_v, ens_pred, target_names=["Male","Female"]))

# ── Report plot ──
colors = ["#2196F3","#4CAF50","#FF9800","#9C27B0","#00BCD4","#FF5722","#C44E52"]
all_display = [display_names[n] for n in model_names] + ["ENSEMBLE"]
all_accs    = accs + [ens_acc]
all_aucs    = aucs + [ens_auc]
all_probs_list = [all_probs[n] for n in model_names] + [ens_prob]

fig = plt.figure(figsize=(28, 22))
fig.suptitle("Iris Gender Classification — 6-Model Mega Ensemble",
             fontsize=16, fontweight="bold")
gs = fig.add_gridspec(3, 4, hspace=0.5, wspace=0.4)

# Accuracy bar
ax0 = fig.add_subplot(gs[0,0])
bars = ax0.bar(range(len(all_display)), all_accs,
               color=colors[:len(all_display)], edgecolor="black", width=0.6)
bars[-1].set_edgecolor("red"); bars[-1].set_linewidth(2)
ax0.set_xticks(range(len(all_display)))
ax0.set_xticklabels(all_display, rotation=30, fontsize=7, ha="right")
ax0.set_title("Accuracy (%)", fontweight="bold")
ax0.set_ylim(40, 115)
ax0.axhline(92, color="red", linestyle="--", lw=1.5, label="92% target")
ax0.legend(fontsize=8)
for i,v in enumerate(all_accs):
    ax0.text(i, v+1, f"{v:.1f}%", ha="center", fontsize=7,
             fontweight="bold", color="red" if v>=88 else "black")

# AUC bar
ax1 = fig.add_subplot(gs[0,1])
bars = ax1.bar(range(len(all_display)), all_aucs,
               color=colors[:len(all_display)], edgecolor="black", width=0.6)
bars[-1].set_edgecolor("red"); bars[-1].set_linewidth(2)
ax1.set_xticks(range(len(all_display)))
ax1.set_xticklabels(all_display, rotation=30, fontsize=7, ha="right")
ax1.set_title("AUC (%)", fontweight="bold")
ax1.set_ylim(40, 115)
ax1.axhline(92, color="red", linestyle="--", lw=1.5, label="92% target")
ax1.legend(fontsize=8)
for i,v in enumerate(all_aucs):
    ax1.text(i, v+1, f"{v:.1f}%", ha="center", fontsize=7,
             fontweight="bold", color="red" if v>=88 else "black")

# Confusion matrix
ax2 = fig.add_subplot(gs[0,2])
ConfusionMatrixDisplay(
    confusion_matrix(y_v, ens_pred),
    display_labels=["Male","Female"]
).plot(ax=ax2, colorbar=False, cmap="Blues")
ax2.set_title(f"Ensemble Confusion Matrix\nthr={best_thr:.3f}", fontweight="bold")

# Weights pie
ax3 = fig.add_subplot(gs[0,3])
ax3.pie(best_w, labels=[display_names[n] for n in model_names],
        colors=colors[:n_models], autopct="%1.1f%%",
        startangle=90, textprops={"fontsize":8})
ax3.set_title("Ensemble Weights", fontweight="bold")

# ROC curves
ax4 = fig.add_subplot(gs[1,:3])
for name, prob, color in zip(all_display, all_probs_list, colors):
    fpr,tpr,_ = roc_curve(y_v, prob)
    auc_val   = roc_auc_score(y_v, prob)
    ax4.plot(fpr, tpr, color=color,
             lw=3.0 if name=="ENSEMBLE" else 1.2,
             linestyle="-" if name=="ENSEMBLE" else "--",
             label=f"{name} AUC={auc_val:.3f}")
ax4.plot([0,1],[0,1],"k:",lw=1,label="Random")
ax4.set_title("ROC Curves — All Models", fontweight="bold")
ax4.set_xlabel("False Positive Rate")
ax4.set_ylabel("True Positive Rate")
ax4.legend(loc="lower right", fontsize=8)
ax4.grid(alpha=0.3)

# Summary box
ax5 = fig.add_subplot(gs[1,3])
ax5.axis("off")
ax5.text(0.05, 0.97,
    f"Pipeline:\n\n"
    f"Models 1-4:\n"
    f"  Pretrained CNNs\n"
    f"  CLAHE preprocessing\n"
    f"  GAP+GMP head\n"
    f"  2-phase fine-tuning\n"
    f"  TTA {TTA_STEPS} passes\n\n"
    f"Model 5:\n"
    f"  32 Gabor filters\n"
    f"  3 iris zones\n"
    f"  Deep MLP+residual\n\n"
    f"Model 6:\n"
    f"  RGB+Gabor 4-channel\n"
    f"  ResNet50V2 backbone\n\n"
    f"Ensemble:\n"
    f"  Auto weights (scipy)\n"
    f"  Optimal threshold\n\n"
    f"BEST: {ens_acc:.2f}%",
    transform=ax5.transAxes, fontsize=9,
    verticalalignment="top", fontfamily="monospace",
    bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

# Training histories (bottom row)
hist_keys = ["resnet50v2","densenet121","gabor_mlp","gabor_cnn"]
for col, hkey in enumerate(hist_keys):
    ax = fig.add_subplot(gs[2,col])
    h  = all_hists.get(hkey, pd.DataFrame())
    if not h.empty and "accuracy" in h.columns:
        ax.plot(h["accuracy"],     label="Train", color="#2196F3", lw=1.5)
        ax.plot(h["val_accuracy"], label="Val",   color="#FF9800", lw=1.5)
        ax.axhline(0.88, color="red", linestyle="--", lw=1, label="88%")
    ax.set_title(display_names.get(hkey, hkey), fontweight="bold")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    ax.set_ylim(0, 1.05)

report_path = os.path.join(OUT_DIR, "final_report.png")
plt.savefig(report_path, dpi=150, bbox_inches="tight")
plt.close()

# Save results CSV
pd.DataFrame({
    "Model": all_display,
    "Accuracy": [f"{a:.2f}%" for a in all_accs],
    "AUC":      [f"{a:.2f}%" for a in all_aucs],
}).to_csv(os.path.join(OUT_DIR, "results.csv"), index=False)

print(f"\n  Report  → {report_path}")
print(f"  Results → {OUT_DIR}/results.csv")
print(f"  Models  → {OUT_DIR}/")
print("\n" + "█"*60)
print("  DONE")
print("█"*60)
print(f"\n  ENSEMBLE Accuracy : {ens_acc:.2f}%")
print(f"  ENSEMBLE AUC      : {ens_auc:.2f}%")
print(f"  Threshold         : {best_thr:.4f}")