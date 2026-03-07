import cv2
import numpy as np
import os
import pandas as pd
from tqdm import tqdm
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, ConfusionMatrixDisplay)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# ═══════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════
FEATURE_DIR  = "output/feature_ready"
EXCEL_PATH   = "/home/labadmin/Rahilafiroz/Aysha/iris/code/METADATA.xlsx"
OUT_DIR      = "output/comparison_results"
IMG_H        = 128
IMG_W        = 720
FEATURE_DIM  = 256
BATCH_SIZE   = 32
EPOCHS       = 100
RANDOM_STATE = 42

os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 65)
print("  ResNet vs DenseNet — Feature Extraction + Classification")
print("=" * 65)


# ═══════════════════════════════════════════════════════════════════
# STEP 1 — LOAD LABELS
# ═══════════════════════════════════════════════════════════════════

print("\n[STEP 1] Loading labels...")
df           = pd.read_excel(EXCEL_PATH, header=None)
df.columns   = ["gender"]
df["folder"] = (df.index + 1).astype(str)
df["gender"] = df["gender"].astype(str).str.strip().str.upper()
df["label"]  = df["gender"].map({"M": 0, "F": 1})
df           = df.dropna(subset=["label"])
df["label"]  = df["label"].astype(int)
label_map    = dict(zip(df["folder"], df["label"]))
print(f"  Total subjects : {len(df)}")
print(f"  Male   (0)     : {(df['label']==0).sum()}")
print(f"  Female (1)     : {(df['label']==1).sum()}")


# ═══════════════════════════════════════════════════════════════════
# STEP 2 — LOAD STRIPS
# ═══════════════════════════════════════════════════════════════════

print("\n[STEP 2] Loading iris strips...")
strips, y, subject_ids = [], [], []
folders = sorted(
    [f for f in os.listdir(FEATURE_DIR)
     if os.path.isdir(os.path.join(FEATURE_DIR, f))],
    key=lambda x: int(x)
)
for folder in tqdm(folders, desc="  Reading"):
    if folder not in label_map:
        continue
    label       = label_map[folder]
    folder_path = os.path.join(FEATURE_DIR, folder)
    for fname in sorted(os.listdir(folder_path)):
        if not fname.lower().endswith(".png"):
            continue
        img = cv2.imread(os.path.join(folder_path, fname),
                         cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (IMG_W, IMG_H))
        strips.append(img)
        y.append(label)
        subject_ids.append(int(folder))

strips      = np.array(strips,      dtype=np.uint8)
y           = np.array(y)
subject_ids = np.array(subject_ids)
print(f"  Loaded : {len(strips)} strips")
print(f"  Male   : {(y==0).sum()}  Female: {(y==1).sum()}")


# ═══════════════════════════════════════════════════════════════════
# STEP 3 — BALANCE CLASSES
# ═══════════════════════════════════════════════════════════════════

print("\n[STEP 3] Balancing classes...")
np.random.seed(RANDOM_STATE)
m_idx = np.where(y==0)[0]; f_idx = np.where(y==1)[0]
n_min = min(len(m_idx), len(f_idx))
keep  = np.sort(np.concatenate([
    np.random.choice(m_idx, n_min, replace=False),
    np.random.choice(f_idx, n_min, replace=False)
]))
strips, y, subject_ids = strips[keep], y[keep], subject_ids[keep]
print(f"  Male: {(y==0).sum()}  Female: {(y==1).sum()}  Total: {len(y)}")


# ═══════════════════════════════════════════════════════════════════
# STEP 4 — AUGMENTATION (identity-destroying)
# ═══════════════════════════════════════════════════════════════════

def augment_strips(X_imgs, y_labels):
    X_aug, y_aug = list(X_imgs), list(y_labels)
    for img, label in zip(X_imgs, y_labels):
        h, w = img.shape
        X_aug.append(cv2.flip(img, 1));                                                  y_aug.append(label)
        X_aug.append(cv2.GaussianBlur(img, (7,7), 2.0));                                y_aug.append(label)
        X_aug.append(np.clip(img.astype(np.int16)+40, 0,255).astype(np.uint8));         y_aug.append(label)
        X_aug.append(np.clip(img.astype(np.int16)-40, 0,255).astype(np.uint8));         y_aug.append(label)
        n = np.random.normal(0,15,img.shape).astype(np.int16)
        X_aug.append(np.clip(img.astype(np.int16)+n, 0,255).astype(np.uint8));          y_aug.append(label)
        mn,mx = img.min(), img.max()
        X_aug.append(((img.astype(np.float32)-mn)/(mx-mn+1e-6)*255).astype(np.uint8)); y_aug.append(label)
    X_aug = np.array(X_aug, dtype=np.uint8)
    y_aug = np.array(y_aug)
    idx   = np.random.permutation(len(X_aug))
    return X_aug[idx], y_aug[idx]


# ═══════════════════════════════════════════════════════════════════
# STEP 5 — SPLIT DATA (subject-level, zero leakage)
# ═══════════════════════════════════════════════════════════════════

print("\n[STEP 5] Splitting by subject...")
unique_subj = np.unique(subject_ids)
subj_labels = np.array([y[subject_ids==s][0] for s in unique_subj])

subj_tv, subj_te, _, _ = train_test_split(
    unique_subj, subj_labels,
    test_size=0.20, stratify=subj_labels, random_state=RANDOM_STATE
)
subj_tr, subj_v, _, _ = train_test_split(
    subj_tv, subj_labels[np.isin(unique_subj, subj_tv)],
    test_size=0.20,
    stratify=subj_labels[np.isin(unique_subj, subj_tv)],
    random_state=RANDOM_STATE
)

assert len(set(subj_tr) & set(subj_v))  == 0, "LEAK train/val!"
assert len(set(subj_tr) & set(subj_te)) == 0, "LEAK train/test!"
assert len(set(subj_v)  & set(subj_te)) == 0, "LEAK val/test!"

tr_idx = np.where(np.isin(subject_ids, subj_tr))[0]
v_idx  = np.where(np.isin(subject_ids, subj_v))[0]
te_idx = np.where(np.isin(subject_ids, subj_te))[0]

S_tr, S_v, S_te = strips[tr_idx], strips[v_idx], strips[te_idx]
y_tr, y_v, y_te = y[tr_idx],      y[v_idx],      y[te_idx]

print(f"  Augmenting training set...")
S_tr_aug, y_tr_aug = augment_strips(S_tr, y_tr)

def prep(s): return (s.astype(np.float32)/255.0)[..., np.newaxis]
X_tr = prep(S_tr_aug)
X_v  = prep(S_v)
X_te = prep(S_te)
X_all = prep(strips)

print(f"  Train : {len(X_tr)}  Val : {len(X_v)}  Test : {len(X_te)}")
print("  Subject overlap : CLEAN ✓")


# ═══════════════════════════════════════════════════════════════════
# ██████████████████████████████████████████████████████████████████
# MODEL 1 — ResNet
#
# IDEA: Skip connections
#   Each block adds input directly to output
#   Network learns what to CHANGE, not what to output
#   Prevents vanishing gradients in deep networks
#
# Structure:
#   input → Conv → BN → ReLU → Conv → BN
#      └────────────────────────────────┘ ADD → ReLU
#   (shortcut)
# ██████████████████████████████████████████████████████████████████
# ═══════════════════════════════════════════════════════════════════

def resnet_block(x, filters, downsample=False):
    """
    ResNet residual block.
    Skip connection adds input to output.
    Network learns residual (difference), not full output.
    """
    stride   = (2,2) if downsample else (1,1)
    shortcut = x

    # Normal path: two convolutions
    x = layers.Conv2D(filters, (3,3), strides=stride,
                      padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, (3,3), strides=(1,1),
                      padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)

    # Skip path: match dimensions if changed
    if downsample or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, (1,1), strides=stride,
                                 padding="same", use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    # ADD input + output = residual connection
    x = layers.Add()([x, shortcut])
    x = layers.Activation("relu")(x)
    return x


def build_resnet():
    inp = layers.Input(shape=(IMG_H, IMG_W, 1), name="input")

    # Stem: quickly reduce spatial size
    x = layers.Conv2D(32, (7,7), strides=(2,4),
                      padding="same", use_bias=False)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2,4), padding="same")(x)
    # 128×720 → 16×45

    # ResNet blocks — progressively learn deeper features
    x = resnet_block(x, 64,  downsample=False)  # basic edges
    x = resnet_block(x, 64,  downsample=False)
    x = resnet_block(x, 128, downsample=True)   # texture patterns
    x = resnet_block(x, 128, downsample=False)
    x = resnet_block(x, 256, downsample=True)   # complex structures
    x = resnet_block(x, 256, downsample=False)
    x = layers.SpatialDropout2D(0.3)(x)

    # GlobalAvgPool: 4×12×256 → 256
    x = layers.GlobalAveragePooling2D()(x)

    # Dense head
    x = layers.Dense(512, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.5)(x)

    # FEATURE VECTOR
    feat = layers.Dense(FEATURE_DIM, activation="relu",
                        name="feature_vector")(x)

    d   = layers.Dropout(0.3)(feat)
    out = layers.Dense(1, activation="sigmoid", name="output")(d)

    full_model    = models.Model(inp, out,  name="ResNet")
    feature_model = models.Model(inp, feat, name="ResNet_Features")
    return full_model, feature_model


# ═══════════════════════════════════════════════════════════════════
# ██████████████████████████████████████████████████████████████████
# MODEL 2 — DenseNet
#
# IDEA: Dense connections
#   Every layer connects to ALL future layers
#   No information is ever lost or forgotten
#   Each layer sees the full history of what was learned before
#
# Structure:
#   L1 ──────────────────→ concat
#   L1 → L2 ─────────────→ concat
#   L1 → L2 → L3 ────────→ concat
#   L1 → L2 → L3 → L4 ───→ concat → output
#
# Growth rate (k): how many new feature maps each layer adds
# ██████████████████████████████████████████████████████████████████
# ═══════════════════════════════════════════════════════════════════

def dense_layer(x, growth_rate):
    """
    One layer inside a DenseBlock.
    Produces 'growth_rate' new feature maps.
    Input: concatenation of ALL previous layers' outputs.
    """
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    # Bottleneck: 1×1 conv to reduce channels before 3×3
    x = layers.Conv2D(4 * growth_rate, (1,1),
                      padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    # 3×3 conv produces new features
    x = layers.Conv2D(growth_rate, (3,3),
                      padding="same", use_bias=False)(x)
    return x


def dense_block(x, num_layers, growth_rate):
    """
    DenseBlock: num_layers dense layers, all connected to each other.
    Every layer's output is concatenated and passed to all future layers.
    This is what makes DenseNet 'dense'.
    """
    feature_list = [x]
    for _ in range(num_layers):
        # Concatenate ALL previous outputs
        x_concat = layers.Concatenate()(feature_list) \
                   if len(feature_list) > 1 else feature_list[0]
        # Produce new features
        new_features = dense_layer(x_concat, growth_rate)
        feature_list.append(new_features)
    # Final output: all features concatenated
    return layers.Concatenate()(feature_list)


def transition_layer(x, compression=0.5):
    """
    Between DenseBlocks: reduce channels and spatial size.
    compression=0.5 means keep 50% of channels.
    This prevents the network from growing too wide.
    """
    out_channels = max(1, int(x.shape[-1] * compression))
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(out_channels, (1,1),
                      padding="same", use_bias=False)(x)
    x = layers.AveragePooling2D((2,2), padding="same")(x)
    return x


def build_densenet():
    GROWTH_RATE = 12   # each layer adds 12 new feature maps

    inp = layers.Input(shape=(IMG_H, IMG_W, 1), name="input")

    # Stem: initial conv to create first feature maps
    x = layers.Conv2D(32, (7,7), strides=(2,4),
                      padding="same", use_bias=False)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2,4), padding="same")(x)
    # 128×720 → 16×45

    # Dense Block 1: learns basic patterns (edges, lines)
    # 4 layers, each adds 12 feature maps, all connected
    x = dense_block(x, num_layers=4, growth_rate=GROWTH_RATE)
    x = transition_layer(x)         # shrink: 16×45 → 8×23

    # Dense Block 2: learns texture patterns (ridges, curves)
    x = dense_block(x, num_layers=6, growth_rate=GROWTH_RATE)
    x = transition_layer(x)         # shrink: 8×23 → 4×12

    # Dense Block 3: learns complex structures (gender patterns)
    x = dense_block(x, num_layers=8, growth_rate=GROWTH_RATE)

    # Final BN + ReLU
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.SpatialDropout2D(0.3)(x)

    # GlobalAvgPool: compress to 1D
    x = layers.GlobalAveragePooling2D()(x)

    # Dense head
    x = layers.Dense(512, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.5)(x)

    # FEATURE VECTOR
    feat = layers.Dense(FEATURE_DIM, activation="relu",
                        name="feature_vector")(x)

    d   = layers.Dropout(0.3)(feat)
    out = layers.Dense(1, activation="sigmoid", name="output")(d)

    full_model    = models.Model(inp, out,  name="DenseNet")
    feature_model = models.Model(inp, feat, name="DenseNet_Features")
    return full_model, feature_model


# ═══════════════════════════════════════════════════════════════════
# TRAIN FUNCTION (same for both models)
# ═══════════════════════════════════════════════════════════════════

def train_model(full_model, name, X_tr, y_tr, X_v, y_v):
    print(f"\n{'='*65}")
    print(f"  Training : {name}")
    print(f"{'='*65}")

    n_m=(y_tr==0).sum(); n_f=(y_tr==1).sum()
    cw ={0:len(y_tr)/(2*n_m), 1:len(y_tr)/(2*n_f)}

    full_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"]
    )
    full_model.summary()
    print(f"  Parameters: {full_model.count_params():,}")

    save_path = os.path.join(OUT_DIR, f"best_{name}.keras")
    history   = full_model.fit(
        X_tr, y_tr,
        validation_data=(X_v, y_v),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=cw,
        callbacks=[
            EarlyStopping(monitor="val_accuracy", patience=20,
                          restore_best_weights=True, verbose=1, mode="max"),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                              patience=8, min_lr=1e-7, verbose=1),
            ModelCheckpoint(save_path, monitor="val_accuracy",
                            save_best_only=True, verbose=1, mode="max")
        ],
        verbose=1
    )
    return history


# ═══════════════════════════════════════════════════════════════════
# EVALUATE WITH TTA
# ═══════════════════════════════════════════════════════════════════

def evaluate(model, name, X_te, y_te):
    print(f"\n  Evaluating {name} with TTA...")
    prob_orig = model.predict(X_te,              verbose=0).ravel()
    prob_flip = model.predict(X_te[:,:,::-1,:],  verbose=0).ravel()
    X_blur    = np.array([
        cv2.GaussianBlur(img[:,:,0],(5,5),1.5)[...,np.newaxis]
        for img in X_te], dtype=np.float32)
    prob_blur = model.predict(X_blur, verbose=0).ravel()
    y_pred    = ((prob_orig+prob_flip+prob_blur)/3.0 > 0.5).astype(int)
    acc       = accuracy_score(y_te, y_pred)
    report    = classification_report(y_te, y_pred,
                                      target_names=["Male","Female"],
                                      output_dict=True)
    print(f"  {name} Test Accuracy : {acc*100:.2f}%")
    print(classification_report(y_te, y_pred, target_names=["Male","Female"]))
    return y_pred, acc, report


# ═══════════════════════════════════════════════════════════════════
# EXTRACT FEATURES
# ═══════════════════════════════════════════════════════════════════

def extract_features(feature_model, name):
    print(f"\n  Extracting {name} features from all {len(X_all)} images...")
    feats = feature_model.predict(X_all, batch_size=BATCH_SIZE, verbose=1)
    print(f"  Feature shape : {feats.shape}")
    print(f"  Example (img 1, first 5): {feats[0][:5].tolist()}")
    return feats


# ═══════════════════════════════════════════════════════════════════
# BUILD, TRAIN, EVALUATE ALL MODELS
# ═══════════════════════════════════════════════════════════════════

results = {}

# ── ResNet ────────────────────────────────────────────────────────
print("\n" + "█"*65)
print("  MODEL 1 — ResNet (Skip Connections)")
print("█"*65)
resnet_full, resnet_feat = build_resnet()
hist_res   = train_model(resnet_full, "ResNet", X_tr, y_tr_aug, X_v, y_v)
pred_res, acc_res, rep_res = evaluate(resnet_full, "ResNet", X_te, y_te)
feat_res   = extract_features(resnet_feat, "ResNet")
np.save(f"{OUT_DIR}/resnet_features.npy", feat_res)
results["ResNet"] = {
    "history": hist_res, "y_pred": pred_res,
    "acc": acc_res, "report": rep_res,
    "features": feat_res, "params": resnet_full.count_params()
}

# ── DenseNet ──────────────────────────────────────────────────────
print("\n" + "█"*65)
print("  MODEL 2 — DenseNet (Dense Connections)")
print("█"*65)
densenet_full, densenet_feat = build_densenet()
hist_den   = train_model(densenet_full, "DenseNet", X_tr, y_tr_aug, X_v, y_v)
pred_den, acc_den, rep_den = evaluate(densenet_full, "DenseNet", X_te, y_te)
feat_den   = extract_features(densenet_feat, "DenseNet")
np.save(f"{OUT_DIR}/densenet_features.npy", feat_den)
results["DenseNet"] = {
    "history": hist_den, "y_pred": pred_den,
    "acc": acc_den, "report": rep_den,
    "features": feat_den, "params": densenet_full.count_params()
}

# ── Ensemble ──────────────────────────────────────────────────────
print("\n" + "█"*65)
print("  ENSEMBLE — ResNet + DenseNet (averaged)")
print("█"*65)
prob_res   = resnet_full.predict(X_te,  verbose=0).ravel()
prob_den   = densenet_full.predict(X_te, verbose=0).ravel()
y_pred_ens = ((prob_res + prob_den) / 2.0 > 0.5).astype(int)
acc_ens    = accuracy_score(y_te, y_pred_ens)
rep_ens    = classification_report(y_te, y_pred_ens,
                                   target_names=["Male","Female"],
                                   output_dict=True)
print(f"  Ensemble Test Accuracy : {acc_ens*100:.2f}%")
print(classification_report(y_te, y_pred_ens, target_names=["Male","Female"]))
results["Ensemble"] = {
    "history": None, "y_pred": y_pred_ens,
    "acc": acc_ens,  "report": rep_ens,
    "features": None, "params": 0
}


# ═══════════════════════════════════════════════════════════════════
# COMPARISON PLOT
# ═══════════════════════════════════════════════════════════════════

print("\n  Generating comparison plots...")

fig = plt.figure(figsize=(22, 16))
fig.patch.set_facecolor("#F8F9FA")
gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.35)

best_name = max(["ResNet","DenseNet","Ensemble"],
                key=lambda k: results[k]["acc"])

colors = {"ResNet": "#2196F3", "DenseNet": "#4CAF50", "Ensemble": "#FF9800"}

# Row 0 — Confusion matrices
for col, name in enumerate(["ResNet", "DenseNet", "Ensemble"]):
    ax = fig.add_subplot(gs[0, col])
    cm = confusion_matrix(y_te, results[name]["y_pred"])
    ConfusionMatrixDisplay(cm, display_labels=["Male","Female"]).plot(
        ax=ax, colorbar=False, cmap="Blues")
    star = " ★ BEST" if name == best_name else ""
    ax.set_title(f"{name}{star}\nTest Acc: {results[name]['acc']*100:.2f}%",
                 fontsize=11, fontweight="bold",
                 color=colors[name])

# Accuracy bar chart (top right)
ax_bar = fig.add_subplot(gs[0, 3])
names  = list(results.keys())
accs   = [results[n]["acc"]*100 for n in names]
bars   = ax_bar.bar(names, accs,
                    color=[colors[n] for n in names],
                    edgecolor="white", linewidth=1.5)
for bar, acc in zip(bars, accs):
    ax_bar.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.3,
                f"{acc:.2f}%", ha="center", va="bottom",
                fontsize=10, fontweight="bold")
ax_bar.set_ylim([50, 105])
ax_bar.set_title("Accuracy Comparison", fontsize=11, fontweight="bold")
ax_bar.set_ylabel("Test Accuracy (%)")
ax_bar.grid(axis="y", alpha=0.3)
ax_bar.axhline(y=90, color="red", linestyle="--",
               alpha=0.5, label="90% target")
ax_bar.legend(fontsize=9)

# Row 1 — Training accuracy curves
for col, name in enumerate(["ResNet", "DenseNet"]):
    ax = fig.add_subplot(gs[1, col*2:(col*2)+2])
    h  = results[name]["history"].history
    ax.plot(h["accuracy"],     label="Train", lw=2,
            color=colors[name], alpha=0.9)
    ax.plot(h["val_accuracy"], label="Val",   lw=2,
            color=colors[name], alpha=0.5, linestyle="--")
    ax.set_title(f"{name} — Training Accuracy", fontsize=11, fontweight="bold")
    ax.set_ylim([0.4, 1.0]); ax.legend(); ax.grid(alpha=0.3)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
    # Mark best val epoch
    best_ep = np.argmax(h["val_accuracy"])
    ax.axvline(x=best_ep, color="red", linestyle=":",
               alpha=0.7, label=f"Best epoch: {best_ep}")
    ax.legend(fontsize=9)

# Row 2 — Training loss curves
for col, name in enumerate(["ResNet", "DenseNet"]):
    ax = fig.add_subplot(gs[2, col*2:(col*2)+2])
    h  = results[name]["history"].history
    ax.plot(h["loss"],     label="Train", lw=2,
            color=colors[name], alpha=0.9)
    ax.plot(h["val_loss"], label="Val",   lw=2,
            color=colors[name], alpha=0.5, linestyle="--")
    ax.set_title(f"{name} — Training Loss", fontsize=11, fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")

fig.suptitle(
    "ResNet vs DenseNet — Iris Gender Classification\n"
    "Feature Extraction + Classification Comparison",
    fontsize=14, fontweight="bold", y=0.98
)

plot_path = f"{OUT_DIR}/comparison_results.png"
plt.savefig(plot_path, dpi=300, bbox_inches="tight",
            facecolor=fig.get_facecolor())
print(f"  Plot saved -> {plot_path}")
plt.show()


# ═══════════════════════════════════════════════════════════════════
# FINAL SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════════

print("\n" + "="*65)
print("  FINAL COMPARISON SUMMARY")
print("="*65)
print(f"  {'Model':<15} {'Accuracy':>10} {'Precision':>10} "
      f"{'Recall':>10} {'F1':>10} {'Params':>12}")
print("  " + "-"*62)

for name in ["ResNet","DenseNet","Ensemble"]:
    r   = results[name]
    rep = r["report"]
    acc = r["acc"]*100
    prec = rep["weighted avg"]["precision"]*100
    rec  = rep["weighted avg"]["recall"]*100
    f1   = rep["weighted avg"]["f1-score"]*100
    par  = f"{r['params']:,}" if r["params"] > 0 else "N/A"
    star = " ★" if name == best_name else ""
    print(f"  {name+star:<15} {acc:>9.2f}% {prec:>9.2f}% "
          f"{rec:>9.2f}% {f1:>9.2f}% {par:>12}")

print("="*65)
print(f"\n  Feature vectors saved:")
print(f"  ResNet   features → {OUT_DIR}/resnet_features.npy   "
      f"shape={feat_res.shape}")
print(f"  DenseNet features → {OUT_DIR}/densenet_features.npy "
      f"shape={feat_den.shape}")
print(f"\n  Example ResNet   feature (img 1): "
      f"{feat_res[0][:5].tolist()}")
print(f"  Example DenseNet feature (img 1): "
      f"{feat_den[0][:5].tolist()}")
print("\n  Done!")

# Save numpy labels and subject ids
np.save(f"{OUT_DIR}/labels.npy",      y)
np.save(f"{OUT_DIR}/subject_ids.npy", subject_ids)