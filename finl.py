import cv2
import numpy as np
import os
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, ConfusionMatrixDisplay)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, regularizers
from tensorflow.keras.applications import ResNet50, ResNet101, ResNet152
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
OUT_DIR      = "output/resnet_comparison"

IMG_SIZE     = 224
BATCH_SIZE   = 16
EPOCHS       = 100
RANDOM_STATE = 42

os.makedirs(OUT_DIR, exist_ok=True)

print("\n" + "="*65)
print("  ResNet50 vs ResNet101 vs ResNet152")
print("  Iris Gender Classification — Maximum Accuracy")
print("="*65)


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
# STEP 2 — LOAD IRIS STRIPS
# Resize to 224×224 for pretrained ResNet
# ═══════════════════════════════════════════════════════════════════

print("\n[STEP 2] Loading iris strips...")
strips, y, subject_ids = [], [], []

folders = sorted(
    [f for f in os.listdir(FEATURE_DIR)
     if os.path.isdir(os.path.join(FEATURE_DIR, f))],
    key=lambda x: int(x)
)

for folder in tqdm(folders, desc="  Loading"):
    if folder not in label_map:
        continue
    label       = label_map[folder]
    folder_path = os.path.join(FEATURE_DIR, folder)

    for fname in sorted(os.listdir(folder_path)):
        if not fname.lower().endswith(".png"):
            continue
        img = cv2.imread(
            os.path.join(folder_path, fname),
            cv2.IMREAD_GRAYSCALE
        )
        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        strips.append(img)
        y.append(label)
        subject_ids.append(int(folder))

strips      = np.array(strips,      dtype=np.uint8)
y           = np.array(y)
subject_ids = np.array(subject_ids)

print(f"  Total  : {len(strips)} images")
print(f"  Male   : {(y==0).sum()}")
print(f"  Female : {(y==1).sum()}")
print(f"  Shape  : {strips[0].shape}")


# ═══════════════════════════════════════════════════════════════════
# STEP 3 — SUBJECT-LEVEL SPLIT  (zero leakage)
# Split FIRST before oversampling or augmentation
# ═══════════════════════════════════════════════════════════════════

print("\n[STEP 3] Subject-level split...")
unique_subj = np.unique(subject_ids)
subj_labels = np.array([y[subject_ids==s][0] for s in unique_subj])

subj_tv, subj_te, _, _ = train_test_split(
    unique_subj, subj_labels,
    test_size=0.15, stratify=subj_labels,
    random_state=RANDOM_STATE
)
subj_tr, subj_v, _, _ = train_test_split(
    subj_tv,
    subj_labels[np.isin(unique_subj, subj_tv)],
    test_size=0.176,
    stratify=subj_labels[np.isin(unique_subj, subj_tv)],
    random_state=RANDOM_STATE
)

assert len(set(subj_tr) & set(subj_v))  == 0, "LEAK train/val!"
assert len(set(subj_tr) & set(subj_te)) == 0, "LEAK train/test!"
assert len(set(subj_v)  & set(subj_te)) == 0, "LEAK val/test!"

tr_idx = np.where(np.isin(subject_ids, subj_tr))[0]
v_idx  = np.where(np.isin(subject_ids, subj_v))[0]
te_idx = np.where(np.isin(subject_ids, subj_te))[0]

S_tr = strips[tr_idx];  y_tr = y[tr_idx]
S_v  = strips[v_idx];   y_v  = y[v_idx]
S_te = strips[te_idx];  y_te = y[te_idx]

print(f"  Train : {len(subj_tr)} subjects → {len(S_tr)} images "
      f"(M={(y_tr==0).sum()} F={(y_tr==1).sum()})")
print(f"  Val   : {len(subj_v)}  subjects → {len(S_v)}  images "
      f"(M={(y_v==0).sum()}  F={(y_v==1).sum()})")
print(f"  Test  : {len(subj_te)} subjects → {len(S_te)} images "
      f"(M={(y_te==0).sum()} F={(y_te==1).sum()})")
print(f"  Zero leakage ✓")


# ═══════════════════════════════════════════════════════════════════
# STEP 4 — OVERSAMPLE TRAIN (Male → match Female count)
# Duplicate + augment minority Male images
# ONLY on training set — never val or test
# ═══════════════════════════════════════════════════════════════════

print("\n[STEP 4] Oversampling training set (Male → Female count)...")

def oversample(X, y_labels):
    m_idx    = np.where(y_labels == 0)[0]
    f_idx    = np.where(y_labels == 1)[0]
    n_needed = len(f_idx) - len(m_idx)

    if n_needed <= 0:
        print("  Already balanced")
        return X, y_labels

    chosen     = np.random.choice(m_idx, n_needed, replace=True)
    extra_imgs = []
    extra_y    = []

    for idx in chosen:
        img      = X[idx].copy()
        aug_type = np.random.randint(0, 5)
        if aug_type == 0:
            img = cv2.flip(img, 1)
        elif aug_type == 1:
            img = np.clip(img.astype(np.int16)+25,0,255).astype(np.uint8)
        elif aug_type == 2:
            img = np.clip(img.astype(np.int16)-25,0,255).astype(np.uint8)
        elif aug_type == 3:
            n   = np.random.normal(0,8,img.shape).astype(np.int16)
            img = np.clip(img.astype(np.int16)+n,0,255).astype(np.uint8)
        elif aug_type == 4:
            img = cv2.GaussianBlur(img,(3,3),0.8)

        extra_imgs.append(img)
        extra_y.append(0)

    X_bal = np.concatenate([X, np.array(extra_imgs)])
    y_bal = np.concatenate([y_labels, np.array(extra_y)])
    idx   = np.random.permutation(len(X_bal))

    print(f"  Male: {len(m_idx)} → {(y_bal==0).sum()}  "
          f"Female: {len(f_idx)} → {(y_bal==1).sum()}  ✅")
    return X_bal[idx], y_bal[idx]

S_tr, y_tr = oversample(S_tr, y_tr)


# ═══════════════════════════════════════════════════════════════════
# STEP 5 — AUGMENTATION (train only)
# 5 types × all images = 6× more data
# ═══════════════════════════════════════════════════════════════════

print("\n[STEP 5] Augmenting training data (6×)...")

def augment(X, y_labels):
    X_aug, y_aug = list(X), list(y_labels)
    for img, label in zip(X, y_labels):

        X_aug.append(cv2.flip(img, 1)); y_aug.append(label)

        X_aug.append(
            np.clip(img.astype(np.int16)+30,0,255).astype(np.uint8)
        ); y_aug.append(label)

        X_aug.append(
            np.clip(img.astype(np.int16)-30,0,255).astype(np.uint8)
        ); y_aug.append(label)

        n = np.random.normal(0,10,img.shape).astype(np.int16)
        X_aug.append(
            np.clip(img.astype(np.int16)+n,0,255).astype(np.uint8)
        ); y_aug.append(label)

        p2,p98 = np.percentile(img,(2,98))
        if p98 > p2:
            stretched = np.clip(
                (img.astype(np.float32)-p2)/(p98-p2)*255,0,255
            ).astype(np.uint8)
            X_aug.append(stretched); y_aug.append(label)

    X_aug = np.array(X_aug, dtype=np.uint8)
    y_aug = np.array(y_aug)
    idx   = np.random.permutation(len(X_aug))
    print(f"  {len(X)} → {len(X_aug)} images")
    return X_aug[idx], y_aug[idx]

S_tr_aug, y_tr_aug = augment(S_tr, y_tr)


# ═══════════════════════════════════════════════════════════════════
# STEP 6 — NORMALIZE (vectorization)
# pixels 0-255 uint8 → 0.0-1.0 float32
# ═══════════════════════════════════════════════════════════════════

def norm(X):
    return X.astype(np.float32) / 255.0

X_tr = norm(S_tr_aug)
X_v  = norm(S_v)
X_te = norm(S_te)

print(f"\n[STEP 6] Normalized: {X_tr.shape} float32 [0,1] ✓")


# ═══════════════════════════════════════════════════════════════════
# STEP 7 — BUILD ResNet MODELS
#
# ResNet50  : 50 layers  — fastest, good baseline
# ResNet101 : 101 layers — deeper, better features
# ResNet152 : 152 layers — deepest, most powerful
#
# All pretrained on ImageNet
# Fine-tuned on iris strips in 2 phases
# ═══════════════════════════════════════════════════════════════════

print("\n[STEP 7] Building ResNet models...")

def classification_head(x, prefix):
    """
    Shared classification head for all ResNet variants.
    GlobalAvgPool → Dense(512) → Dense(256) → Dense(1)
    """
    x    = layers.GlobalAveragePooling2D()(x)
    x    = layers.Dense(512, activation="relu",
                         kernel_regularizer=regularizers.l2(1e-4))(x)
    x    = layers.BatchNormalization()(x)
    x    = layers.Dropout(0.5)(x)
    feat = layers.Dense(256, activation="relu",
                         name=f"{prefix}_features")(x)
    x    = layers.Dropout(0.4)(feat)
    x    = layers.Dense(64,  activation="relu")(x)
    x    = layers.Dropout(0.3)(x)
    out  = layers.Dense(1,   activation="sigmoid",
                         name="output")(x)
    return out, feat


def build_resnet50():
    inp      = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    backbone = ResNet50(
        include_top=False, weights="imagenet", input_tensor=inp
    )
    backbone.trainable = False
    out, feat = classification_head(backbone.output, "r50")
    model = models.Model(inp, out, name="ResNet50")
    print(f"  ResNet50  : {model.count_params():,} params")
    return model


def build_resnet101():
    inp      = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    backbone = ResNet101(
        include_top=False, weights="imagenet", input_tensor=inp
    )
    backbone.trainable = False
    out, feat = classification_head(backbone.output, "r101")
    model = models.Model(inp, out, name="ResNet101")
    print(f"  ResNet101 : {model.count_params():,} params")
    return model


def build_resnet152():
    inp      = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    backbone = ResNet152(
        include_top=False, weights="imagenet", input_tensor=inp
    )
    backbone.trainable = False
    out, feat = classification_head(backbone.output, "r152")
    model = models.Model(inp, out, name="ResNet152")
    print(f"  ResNet152 : {model.count_params():,} params")
    return model


# ═══════════════════════════════════════════════════════════════════
# STEP 8 — 2-PHASE FINE-TUNING
#
# Phase 1 (30 epochs) : backbone frozen
#   → only head learns, fast convergence
#
# Phase 2 (70 epochs) : top 50 layers unfrozen
#   → backbone adapts to iris texture
#   → big accuracy jump here
# ═══════════════════════════════════════════════════════════════════

def train_model(model, name, X_tr, y_tr, X_v, y_v):

    print(f"\n{'='*65}")
    print(f"  Training: {name}")
    print(f"  Params : {model.count_params():,}")
    print(f"{'='*65}")

    save_path = os.path.join(OUT_DIR, f"best_{name}.keras")

    cb = [
        callbacks.EarlyStopping(
            monitor="val_accuracy", patience=12,
            restore_best_weights=True, verbose=1, mode="max"
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3,
            patience=5, min_lr=1e-8, verbose=1
        ),
        callbacks.ModelCheckpoint(
            save_path, monitor="val_accuracy",
            save_best_only=True, verbose=1, mode="max"
        )
    ]

    # ── Phase 1: Frozen backbone ──────────────────────────────────
    print(f"\n  ── Phase 1: Frozen backbone (30 epochs) ──")
    model.compile(
        optimizer = tf.keras.optimizers.Adam(1e-3),
        loss      = tf.keras.losses.BinaryCrossentropy(
                        label_smoothing=0.1),
        metrics   = ["accuracy"]
    )
    h1 = model.fit(
        X_tr, y_tr,
        validation_data = (X_v, y_v),
        epochs          = 30,
        batch_size      = BATCH_SIZE,
        callbacks       = cb,
        verbose         = 1
    )
    print(f"  Phase 1 best val accuracy: "
          f"{max(h1.history['val_accuracy'])*100:.2f}%")

    # ── Phase 2: Unfreeze top 50 layers ──────────────────────────
    print(f"\n  ── Phase 2: Fine-tuning top 50 layers (70 epochs) ──")
    for layer in model.layers[-50:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True

    model.compile(
        optimizer = tf.keras.optimizers.Adam(1e-5),
        loss      = tf.keras.losses.BinaryCrossentropy(
                        label_smoothing=0.1),
        metrics   = ["accuracy"]
    )
    h2 = model.fit(
        X_tr, y_tr,
        validation_data = (X_v, y_v),
        epochs          = 70,
        batch_size      = BATCH_SIZE,
        callbacks       = cb,
        verbose         = 1
    )
    print(f"  Phase 2 best val accuracy: "
          f"{max(h2.history['val_accuracy'])*100:.2f}%")

    # Combined history
    hist = {
        "accuracy"    : h1.history["accuracy"]     + h2.history["accuracy"],
        "val_accuracy": h1.history["val_accuracy"] + h2.history["val_accuracy"],
        "loss"        : h1.history["loss"]         + h2.history["loss"],
        "val_loss"    : h1.history["val_loss"]     + h2.history["val_loss"],
    }
    return hist


# ═══════════════════════════════════════════════════════════════════
# STEP 9 — TEST TIME AUGMENTATION (TTA)
#
# Predict same image 5 slightly different ways
# Average → more stable, +2-4% accuracy
# ═══════════════════════════════════════════════════════════════════

def predict_tta(model, X):
    p1 = model.predict(X,             verbose=0).ravel()
    p2 = model.predict(X[:,:,::-1,:], verbose=0).ravel()
    p3 = model.predict(np.clip(X+0.1,0,1), verbose=0).ravel()
    p4 = model.predict(np.clip(X-0.1,0,1), verbose=0).ravel()
    n  = np.random.normal(0,0.02,X.shape).astype(np.float32)
    p5 = model.predict(np.clip(X+n,0,1),   verbose=0).ravel()
    return (p1+p2+p3+p4+p5) / 5.0


# ═══════════════════════════════════════════════════════════════════
# STEP 10 — TRAIN ALL 3 ResNet MODELS
# ═══════════════════════════════════════════════════════════════════

results        = {}
trained_models = {}

model_builders = {
    "ResNet50"  : build_resnet50,
    "ResNet101" : build_resnet101,
    "ResNet152" : build_resnet152,
}

for name, builder in model_builders.items():
    print(f"\n{'█'*65}")
    print(f"  MODEL: {name}")
    print(f"{'█'*65}")

    model = builder()
    hist  = train_model(model, name, X_tr, y_tr_aug, X_v, y_v)

    # Evaluate with TTA
    probs    = predict_tta(model, X_te)
    y_pred   = (probs > 0.5).astype(int)
    test_acc = accuracy_score(y_te, y_pred)

    print(f"\n  ✓ {name} Test Accuracy (TTA): {test_acc*100:.2f}%")
    print(classification_report(
        y_te, y_pred, target_names=["Male","Female"]
    ))

    results[name]        = (hist, y_pred, probs, test_acc)
    trained_models[name] = model


# ═══════════════════════════════════════════════════════════════════
# STEP 11 — ENSEMBLE (average all 3 ResNets)
# ═══════════════════════════════════════════════════════════════════

print(f"\n{'█'*65}")
print(f"  ENSEMBLE — ResNet50 + ResNet101 + ResNet152")
print(f"{'█'*65}")

all_probs      = np.stack([results[n][2] for n in model_builders], axis=0)
ensemble_probs = np.mean(all_probs, axis=0)
y_pred_ens     = (ensemble_probs > 0.5).astype(int)
acc_ens        = accuracy_score(y_te, y_pred_ens)

print(f"\n  ✓ Ensemble Accuracy : {acc_ens*100:.2f}%")
print(classification_report(
    y_te, y_pred_ens, target_names=["Male","Female"]
))
results["Ensemble"] = (
    results["ResNet101"][0], y_pred_ens,
    ensemble_probs, acc_ens
)


# ═══════════════════════════════════════════════════════════════════
# STEP 12 — COMPARISON PLOTS
# ═══════════════════════════════════════════════════════════════════

print("\n[STEP 12] Generating comparison plots...")

n         = len(results)
fig       = plt.figure(figsize=(7*n, 16))
fig.patch.set_facecolor("#F8F9FA")
gs        = gridspec.GridSpec(3, n, figure=fig,
                               hspace=0.4, wspace=0.3)
best_name = max(results, key=lambda k: results[k][3])

colors = {
    "ResNet50" : "#2196F3",
    "ResNet101": "#4CAF50",
    "ResNet152": "#9C27B0",
    "Ensemble" : "#FF9800"
}

for col, (name, (hist, y_pred, _, acc)) in enumerate(results.items()):

    star = "  ⭐ BEST" if name == best_name else ""
    c    = colors.get(name, "#666666")

    # Row 0 — Confusion matrix
    ax0 = fig.add_subplot(gs[0, col])
    ConfusionMatrixDisplay(
        confusion_matrix(y_te, y_pred),
        display_labels=["Male","Female"]
    ).plot(ax=ax0, colorbar=False, cmap="Blues")
    ax0.set_title(
        f"{name}{star}\nTest Acc: {acc*100:.2f}%",
        fontsize=11, fontweight="bold", color=c
    )

    # Row 1 — Accuracy curve
    ax1 = fig.add_subplot(gs[1, col])
    ax1.plot(hist["accuracy"],     label="Train", lw=2, color=c)
    ax1.plot(hist["val_accuracy"], label="Val",
             lw=2, color=c, linestyle="--", alpha=0.7)
    ax1.axvline(x=30, color="red", linestyle=":",
                alpha=0.6, label="Fine-tune start")
    ax1.axhline(y=0.90, color="green", linestyle="--",
                alpha=0.4, label="90% target")
    ax1.set_title(f"{name} — Accuracy", fontweight="bold")
    ax1.set_ylim([0.4, 1.05])
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
    ax1.legend(fontsize=8); ax1.grid(alpha=0.3)

    # Mark best epoch
    best_ep = int(np.argmax(hist["val_accuracy"]))
    best_va = max(hist["val_accuracy"])
    ax1.annotate(
        f"Best: {best_va*100:.1f}%",
        xy=(best_ep, best_va),
        xytext=(best_ep+2, best_va-0.05),
        fontsize=8, color="red",
        arrowprops=dict(arrowstyle="->", color="red", lw=1)
    )

    # Row 2 — Loss curve
    ax2 = fig.add_subplot(gs[2, col])
    ax2.plot(hist["loss"],     label="Train", lw=2, color=c)
    ax2.plot(hist["val_loss"], label="Val",
             lw=2, color=c, linestyle="--", alpha=0.7)
    ax2.axvline(x=30, color="red", linestyle=":",
                alpha=0.6, label="Fine-tune start")
    ax2.set_title(f"{name} — Loss", fontweight="bold")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

plt.suptitle(
    "ResNet50 vs ResNet101 vs ResNet152 — Iris Gender Classification\n"
    "Techniques: Oversampling + Fine-tuning (2-phase) + TTA + Ensemble",
    fontsize=13, fontweight="bold", y=1.01
)

plot_path = os.path.join(OUT_DIR, "resnet_comparison.png")
plt.savefig(plot_path, dpi=300, bbox_inches="tight",
            facecolor=fig.get_facecolor())
print(f"  Saved → {plot_path}")
plt.show()


# ═══════════════════════════════════════════════════════════════════
# STEP 13 — TEST SINGLE IRIS IMAGE
#
# Load any strip from feature_ready/
# All 3 ResNets + TTA + Ensemble predict
# Show result with confidence
# ═══════════════════════════════════════════════════════════════════

def predict_single_image(img_path, trained_models):
    """
    Test any single iris strip image.
    Uses all 3 ResNets + TTA + Ensemble.
    Shows full visualization with confidence bars.
    """
    print(f"\n{'='*65}")
    print(f"  SINGLE IMAGE TEST")
    print(f"  Image : {img_path}")
    print(f"{'='*65}")

    # Load and preprocess — same as training
    img_orig = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img_orig is None:
        raise FileNotFoundError(f"Cannot read: {img_path}")

    img = cv2.resize(img_orig, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img = img.astype(np.float32) / 255.0
    inp = img[np.newaxis, ...]   # (1, 224, 224, 3)

    # Predict with each model + TTA
    all_probs  = []
    model_preds = {}

    print(f"\n  Predictions:")
    print(f"  {'Model':<15} {'Prob Female':>12} {'Prediction':>12} {'Confidence':>12}")
    print(f"  {'-'*55}")

    for name, model in trained_models.items():
        prob   = float(predict_tta(model, inp)[0])
        label  = "Female" if prob > 0.5 else "Male"
        conf   = prob if prob > 0.5 else 1 - prob
        print(f"  {name:<15} {prob*100:>11.1f}% {label:>12} {conf*100:>11.1f}%")
        all_probs.append(prob)
        model_preds[name] = (prob, label, conf)

    # Ensemble
    final_prob  = float(np.mean(all_probs))
    final_label = "Female" if final_prob > 0.5 else "Male"
    final_conf  = final_prob if final_prob > 0.5 else 1 - final_prob
    model_preds["Ensemble"] = (final_prob, final_label, final_conf)

    print(f"  {'-'*55}")
    print(f"  {'Ensemble':<15} {final_prob*100:>11.1f}% "
          f"{final_label:>12} {final_conf*100:>11.1f}%")
    print(f"\n  ► FINAL : {final_label}  ({final_conf*100:.1f}% confidence)")

    # ── Visualization ─────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 6))
    fig.patch.set_facecolor("#F8F9FA")
    gs  = gridspec.GridSpec(1, 3, figure=fig,
                             wspace=0.35, width_ratios=[1,1,1.2])

    # Panel 1 — original strip
    ax0 = fig.add_subplot(gs[0])
    ax0.imshow(img_orig, cmap="gray", aspect="auto")
    ax0.set_title("Input Iris Strip\n(from feature_ready/)",
                  fontsize=11, fontweight="bold")
    ax0.axis("off")

    # Panel 2 — preprocessed input to CNN
    ax1 = fig.add_subplot(gs[1])
    ax1.imshow(img[:,:,0], cmap="gray", aspect="auto")
    ax1.set_title(f"CNN Input\n(resized to {IMG_SIZE}×{IMG_SIZE})",
                  fontsize=11, fontweight="bold")
    ax1.axis("off")

    # Panel 3 — prediction bars
    ax2 = fig.add_subplot(gs[2])
    names_list = list(model_preds.keys())
    probs_list = [model_preds[n][0]*100 for n in names_list]
    bar_colors = []
    for n in names_list:
        p = model_preds[n][0]
        if n == "Ensemble":
            bar_colors.append("#FF9800")
        elif p > 0.5:
            bar_colors.append("#e05555")  # Female
        else:
            bar_colors.append("#4477cc")  # Male

    bars = ax2.barh(names_list, probs_list,
                    color=bar_colors, alpha=0.85,
                    edgecolor="white", linewidth=1.2)

    # Add value labels on bars
    for bar, prob in zip(bars, probs_list):
        ax2.text(
            min(prob + 1, 98), bar.get_y() + bar.get_height()/2,
            f"{prob:.1f}%", va="center", fontsize=9,
            fontweight="bold"
        )

    ax2.axvline(x=50, color="black", linestyle="--",
                alpha=0.5, linewidth=1.5)
    ax2.set_xlabel("Female Probability (%)", fontsize=10)
    ax2.set_title("Model Predictions\n← Male | Female →",
                  fontsize=11, fontweight="bold")
    ax2.set_xlim([0, 105])
    ax2.grid(axis="x", alpha=0.3)

    # Add legend patches
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#4477cc", label="Predicted Male"),
        Patch(facecolor="#e05555", label="Predicted Female"),
        Patch(facecolor="#FF9800", label="Ensemble"),
    ]
    ax2.legend(handles=legend_elements, loc="lower right", fontsize=8)

    # Title with result
    color  = "#e05555" if final_label == "Female" else "#4477cc"
    symbol = "♀" if final_label == "Female" else "♂"
    plt.suptitle(
        f"{symbol}  PREDICTION: {final_label.upper()}   "
        f"CONFIDENCE: {final_conf*100:.1f}%",
        fontsize=15, fontweight="bold", color=color,
        y=1.02
    )

    save_path = os.path.join(OUT_DIR, "single_image_test.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"\n  Saved → {save_path}")
    plt.show()

    return final_label, final_conf


# ── Find a test image automatically ──────────────────────────────
first_folder = sorted(
    [f for f in os.listdir(FEATURE_DIR)
     if os.path.isdir(os.path.join(FEATURE_DIR, f))],
    key=lambda x: int(x)
)[0]

TEST_IMAGE = os.path.join(
    FEATURE_DIR, first_folder,
    sorted(os.listdir(os.path.join(FEATURE_DIR, first_folder)))[0]
)

print(f"\n[STEP 13] Testing single image:")
print(f"  Auto-selected: {TEST_IMAGE}")
print(f"  (Change TEST_IMAGE variable to test any other image)")

predict_single_image(TEST_IMAGE, trained_models)


# ═══════════════════════════════════════════════════════════════════
# FINAL SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════════

print("\n" + "="*65)
print("  FINAL RESULTS SUMMARY")
print("="*65)
print(f"  {'Model':<15} {'Accuracy':>10} {'Layers':>8} {'Params':>12}")
print("  " + "-"*50)

layer_counts = {
    "ResNet50" : 50,  "ResNet101": 101,
    "ResNet152": 152, "Ensemble" : "3×"
}

for name, (*_, acc) in results.items():
    star   = " ⭐" if acc == max(r[3] for r in results.values()) else ""
    layers_n = layer_counts.get(name, "-")
    params = trained_models[name].count_params() \
             if name in trained_models else 0
    params_str = f"{params:,}" if params > 0 else "combined"
    print(f"  {name+star:<15} {acc*100:>9.2f}%"
          f" {str(layers_n):>8} {params_str:>12}")

print("="*65)
print(f"\n  Techniques used:")
print(f"    ✓ Oversampling    — Male images balanced to Female count")
print(f"    ✓ 6× Augmentation — train set only")
print(f"    ✓ 2-phase fine-tuning (frozen → unfrozen top 50 layers)")
print(f"    ✓ TTA             — 5 predictions averaged per image")
print(f"    ✓ Ensemble        — 3 ResNets averaged")
print(f"\n  Models saved → {OUT_DIR}/")
print(f"  Plots  saved → {OUT_DIR}/resnet_comparison.png")
print(f"  Test   saved → {OUT_DIR}/single_image_test.png")