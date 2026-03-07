"""
iris_svm.py — Iris Gender Classification
CNN Feature Extraction + SVM/MLP Ensemble
Run: python iris_svm.py
"""

import os, cv2, joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, ConfusionMatrixDisplay,
                              roc_auc_score, roc_curve)
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications import ResNet50V2, DenseNet121, DenseNet169
from tensorflow.keras import layers, models

# ══════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════
FEATURE_DIR  = "output/normalized"
EXCEL_PATH   = "METADATA.xlsx"
OUT_DIR      = "output/svm"
FEATURE_FILE = os.path.join(OUT_DIR, "deep_features.npz")
IMG_SIZE     = 224
BATCH_SIZE   = 32
SEED         = 42

os.makedirs(OUT_DIR, exist_ok=True)
tf.random.set_seed(SEED)
np.random.seed(SEED)
AUTO = tf.data.AUTOTUNE

# ══════════════════════════════════════════════
# PHASE 0 — LOAD LABELS
# ══════════════════════════════════════════════
print("\n" + "█"*55)
print("  PHASE 0 — LOADING LABELS")
print("█"*55)

df = pd.read_excel(EXCEL_PATH, header=None, nrows=705).head(704)
df.columns   = ["gender"]
df["folder"] = (df.index + 1).astype(str)
df["label"]  = (df["gender"].astype(str).str.strip().str.upper()
                .map({"M":0,"F":1,"MALE":0,"FEMALE":1}))
df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)
disk      = set(f for f in os.listdir(FEATURE_DIR)
                if os.path.isdir(os.path.join(FEATURE_DIR, f)))
df        = df[df["folder"].isin(disk)]
label_map = dict(zip(df["folder"], df["label"]))

print(f"  Usable subjects : {len(df)}")
print(f"  Male  : {(df['label']==0).sum()}")
print(f"  Female: {(df['label']==1).sum()}")

# ══════════════════════════════════════════════
# PHASE 1 — PREPROCESSING
# ══════════════════════════════════════════════
def preprocess(img_gray):
    clahe   = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8,8))
    img     = clahe.apply(img_gray)
    img     = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img_rgb.astype(np.float32) / 255.0

# ══════════════════════════════════════════════
# PHASE 2 — CNN FEATURE EXTRACTION
# ══════════════════════════════════════════════
print("\n" + "█"*55)
print("  PHASE 2 — CNN FEATURE EXTRACTION")
print("█"*55)

def build_extractor(backbone_fn, name):
    backbone = backbone_fn(include_top=False, weights="imagenet",
                           input_shape=(IMG_SIZE, IMG_SIZE, 3))
    backbone.trainable = False
    inp = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x   = backbone(inp, training=False)
    gap = layers.GlobalAveragePooling2D()(x)
    gmp = layers.GlobalMaxPooling2D()(x)
    out = layers.Concatenate()([gap, gmp])
    return models.Model(inp, out, name=name)

if os.path.exists(FEATURE_FILE):
    print(f"  Loading saved features from {FEATURE_FILE}...")
    data        = np.load(FEATURE_FILE)
    features    = data["features"]
    labels_all  = data["labels"]
    folders_all = data["folders"].tolist()
    print(f"  Loaded: {features.shape}")
else:
    print("  Building extractors (ResNet50V2 + DenseNet121 + DenseNet169)...")
    ext_res = build_extractor(ResNet50V2,  "resnet_ext")
    ext_121 = build_extractor(DenseNet121, "dn121_ext")
    ext_169 = build_extractor(DenseNet169, "dn169_ext")

    all_folders = sorted(df["folder"].tolist(),
                         key=lambda x: int(x) if x.isdigit() else x)

    print("\n  Loading all images...")
    all_imgs, all_labs, all_folds = [], [], []
    for folder in tqdm(all_folders, desc="  Folders"):
        fp = os.path.join(FEATURE_DIR, folder)
        for f in sorted(os.listdir(fp)):
            if not f.lower().endswith(".png"): continue
            img = cv2.imread(os.path.join(fp, f), cv2.IMREAD_GRAYSCALE)
            if img is None: continue
            all_imgs.append(preprocess(img))
            all_labs.append(label_map[folder])
            all_folds.append(folder)

    X_all = np.array(all_imgs, dtype=np.float32)
    print(f"  Total images loaded: {len(X_all)}")

    ds = (tf.data.Dataset.from_tensor_slices(X_all)
          .batch(BATCH_SIZE).prefetch(AUTO))

    print("\n  Extracting ResNet50V2 features...")
    f_res = ext_res.predict(ds, verbose=1)
    print("\n  Extracting DenseNet121 features...")
    f_121 = ext_121.predict(ds, verbose=1)
    print("\n  Extracting DenseNet169 features...")
    f_169 = ext_169.predict(ds, verbose=1)

    features    = np.concatenate([f_res, f_121, f_169], axis=1)
    labels_all  = np.array(all_labs)
    folders_all = all_folds

    print(f"\n  Combined feature size: {features.shape[1]} dims")
    print(f"  Saving to {FEATURE_FILE}...")
    np.savez(FEATURE_FILE, features=features,
             labels=labels_all, folders=np.array(folders_all))
    print(f"  Features saved ✅")

# ══════════════════════════════════════════════
# PHASE 3 — SUBJECT LEVEL SPLIT
# ══════════════════════════════════════════════
print("\n" + "█"*55)
print("  PHASE 3 — SUBJECT-LEVEL SPLIT")
print("█"*55)

unique_folders = sorted(list(set(folders_all)),
                        key=lambda x: int(x) if x.isdigit() else x)
subj_labels    = [label_map[f] for f in unique_folders]

train_folders, val_folders = train_test_split(
    unique_folders, test_size=0.15,
    random_state=SEED, stratify=subj_labels)

train_set = set(train_folders)
val_set   = set(val_folders)

train_idx = [i for i,f in enumerate(folders_all) if f in train_set]
val_idx   = [i for i,f in enumerate(folders_all) if f in val_set]

X_train = features[train_idx]
y_train = labels_all[train_idx]
X_val   = features[val_idx]
y_val   = labels_all[val_idx]

print(f"  Train: {len(X_train)} images ({len(train_folders)} subjects)")
print(f"  Val  : {len(X_val)} images ({len(val_folders)} subjects)")

# Scale features
print("\n  Scaling features (StandardScaler)...")
scaler  = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_val_sc   = scaler.transform(X_val)

# Save scaler
joblib.dump(scaler, os.path.join(OUT_DIR, "scaler.pkl"))
print(f"  Scaler saved → {OUT_DIR}/scaler.pkl")

# ══════════════════════════════════════════════
# PHASE 4 — TRAIN CLASSIFIERS
# ══════════════════════════════════════════════
print("\n" + "█"*55)
print("  PHASE 4 — TRAINING CLASSIFIERS")
print("█"*55)

results = {}

# ── SVM RBF ──
print("\n  [1/3] Training SVM (RBF kernel) C=10...")
svm_rbf = SVC(kernel="rbf", C=10, gamma="scale",
              probability=True, class_weight="balanced",
              random_state=SEED)
svm_rbf.fit(X_train_sc, y_train)
joblib.dump(svm_rbf, os.path.join(OUT_DIR, "svm_rbf.pkl"))
prob = svm_rbf.predict_proba(X_val_sc)[:,1]
acc  = accuracy_score(y_val, (prob>0.5).astype(int)) * 100
auc  = roc_auc_score(y_val, prob) * 100
results["SVM RBF"] = {"acc":acc, "auc":auc, "prob":prob}
print(f"  SVM RBF   → Accuracy: {acc:.2f}%  AUC: {auc:.2f}%  ✅ Saved")

# ── SVM Linear ──
print("\n  [2/3] Training SVM (Linear kernel) C=1...")
svm_lin = SVC(kernel="linear", C=1.0,
              probability=True, class_weight="balanced",
              random_state=SEED)
svm_lin.fit(X_train_sc, y_train)
joblib.dump(svm_lin, os.path.join(OUT_DIR, "svm_linear.pkl"))
prob = svm_lin.predict_proba(X_val_sc)[:,1]
acc  = accuracy_score(y_val, (prob>0.5).astype(int)) * 100
auc  = roc_auc_score(y_val, prob) * 100
results["SVM Linear"] = {"acc":acc, "auc":auc, "prob":prob}
print(f"  SVM Linear→ Accuracy: {acc:.2f}%  AUC: {auc:.2f}%  ✅ Saved")

# ── MLP ──
print("\n  [3/3] Training MLP (512-256-64)...")
mlp = MLPClassifier(hidden_layer_sizes=(512, 256, 64),
                    activation="relu", max_iter=500,
                    random_state=SEED, early_stopping=True,
                    validation_fraction=0.1, verbose=False)
mlp.fit(X_train_sc, y_train)
joblib.dump(mlp, os.path.join(OUT_DIR, "mlp.pkl"))
prob = mlp.predict_proba(X_val_sc)[:,1]
acc  = accuracy_score(y_val, (prob>0.5).astype(int)) * 100
auc  = roc_auc_score(y_val, prob) * 100
results["MLP"] = {"acc":acc, "auc":auc, "prob":prob}
print(f"  MLP       → Accuracy: {acc:.2f}%  AUC: {auc:.2f}%  ✅ Saved")

# ── Ensemble ──
print("\n  Computing ensemble (SVM RBF x0.5 + MLP x0.3 + SVM Lin x0.2)...")
ens_prob = (results["SVM RBF"]["prob"]    * 0.50 +
            results["MLP"]["prob"]         * 0.30 +
            results["SVM Linear"]["prob"]  * 0.20)

fpr_, tpr_, thr_ = roc_curve(y_val, ens_prob)
best_thr = float(thr_[np.argmax(tpr_ - fpr_)])
ens_pred = (ens_prob > best_thr).astype(int)
ens_acc  = accuracy_score(y_val, ens_pred) * 100
ens_auc  = roc_auc_score(y_val, ens_prob) * 100
results["ENSEMBLE"] = {"acc":ens_acc, "auc":ens_auc, "prob":ens_prob}
joblib.dump({"weights":[0.50,0.30,0.20], "threshold":best_thr},
            os.path.join(OUT_DIR, "ensemble_config.pkl"))
print(f"  ENSEMBLE  → Accuracy: {ens_acc:.2f}%  AUC: {ens_auc:.2f}%  ✅ Saved")

# ══════════════════════════════════════════════
# PHASE 5 — RESULTS + REPORT
# ══════════════════════════════════════════════
print("\n" + "█"*55)
print("  PHASE 5 — RESULTS & REPORT")
print("█"*55)

print(f"\n  {'Model':<14} {'Accuracy':>10} {'AUC':>10}")
print(f"  {'─'*38}")
for name, v in results.items():
    tag = "  ✅ TARGET!" if v["acc"]>=92 else ("  ← BEST" if name=="ENSEMBLE" else "")
    print(f"  {name:<14} {v['acc']:>9.2f}% {v['auc']:>9.2f}%{tag}")

print(f"\n── Classification Report (Ensemble, thr={best_thr:.3f}) ──")
print(classification_report(y_val, ens_pred, target_names=["Male","Female"]))

# ── Report image ──
colors = ["#2196F3","#4CAF50","#FF9800","#C44E52"]
names  = list(results.keys())
accs   = [v["acc"]  for v in results.values()]
aucs   = [v["auc"]  for v in results.values()]
probs  = [v["prob"] for v in results.values()]

fig = plt.figure(figsize=(22, 14))
fig.suptitle("Iris Gender Classification — CNN Features + SVM/MLP",
             fontsize=16, fontweight="bold")
gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35)

# Accuracy bar
ax0 = fig.add_subplot(gs[0,0])
ax0.bar(range(len(names)), accs, color=colors, edgecolor="black", width=0.5)
ax0.set_xticks(range(len(names)))
ax0.set_xticklabels(names, rotation=15, fontsize=9)
ax0.set_title("Accuracy (%)", fontweight="bold")
ax0.set_ylim(40, 110)
ax0.axhline(92, color="red", linestyle="--", lw=2, label="92% target")
ax0.legend(fontsize=9)
for i,v in enumerate(accs):
    ax0.text(i, v+1, f"{v:.1f}%", ha="center", fontsize=9,
             fontweight="bold", color="red" if v>=92 else "black")

# AUC bar
ax1 = fig.add_subplot(gs[0,1])
ax1.bar(range(len(names)), aucs, color=colors, edgecolor="black", width=0.5)
ax1.set_xticks(range(len(names)))
ax1.set_xticklabels(names, rotation=15, fontsize=9)
ax1.set_title("AUC (%)", fontweight="bold")
ax1.set_ylim(40, 110)
ax1.axhline(92, color="red", linestyle="--", lw=2, label="92% target")
ax1.legend(fontsize=9)
for i,v in enumerate(aucs):
    ax1.text(i, v+1, f"{v:.1f}%", ha="center", fontsize=9,
             fontweight="bold", color="red" if v>=92 else "black")

# Confusion matrix
ax2 = fig.add_subplot(gs[0,2])
cm  = confusion_matrix(y_val, ens_pred)
ConfusionMatrixDisplay(cm, display_labels=["Male","Female"]).plot(
    ax=ax2, colorbar=False, cmap="Blues")
ax2.set_title(f"Ensemble Confusion Matrix\nthr={best_thr:.3f}", fontweight="bold")

# ROC curves
ax3 = fig.add_subplot(gs[1,:2])
for (name, v), color in zip(results.items(), colors):
    fpr,tpr,_ = roc_curve(y_val, v["prob"])
    ax3.plot(fpr, tpr, color=color,
             lw=3.0 if name=="ENSEMBLE" else 1.5,
             linestyle="-" if name=="ENSEMBLE" else "--",
             label=f"{name}  AUC={v['auc']:.3f}")
ax3.plot([0,1],[0,1],"k:",lw=1,label="Random")
ax3.set_title("ROC Curves", fontweight="bold")
ax3.set_xlabel("False Positive Rate")
ax3.set_ylabel("True Positive Rate")
ax3.legend(loc="lower right", fontsize=9)
ax3.grid(alpha=0.3)

# Summary box
ax4 = fig.add_subplot(gs[1,2])
ax4.axis("off")
info = (
    f"Pipeline:\n\n"
    f"  Features:\n"
    f"  ResNet50V2  GAP+GMP\n"
    f"  DenseNet121 GAP+GMP\n"
    f"  DenseNet169 GAP+GMP\n"
    f"  Total: {features.shape[1]} dims\n\n"
    f"  Preprocessing:\n"
    f"  Gray CLAHE clip=5.0\n\n"
    f"  Saved Models:\n"
    f"  svm_rbf.pkl\n"
    f"  svm_linear.pkl\n"
    f"  mlp.pkl\n"
    f"  scaler.pkl\n\n"
    f"  Best: {max(accs):.2f}%"
)
ax4.text(0.05, 0.97, info, transform=ax4.transAxes,
         fontsize=10, verticalalignment="top", fontfamily="monospace",
         bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

report_path = os.path.join(OUT_DIR, "svm_report.png")
plt.savefig(report_path, dpi=150, bbox_inches="tight")
plt.close()

# Save results CSV
pd.DataFrame([
    {"Model": n, "Accuracy": f"{v['acc']:.2f}%", "AUC": f"{v['auc']:.2f}%"}
    for n, v in results.items()
]).to_csv(os.path.join(OUT_DIR, "results.csv"), index=False)

print(f"\n  Saved to output/svm/:")
print(f"    svm_rbf.pkl        ← SVM RBF model")
print(f"    svm_linear.pkl     ← SVM Linear model")
print(f"    mlp.pkl            ← MLP model")
print(f"    scaler.pkl         ← feature scaler")
print(f"    ensemble_config.pkl← ensemble weights + threshold")
print(f"    deep_features.npz  ← extracted features")
print(f"    svm_report.png     ← results report")
print(f"    results.csv        ← accuracy table")

print("\n" + "█"*55)
print("  DONE")
print("█"*55)
print(f"\n  Best Accuracy : {max(accs):.2f}%")
print(f"  Best AUC      : {max(aucs):.2f}%")