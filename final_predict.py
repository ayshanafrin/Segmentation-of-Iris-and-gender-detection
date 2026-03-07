"""
predict.py — Iris Gender Prediction
Uses all 6 trained models from iris_train_final.py

Usage:
  # Single image
  python predict.py --input output/normalized/1/L1.png

  # All images of one subject
  python predict.py --subject 1

  # Batch predict all subjects
  python predict.py --all
"""

import os, cv2, argparse
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════
FEATURE_DIR = "output/normalized"
EXCEL_PATH  = "METADATA.xlsx"
MODEL_DIR   = "output/final_model"
IMG_SIZE    = 224
BATCH_SIZE  = 16

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# ══════════════════════════════════════════════
# LOAD LABELS
# ══════════════════════════════════════════════
def load_label_map():
    df = pd.read_excel(EXCEL_PATH, header=None, nrows=705).head(704)
    df.columns   = ["gender"]
    df["folder"] = (df.index + 1).astype(str)
    df["label"]  = (df["gender"].astype(str).str.strip().str.upper()
                    .map({"M":0,"F":1,"MALE":0,"FEMALE":1}))
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    # Additional Male subjects
    disk = set(f for f in os.listdir(FEATURE_DIR)
               if os.path.isdir(os.path.join(FEATURE_DIR, f)))
    extra_rows = []
    for fid in range(705, 735):
        folder = str(fid)
        if folder in disk:
            extra_rows.append({"folder": folder, "label": 0})
    if extra_rows:
        df = pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)

    return dict(zip(df["folder"], df["label"]))

# ══════════════════════════════════════════════
# GABOR SETUP
# ══════════════════════════════════════════════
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

def gabor_features(img_gray):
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
    resized   = cv2.resize(img_gray, (IMG_SIZE, IMG_SIZE))
    responses = [np.abs(cv2.filter2D(resized.astype(np.float32), -1, k))
                 for k in GABOR_KERNELS]
    energy    = np.max(responses, axis=0)
    mn, mx    = energy.min(), energy.max()
    return ((energy - mn) / (mx - mn + 1e-6)).astype(np.float32)

def preprocess_rgb(img_gray):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    img   = clahe.apply(img_gray)
    img   = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img   = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img.astype(np.float32) / 255.0

def preprocess_4ch(img_gray):
    rgb = preprocess_rgb(img_gray)
    gab = gabor_energy_map(img_gray)[..., np.newaxis]
    return np.concatenate([rgb, gab], axis=2)

# ══════════════════════════════════════════════
# LOAD MODELS
# ══════════════════════════════════════════════
print("Loading models...")

models_cnn = {}
for name in ["resnet50v2", "densenet121", "densenet169", "efficientnetv2-s"]:
    path = os.path.join(MODEL_DIR, name, f"{name}_final.keras")
    if os.path.exists(path):
        models_cnn[name] = tf.keras.models.load_model(path)
        print(f"  ✅ {name}")
    else:
        print(f"  ❌ {name} not found — skipping")

gabor_mlp = None
path_gmlp = os.path.join(MODEL_DIR, "gabor_mlp_final.keras")
if os.path.exists(path_gmlp):
    gabor_mlp = tf.keras.models.load_model(path_gmlp)
    print(f"  ✅ gabor_mlp")
else:
    print(f"  ❌ gabor_mlp not found — skipping")

cnn_4ch = None
path_4ch = os.path.join(MODEL_DIR, "cnn_4ch_final.keras")
if os.path.exists(path_4ch):
    cnn_4ch = tf.keras.models.load_model(path_4ch)
    print(f"  ✅ cnn_4ch")
else:
    print(f"  ❌ cnn_4ch not found — skipping")

# Load scaler for Gabor features
# Fit a dummy scaler — will be replaced by saved one if available
scaler_path = os.path.join(MODEL_DIR, "gabor_scaler.pkl")
if os.path.exists(scaler_path):
    scaler = joblib.load(scaler_path)
    print(f"  ✅ gabor_scaler")
else:
    scaler = None
    print(f"  ⚠️  gabor_scaler not found — Gabor MLP predictions may be off")

print(f"\n  Loaded {len(models_cnn)} CNN models + "
      f"{'Gabor MLP' if gabor_mlp else ''} + "
      f"{'RGB+Gabor CNN' if cnn_4ch else ''}")

# ══════════════════════════════════════════════
# PREDICT ONE IMAGE
# ══════════════════════════════════════════════
def predict_image(img_gray):
    """
    Returns:
      prob     : ensemble probability (0=Male, 1=Female)
      gender   : 'Male' or 'Female'
      score    : confidence %
      per_model: dict of individual model probs
    """
    rgb  = preprocess_rgb(img_gray)[np.newaxis]   # (1,224,224,3)
    ch4  = preprocess_4ch(img_gray)[np.newaxis]   # (1,224,224,4)
    gab  = gabor_features(img_gray)[np.newaxis]   # (1,192)
    if scaler is not None:
        gab = scaler.transform(gab)

    probs      = []
    per_model  = {}

    for name, model in models_cnn.items():
        p = float(model.predict(rgb, verbose=0).ravel()[0])
        probs.append(p)
        per_model[name] = p

    if gabor_mlp is not None:
        p = float(gabor_mlp.predict(gab, verbose=0).ravel()[0])
        probs.append(p)
        per_model["gabor_mlp"] = p

    if cnn_4ch is not None:
        p = float(cnn_4ch.predict(ch4, verbose=0).ravel()[0])
        probs.append(p)
        per_model["gabor_cnn"] = p

    # Simple average ensemble
    prob   = float(np.mean(probs))
    gender = "Female" if prob > 0.5 else "Male"
    score  = prob if gender == "Female" else (1 - prob)
    score  = round(score * 100, 2)

    return prob, gender, score, per_model

# ══════════════════════════════════════════════
# PREDICT SUBJECT (all images → vote)
# ══════════════════════════════════════════════
def predict_subject(folder):
    """
    Predict gender for all images of a subject
    then average → final decision
    """
    fp = os.path.join(FEATURE_DIR, folder)
    if not os.path.isdir(fp):
        print(f"  Folder not found: {fp}")
        return None

    image_files = sorted([f for f in os.listdir(fp)
                          if f.lower().endswith(".png")])
    if not image_files:
        print(f"  No images found in {fp}")
        return None

    all_probs = []
    print(f"\n  Images found: {image_files}")

    for fname in image_files:
        img = cv2.imread(os.path.join(fp, fname), cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        prob, gender, score, _ = predict_image(img)
        all_probs.append(prob)
        print(f"    {fname:<10} → {gender:<8}  confidence: {score:.1f}%")

    avg_prob = float(np.mean(all_probs))
    gender   = "Female" if avg_prob > 0.5 else "Male"
    score    = avg_prob if gender=="Female" else (1-avg_prob)
    score    = round(score * 100, 2)

    return avg_prob, gender, score

# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════
parser = argparse.ArgumentParser(description="Iris Gender Prediction")
parser.add_argument("--input",   type=str, help="Path to single iris image")
parser.add_argument("--subject", type=str, help="Subject folder number")
parser.add_argument("--all",     action="store_true",
                    help="Predict all subjects and report accuracy")
args = parser.parse_args()

label_map = load_label_map()

# ── Single image ──
if args.input:
    img = cv2.imread(args.input, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"❌ Could not read image: {args.input}")
        exit(1)

    prob, gender, score, per_model = predict_image(img)

    # Try to get actual label from folder name
    parts  = args.input.replace("\\","/").split("/")
    folder = None
    for p in parts:
        if p.isdigit():
            folder = p
            break
    actual = None
    if folder and folder in label_map:
        actual = "Female" if label_map[folder]==1 else "Male"

    print("\n" + "═"*50)
    print("  IRIS GENDER PREDICTION")
    print("═"*50)
    if actual:
        correct = "✅ CORRECT" if actual==gender else "❌ WRONG"
        print(f"  Actual          : {actual}")
        print(f"  Predicted       : {gender}   {correct}")
    else:
        print(f"  Predicted       : {gender}")
    print(f"  Confidence      : {score:.2f}%")
    print(f"  Raw probability : {prob:.4f}  (>0.5 = Female)")
    print("─"*50)
    print("  Per-model breakdown:")
    for mname, mp in per_model.items():
        mg = "Female" if mp>0.5 else "Male"
        print(f"    {mname:<22} : {mg:<8} ({mp:.3f})")
    print("═"*50)

# ── Subject (all images → vote) ──
elif args.subject:
    folder = args.subject
    actual = None
    if folder in label_map:
        actual = "Female" if label_map[folder]==1 else "Male"

    print(f"\n{'═'*50}")
    print(f"  SUBJECT {folder} PREDICTION")
    print(f"{'═'*50}")
    if actual:
        print(f"  Actual label : {actual}")

    result = predict_subject(folder)
    if result:
        avg_prob, gender, score = result
        correct = ""
        if actual:
            correct = "✅ CORRECT" if actual==gender else "❌ WRONG"
        print(f"\n  {'─'*46}")
        print(f"  FINAL DECISION  : {gender}   {correct}")
        print(f"  Confidence      : {score:.2f}%")
        print(f"  Avg probability : {avg_prob:.4f}")
        print(f"{'═'*50}")

# ── All subjects ──
elif args.all:
    print("\n  Predicting all subjects...")
    folders = sorted([f for f in os.listdir(FEATURE_DIR)
                      if os.path.isdir(os.path.join(FEATURE_DIR, f))],
                     key=lambda x: int(x) if x.isdigit() else x)

    correct = 0
    total   = 0
    results = []

    for folder in folders:
        if folder not in label_map: continue
        result = predict_subject(folder)
        if result is None: continue
        avg_prob, gender, score = result
        actual  = "Female" if label_map[folder]==1 else "Male"
        is_corr = gender == actual
        correct += int(is_corr)
        total   += 1
        results.append({
            "Subject": folder,
            "Actual":  actual,
            "Predicted": gender,
            "Confidence": f"{score:.1f}%",
            "Correct": "✅" if is_corr else "❌"
        })

    acc = correct / total * 100 if total > 0 else 0
    print(f"\n{'═'*50}")
    print(f"  FINAL ACCURACY : {acc:.2f}%  ({correct}/{total})")
    print(f"{'═'*50}")

    pd.DataFrame(results).to_csv(
        os.path.join(MODEL_DIR, "all_predictions.csv"), index=False)
    print(f"  Saved → {MODEL_DIR}/all_predictions.csv")

else:
    print("\nUsage examples:")
    print("  python predict.py --input output/normalized/1/L1.png")
    print("  python predict.py --subject 1")
    print("  python predict.py --all")