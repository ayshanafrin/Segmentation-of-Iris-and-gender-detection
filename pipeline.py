"""
pipeline.py
════════════════════════════════════════════════════════
Complete pipeline: Raw iris image → Normalize → Predict

NO training needed — uses saved models only.

SAVED MODEL PATHS:
  Segmentation model : output/models/attention_unet_best.keras
  ResNet50V2         : output/final_model/resnet50v2/resnet50v2_final.keras
  DenseNet121        : output/final_model/densenet121/densenet121_final.keras
  DenseNet169        : output/final_model/densenet169/densenet169_final.keras
  EfficientNetV2S    : output/final_model/efficientnetv2-s/efficientnetv2-s_final.keras
  Gabor MLP          : output/final_model/gabor_mlp_final.keras
  RGB+Gabor CNN      : output/final_model/cnn_4ch_final.keras
  Gabor Scaler       : output/final_model/gabor_scaler.pkl
  Ensemble weights   : output/final_model/ensemble_weights.npy
  Best threshold     : output/final_model/best_threshold.npy

USAGE:
  # Predict one raw image
  python pipeline.py --input /path/to/raw/iris.jpg

  # Predict all images of one subject (voting)
  python pipeline.py --subject 5

  # Predict all subjects → accuracy report
  python pipeline.py --all
════════════════════════════════════════════════════════
"""

import os, cv2, argparse
from tqdm import tqdm
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import warnings
warnings.filterwarnings("ignore")

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# ══════════════════════════════════════════════
# CONFIG — change these paths if needed
# ══════════════════════════════════════════════
BASE          = "/home/labadmin/Rahilafiroz/Aysha/iris/code"
ORIGINAL_PATH = "/home/labadmin/Rahilafiroz/Aysha/iris/IrisImage"
MASK_PATH     = "/home/labadmin/Rahilafiroz/Aysha/iris/P1_Mask/P1_mask"
EXCEL_PATH    = os.path.join(BASE, "METADATA.xlsx")

OUT_NORM      = os.path.join(BASE, "output/normalized")
OUT_FEATURE   = os.path.join(BASE, "output/feature_ready")
OUT_MODEL     = os.path.join(BASE, "output/final_model")
SEG_MODEL     = os.path.join(BASE, "output/models/attention_unet_best.keras")

# ── Saved model paths ──
MODEL_PATHS = {
    "resnet50v2"      : os.path.join(OUT_MODEL, "resnet50v2",
                                     "resnet50v2_final.keras"),
    "densenet121"     : os.path.join(OUT_MODEL, "densenet121",
                                     "densenet121_final.keras"),
    "densenet169"     : os.path.join(OUT_MODEL, "densenet169",
                                     "densenet169_final.keras"),
    "efficientnetv2-s": os.path.join(OUT_MODEL, "efficientnetv2-s",
                                     "efficientnetv2-s_final.keras"),
    "gabor_mlp"       : os.path.join(OUT_MODEL, "gabor_mlp_final.keras"),
    "gabor_cnn"       : os.path.join(OUT_MODEL, "cnn_4ch_final.keras"),
}
SCALER_PATH    = os.path.join(OUT_MODEL, "gabor_scaler.pkl")
WEIGHTS_PATH   = os.path.join(OUT_MODEL, "ensemble_weights.npy")
THRESHOLD_PATH = os.path.join(OUT_MODEL, "best_threshold.npy")

IMG_SIZE     = 128
RADIAL_RES   = 128
ANGULAR_RES  = 720
CNN_SIZE     = 224
BATCH_SIZE   = 16
SEED         = 42

# ══════════════════════════════════════════════
# CUSTOM LAYERS (needed to load cnn_4ch model)
# ══════════════════════════════════════════════
class SliceRGB(tf.keras.layers.Layer):
    def call(self, x): return x[..., :3]
    def get_config(self): return super().get_config()

class SliceGab(tf.keras.layers.Layer):
    def call(self, x): return x[..., 3:4]
    def get_config(self): return super().get_config()

# ══════════════════════════════════════════════
# STEP 1 — NORMALIZATION
# ══════════════════════════════════════════════
_seg_model = None

def get_seg_model():
    global _seg_model
    if _seg_model is None:
        print("  Loading segmentation model...")
        from models.model_attention_unet import dice_coef, iou_coef
        _seg_model = tf.keras.models.load_model(
            SEG_MODEL,
            custom_objects={"dice_coef": dice_coef, "iou_coef": iou_coef},
            compile=False)
        print("  ✅ Segmentation model loaded")
    return _seg_model

def get_mask(image, folder=None, base=None):
    """Try mask file first, else use segmentation model"""
    if folder and base:
        for ext in [".png", ".jpg", ".jpeg"]:
            p = os.path.join(MASK_PATH, folder, base + ext)
            if os.path.exists(p):
                mask = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                mask = cv2.resize(mask, (image.shape[1], image.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)
                return (mask > 127).astype(np.uint8) * 255
    m   = get_seg_model()
    inp = np.expand_dims(
              cv2.resize(image, (IMG_SIZE, IMG_SIZE)) / 255.0, axis=0)
    pred = m.predict(inp, verbose=0)[0]
    mask = (pred > 0.5).astype(np.uint8).squeeze()
    return cv2.resize(mask, (image.shape[1], image.shape[0]),
                      interpolation=cv2.INTER_NEAREST) * 255

def crop_region(image, mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise ValueError("Empty mask — no iris pixels")
    cx = int(np.mean(xs)); cy = int(np.mean(ys))
    iris_r = int(np.max(np.sqrt((xs-cx)**2 + (ys-cy)**2)))
    r  = int(iris_r * 1.3)
    x1 = max(cx-r,0); y1 = max(cy-r,0)
    x2 = min(cx+r, image.shape[1])
    y2 = min(cy+r, image.shape[0])
    return image[y1:y2, x1:x2], \
           (mask[y1:y2, x1:x2] > 127).astype(np.uint8)*255

def remove_reflection(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    refl = cv2.inRange(gray, 200, 255)
    refl = cv2.dilate(refl, np.ones((5,5), np.uint8), iterations=2)
    return cv2.inpaint(image, refl, 5, cv2.INPAINT_TELEA)

def enhance_iris(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    enh  = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8,8)).apply(gray)
    return cv2.filter2D(enh, -1, np.array([[0,-1,0],[-1,5,-1],[0,-1,0]]))

def detect_boundary(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8),
                                   cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No contours in mask")
    largest         = max(contours, key=cv2.contourArea)
    (cx,cy), iris_r = cv2.minEnclosingCircle(largest)
    cx,cy,iris_r    = int(cx), int(cy), int(iris_r)
    return cx, cy, iris_r, int(iris_r*0.35)

def cut_iris_ring(enhanced, cx, cy, iris_r, pupil_r):
    outer = np.zeros_like(enhanced)
    inner = np.zeros_like(enhanced)
    cv2.circle(outer, (cx,cy), iris_r,  255, -1)
    cv2.circle(inner, (cx,cy), pupil_r, 255, -1)
    ring = cv2.subtract(outer, inner)
    return cv2.bitwise_and(enhanced, enhanced, mask=ring)

def daugman_normalize(img, cx, cy, r_pupil, r_iris):
    r     = np.linspace(0, 1, RADIAL_RES)[:, np.newaxis]
    theta = np.linspace(0, 2*np.pi, ANGULAR_RES)[np.newaxis, :]
    xs = np.clip(((1-r)*(cx+r_pupil*np.cos(theta)) +
                    r  *(cx+r_iris *np.cos(theta))).astype(int),
                 0, img.shape[1]-1)
    ys = np.clip(((1-r)*(cy+r_pupil*np.sin(theta)) +
                    r  *(cy+r_iris *np.sin(theta))).astype(int),
                 0, img.shape[0]-1)
    return img[ys, xs]

def build_feature_ready(normalized):
    n     = normalized.astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(4,2)).apply(n)
    blur  = cv2.GaussianBlur(clahe, (0,0), sigmaX=1.2)
    sharp = cv2.addWeighted(clahe, 2.5, blur, -1.5, 0)
    def gabor(img, theta):
        k = cv2.getGaborKernel((21,21), 3.0, theta, 6.0, 0.5, 0,
                               ktype=cv2.CV_32F)
        return cv2.filter2D(img.astype(np.float32), cv2.CV_32F, k)
    gmax = np.maximum(np.maximum(np.abs(gabor(sharp,0)),
                                  np.abs(gabor(sharp,np.pi/2))),
                       np.abs(gabor(sharp,np.pi/4)))
    gn   = cv2.normalize(gmax,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
    bl   = cv2.addWeighted(sharp, 0.60, gn, 0.40, 0)
    hb   = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]], dtype=np.float32)
    return np.clip(cv2.filter2D(bl,-1,hb),0,255).astype(np.uint8)

def normalize_image(img_path, folder=None, base=None, save=True):
    """
    Raw image → Daugman normalized strip (128×720)
    Saves to output/normalized/folder/base.png if save=True
    Returns: (normalized, feature_ready) numpy arrays
    """
    image = cv2.imread(img_path)
    if image is None:
        raise FileNotFoundError(f"Cannot read: {img_path}")

    mask             = get_mask(image, folder, base)
    crop_img, crop_m = crop_region(image, mask)
    iris             = cv2.bitwise_and(crop_img,
                           cv2.merge([crop_m, crop_m, crop_m]))
    clean            = remove_reflection(iris)
    enhanced         = enhance_iris(clean)
    cx,cy,iris_r,pupil_r = detect_boundary(crop_m)
    ring             = cut_iris_ring(enhanced, cx, cy, iris_r, pupil_r)
    normalized       = daugman_normalize(ring, cx, cy, pupil_r, iris_r)
    feat_ready       = build_feature_ready(normalized)

    if save and folder and base:
        for out_dir, img_out in [
            (os.path.join(OUT_NORM,    folder), normalized),
            (os.path.join(OUT_FEATURE, folder), feat_ready),
        ]:
            os.makedirs(out_dir, exist_ok=True)
            cv2.imwrite(os.path.join(out_dir, base+".png"), img_out)

    return normalized, feat_ready

# ══════════════════════════════════════════════
# STEP 2 — GABOR FEATURE EXTRACTION
# ══════════════════════════════════════════════
def build_gabor_kernels():
    kernels = []
    for theta in np.linspace(0, np.pi, 8, endpoint=False):
        for sigma in [2, 4]:
            for freq in [0.1, 0.25]:
                k = cv2.getGaborKernel((21,21), sigma=sigma, theta=theta,
                    lambd=1.0/freq, gamma=0.5, psi=0, ktype=cv2.CV_32F)
                k /= k.sum() + 1e-6
                kernels.append(k)
    return kernels

GABOR_KERNELS = build_gabor_kernels()

def gabor_features(img_gray):
    h, w  = img_gray.shape
    feats = []
    for zone in [img_gray[:,:w//3],
                 img_gray[:,w//3:2*w//3],
                 img_gray[:,2*w//3:]]:
        for k in GABOR_KERNELS:
            e = cv2.filter2D(zone.astype(np.float32), -1, k) ** 2
            feats += [e.mean(), e.std()]
    return np.array(feats, dtype=np.float32)

def gabor_energy_map(img_gray):
    r   = cv2.resize(img_gray, (CNN_SIZE, CNN_SIZE))
    res = [np.abs(cv2.filter2D(r.astype(np.float32), -1, k))
           for k in GABOR_KERNELS]
    e   = np.max(res, axis=0)
    return ((e-e.min())/(e.max()-e.min()+1e-6)).astype(np.float32)

def preprocess_rgb(img_gray):
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(img_gray)
    img = cv2.resize(img, (CNN_SIZE, CNN_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img.astype(np.float32) / 255.0

def preprocess_4ch(img_gray):
    return np.concatenate([preprocess_rgb(img_gray),
                           gabor_energy_map(img_gray)[...,np.newaxis]],
                          axis=2)

# ══════════════════════════════════════════════
# STEP 3 — LOAD SAVED MODELS
# ══════════════════════════════════════════════
_models    = {}
_scaler    = None
_weights   = None
_threshold = 0.5
_names     = []

def load_saved_models():
    global _models, _scaler, _weights, _threshold, _names

    print("\n" + "═"*55)
    print("  LOADING SAVED MODELS")
    print("═"*55)

    custom_objs = {"SliceRGB": SliceRGB, "SliceGab": SliceGab}

    # Enable unsafe deserialization for models saved with Lambda layers
    tf.keras.config.enable_unsafe_deserialization()

    for name, path in MODEL_PATHS.items():
        if os.path.exists(path):
            _models[name] = tf.keras.models.load_model(
                path,
                custom_objects=custom_objs,
                compile=False)
            print(f"  ✅ {name:<22} {path}")
        else:
            print(f"  ❌ {name:<22} NOT FOUND: {path}")

    if os.path.exists(SCALER_PATH):
        _scaler = joblib.load(SCALER_PATH)
        print(f"  ✅ gabor_scaler       {SCALER_PATH}")
    else:
        print(f"  ⚠️  gabor_scaler not found — Gabor MLP may be off")

    if os.path.exists(WEIGHTS_PATH):
        _weights = np.load(WEIGHTS_PATH)
        print(f"  ✅ ensemble_weights   {WEIGHTS_PATH}")
    else:
        print(f"  ⚠️  ensemble_weights not found — using equal weights")

    if os.path.exists(THRESHOLD_PATH):
        _threshold = float(np.load(THRESHOLD_PATH)[0])
        print(f"  ✅ best_threshold     {THRESHOLD_PATH}  ({_threshold:.4f})")
    else:
        print(f"  ⚠️  threshold not found — using 0.5")

    _names = list(_models.keys())
    print(f"\n  Loaded {len(_models)}/6 models")
    print("═"*55)

# ══════════════════════════════════════════════
# STEP 4 — PREDICT
# ══════════════════════════════════════════════
def predict_strip(img_gray):
    """
    Predict from normalized iris strip.
    Returns: (prob, gender, confidence%, per_model_dict)
    """
    rgb = preprocess_rgb(img_gray)[np.newaxis]   # (1,224,224,3)
    ch4 = preprocess_4ch(img_gray)[np.newaxis]   # (1,224,224,4)
    gab = gabor_features(img_gray)[np.newaxis]   # (1,192)
    if _scaler is not None:
        gab = _scaler.transform(gab)

    probs     = []
    per_model = {}

    for name in _names:
        if name not in _models: continue
        m = _models[name]
        if   name == "gabor_mlp": inp = gab
        elif name == "gabor_cnn": inp = ch4
        else:                     inp = rgb
        p = float(m.predict(inp, verbose=0).ravel()[0])
        probs.append(p)
        per_model[name] = p

    if _weights is not None and len(_weights) == len(probs):
        w    = np.abs(_weights) / (np.abs(_weights).sum() + 1e-9)
        prob = float(sum(w[i]*probs[i] for i in range(len(probs))))
    else:
        prob = float(np.mean(probs))

    gender = "Female" if prob > _threshold else "Male"
    score  = prob if gender=="Female" else (1-prob)
    return prob, gender, round(score*100, 2), per_model

def predict_raw(img_path, folder=None, base=None):
    """
    Full pipeline: raw image → normalize → predict
    Skips normalization if strip already exists
    """
    norm_path = None
    if folder and base:
        norm_path = os.path.join(OUT_NORM, folder, base+".png")

    if norm_path and os.path.exists(norm_path):
        print(f"  Using saved strip: {norm_path}")
        img = cv2.imread(norm_path, cv2.IMREAD_GRAYSCALE)
    else:
        print(f"  Normalizing image...")
        img, _ = normalize_image(img_path, folder, base, save=True)

    return predict_strip(img)

def predict_subject(folder, label_map=None):
    """
    All images of subject → average probabilities → vote
    Auto-normalizes if strips not found
    """
    norm_dir = os.path.join(OUT_NORM, folder)

    # If no normalized strips → normalize from original
    if not os.path.isdir(norm_dir) or not os.listdir(norm_dir):
        orig_dir = os.path.join(ORIGINAL_PATH, folder)
        if os.path.isdir(orig_dir):
            print(f"  Normalizing subject {folder}...")
            for fname in sorted(os.listdir(orig_dir)):
                base, ext = os.path.splitext(fname)
                if ext.lower() not in [".jpg",".jpeg",".png"]: continue
                try:
                    normalize_image(os.path.join(orig_dir,fname),
                                    folder, base, save=True)
                except Exception as e:
                    print(f"  ⚠️  {fname}: {e}")

    images = sorted([f for f in os.listdir(norm_dir)
                     if f.lower().endswith(".png")])
    if not images:
        return None

    all_probs = []
    print(f"\n  Subject {folder} — {len(images)} images:")
    for fname in images:
        img = cv2.imread(os.path.join(norm_dir, fname),
                         cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        prob, gender, score, _ = predict_strip(img)
        all_probs.append(prob)
        print(f"    {fname:<10} → {gender:<8}  {score:.1f}%")

    avg_prob = float(np.mean(all_probs))
    gender   = "Female" if avg_prob > _threshold else "Male"
    score    = avg_prob if gender=="Female" else (1-avg_prob)
    return avg_prob, gender, round(score*100, 2)

# ══════════════════════════════════════════════
# LABEL MAP
# ══════════════════════════════════════════════
def load_label_map():
    df = pd.read_excel(EXCEL_PATH, header=None, nrows=705).head(704)
    df.columns   = ["gender"]
    df["folder"] = (df.index+1).astype(str)
    df["label"]  = (df["gender"].astype(str).str.strip().str.upper()
                    .map({"M":0,"F":1,"MALE":0,"FEMALE":1}))
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    extra = []
    for fid in range(705, 735):
        folder = str(fid)
        if os.path.isdir(os.path.join(OUT_NORM, folder)):
            extra.append({"folder": folder, "label": 0})
    if extra:
        df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
    return dict(zip(df["folder"], df["label"]))

# ══════════════════════════════════════════════
# PRINT RESULTS
# ══════════════════════════════════════════════
def print_result(prob, gender, score, per_model, actual=None):
    print("\n" + "═"*55)
    print("  IRIS GENDER PREDICTION RESULT")
    print("═"*55)
    if actual:
        correct = "✅ CORRECT" if actual==gender else "❌ WRONG"
        print(f"  Actual          : {actual}")
        print(f"  Predicted       : {gender}   {correct}")
    else:
        print(f"  Predicted       : {gender}")
    print(f"  Confidence      : {score:.2f}%")
    print(f"  Raw probability : {prob:.4f}  (>{_threshold:.4f} = Female)")
    print("─"*55)
    print("  Per-model breakdown:")
    for mn, mp in per_model.items():
        mg  = "Female" if mp>_threshold else "Male"
        bar = "█" * int(mp*20)
        print(f"    {mn:<22}: {mg:<8} {mp:.3f}  {bar}")
    print("═"*55)

# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "█"*55)
    print("  IRIS GENDER PREDICTION PIPELINE")
    print("█"*55)
    print("\n  Saved model paths:")
    for name, path in MODEL_PATHS.items():
        status = "✅" if os.path.exists(path) else "❌"
        print(f"  {status} {name:<22}: {path}")
    print(f"  {'✅' if os.path.exists(SCALER_PATH) else '❌'} "
          f"{'gabor_scaler':<22}: {SCALER_PATH}")
    print(f"  {'✅' if os.path.exists(WEIGHTS_PATH) else '❌'} "
          f"{'ensemble_weights':<22}: {WEIGHTS_PATH}")
    print(f"  {'✅' if os.path.exists(THRESHOLD_PATH) else '❌'} "
          f"{'best_threshold':<22}: {THRESHOLD_PATH}")

    parser = argparse.ArgumentParser(
        description="Iris Gender Prediction Pipeline")
    parser.add_argument("--input",   type=str,
        help="Path to raw OR normalized iris image")
    parser.add_argument("--subject", type=str,
        help="Subject folder number (predicts all images + votes)")
    parser.add_argument("--all",     action="store_true",
        help="Predict all subjects → accuracy report")
    args = parser.parse_args()

    label_map = load_label_map()
    load_saved_models()

    # ── Single image ──
    if args.input:
        parts  = args.input.replace("\\","/").split("/")
        folder = next((p for p in parts if p.isdigit()), None)
        base   = os.path.splitext(os.path.basename(args.input))[0]
        actual = None
        if folder and folder in label_map:
            actual = "Female" if label_map[folder]==1 else "Male"

        prob, gender, score, per_model = predict_raw(
            args.input, folder, base)
        print_result(prob, gender, score, per_model, actual)

    # ── Subject vote ──
    elif args.subject:
        folder = args.subject
        actual = None
        if folder in label_map:
            actual = "Female" if label_map[folder]==1 else "Male"

        print(f"\n  Subject: {folder}")
        if actual: print(f"  Actual : {actual}")

        result = predict_subject(folder, label_map)
        if result:
            avg_prob, gender, score = result
            correct = ""
            if actual:
                correct = "✅ CORRECT" if actual==gender else "❌ WRONG"
            print(f"\n{'═'*55}")
            print(f"  FINAL DECISION  : {gender}  {correct}")
            print(f"  Confidence      : {score:.2f}%")
            print(f"  Avg probability : {avg_prob:.4f}")
            print(f"{'═'*55}")

    # ── All subjects ──
    elif args.all:
        folders = sorted(
            [f for f in os.listdir(OUT_NORM)
             if os.path.isdir(os.path.join(OUT_NORM, f))],
            key=lambda x: int(x) if x.isdigit() else x)

        correct_count, total, results = 0, 0, []
        for folder in folders:
            if folder not in label_map: continue
            result = predict_subject(folder, label_map)
            if result is None: continue
            avg_prob, gender, score = result
            actual  = "Female" if label_map[folder]==1 else "Male"
            is_corr = gender==actual
            correct_count += int(is_corr)
            total   += 1
            results.append({
                "Subject":   folder,
                "Actual":    actual,
                "Predicted": gender,
                "Confidence":f"{score:.1f}%",
                "Correct":   "✅" if is_corr else "❌"
            })
            print(f"  Subject {folder:<5} → {gender:<8} "
                  f"{'✅' if is_corr else '❌'}  {score:.1f}%")

        acc = correct_count/total*100 if total>0 else 0
        print(f"\n{'═'*55}")
        print(f"  FINAL ACCURACY : {acc:.2f}%  ({correct_count}/{total})")
        print(f"{'═'*55}")

        out_csv = os.path.join(OUT_MODEL, "all_predictions.csv")
        pd.DataFrame(results).to_csv(out_csv, index=False)
        print(f"  Saved → {out_csv}")

    else:
        print("\n  Usage:")
        print("  python pipeline.py "
              "--input /path/to/iris.jpg")
        print("  python pipeline.py --subject 5")
        print("  python pipeline.py --all")