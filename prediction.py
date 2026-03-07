"""
prediction.py
Usage: python prediction.py --input output/normalized/1/L1.png
Actual label is read automatically from METADATA.xlsx
"""
import os, cv2, argparse
import numpy as np
import pandas as pd
import tensorflow as tf

MODEL_DIR  = "output/model"
EXCEL_PATH = "METADATA.xlsx"
IMG_SIZE   = 224
BATCH_SIZE = 32
TTA_STEPS  = 20
MODEL_PATHS = {
    "ResNet50V2":  os.path.join(MODEL_DIR, "resnet50v2",  "resnet50v2_final.keras"),
    "DenseNet121": os.path.join(MODEL_DIR, "densenet121", "densenet121_final.keras"),
    "DenseNet169": os.path.join(MODEL_DIR, "densenet169", "densenet169_final.keras"),
}
WEIGHTS = {"ResNet50V2": 0.40, "DenseNet121": 0.35, "DenseNet169": 0.25}
AUTO = tf.data.AUTOTUNE

# ── Load Excel labels once ──
df = pd.read_excel(EXCEL_PATH, header=None, nrows=705).head(704)
df.columns = ["gender"]
df["folder"] = (df.index + 1).astype(str)
df["gender"] = df["gender"].astype(str).str.strip().str.upper()
df["label"]  = df["gender"].map({"M": 0, "F": 1})
LABEL_MAP = dict(zip(df["folder"], df["label"]))

def get_actual(image_path):
    # folder name = subject ID = row in Excel
    folder = os.path.basename(os.path.dirname(image_path))
    label  = LABEL_MAP.get(folder, -1)
    if label == -1:
        return "Unknown"
    return "Female" if label == 1 else "Male"

def preprocess(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {path}")
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    img   = clahe.apply(img)
    mask  = img > 10
    coords = np.column_stack(np.where(mask))
    if len(coords) > 0:
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0)
        c = img[y0:y1+1, x0:x1+1]
        if c.size > 0: img = c
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32) / 255.0
    img = cv2.cvtColor((img*255).astype(np.uint8),
                       cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
    return img

aug_layer = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.08),
    tf.keras.layers.RandomTranslation(0.05, 0.05),
    tf.keras.layers.RandomContrast(0.2),
], name="augment")

def predict_tta(model, X, n=TTA_STEPS):
    preds = np.zeros(len(X), dtype=np.float32)
    for _ in range(n):
        ds = (tf.data.Dataset.from_tensor_slices(X)
              .map(lambda img: tf.clip_by_value(
                   aug_layer(img, training=True), 0.0, 1.0),
                   num_parallel_calls=AUTO)
              .batch(BATCH_SIZE).prefetch(AUTO))
        preds += model.predict(ds, verbose=0).ravel()
    return preds / n

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to iris image")
    args = parser.parse_args()

    # Get actual label from Excel
    actual = get_actual(args.input)

    # Preprocess image
    img = preprocess(args.input)
    X   = np.expand_dims(img, 0)

    # Predict
    ensemble = 0.0
    total_w  = 0.0
    for name, path in MODEL_PATHS.items():
        if not os.path.exists(path): continue
        model     = tf.keras.models.load_model(path)
        prob      = float(predict_tta(model, X)[0])
        ensemble += WEIGHTS[name] * prob
        total_w  += WEIGHTS[name]

    prob      = ensemble / total_w
    predicted = "Female" if prob > 0.5 else "Male"
    score     = max(prob, 1 - prob) * 100
    correct   = predicted == actual
    accuracy  = 100.0 if correct else 0.0

    print("\n" + "="*40)
    print(f"  Actual         : {actual}")
    print(f"  Predicted      : {predicted}")
    print(f"  Score          : {score:.2f}%")
    print(f"  Accuracy       : {accuracy:.2f}%")
    print(f"  Result         : {'CORRECT' if correct else 'WRONG'}")
    print("="*40)

if __name__ == "__main__":
    main()