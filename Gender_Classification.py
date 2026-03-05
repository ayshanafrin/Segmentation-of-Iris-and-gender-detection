import cv2
import numpy as np
import os
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, ConfusionMatrixDisplay)
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, regularizers
import warnings
warnings.filterwarnings("ignore")

gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)


# ---------------------------------------------------
# CONFIG
# ---------------------------------------------------

FEATURE_DIR  = "output/feature_ready"
EXCEL_PATH   = "/home/labadmin/Rahilafiroz/Aysha/iris/code/METADATA.xlsx"
OUT_DIR      = "output/models_v3"

IMG_H        = 128
IMG_W        = 720
BATCH_SIZE   = 16        # smaller = better gradient signal for subtle patterns
EPOCHS       = 100       # more epochs with early stopping
RANDOM_STATE = 42

os.makedirs(OUT_DIR,  exist_ok=True)
os.makedirs("output", exist_ok=True)


# ---------------------------------------------------
# STEP 1 — LOAD LABELS
# ---------------------------------------------------

def load_labels(excel_path):

    df           = pd.read_excel(excel_path, header=None)
    df.columns   = ["gender"]
    df["folder"] = (df.index + 1).astype(str)
    df["gender"] = df["gender"].astype(str).str.strip().str.upper()
    df["label"]  = df["gender"].map({"M": 0, "F": 1})
    df           = df.dropna(subset=["label"])
    df["label"]  = df["label"].astype(int)

    print(f"\nTotal subjects : {len(df)}")
    print(f"  Male   (0)  : {(df['label']==0).sum()}")
    print(f"  Female (1)  : {(df['label']==1).sum()}")

    return df


# ---------------------------------------------------
# STEP 2 — LOAD IMAGES
# ---------------------------------------------------

def load_dataset(feature_dir, df_labels):

    label_map         = dict(zip(df_labels["folder"], df_labels["label"]))
    X, y, subject_ids = [], [], []

    folders = sorted(
        [f for f in os.listdir(feature_dir)
         if os.path.isdir(os.path.join(feature_dir, f))],
        key=lambda x: int(x)
    )

    for folder in tqdm(folders, desc="Loading strips"):

        if folder not in label_map:
            continue

        label       = label_map[folder]
        folder_path = os.path.join(feature_dir, folder)

        for fname in sorted(os.listdir(folder_path)):

            if not fname.lower().endswith(".png"):
                continue

            img = cv2.imread(
                os.path.join(folder_path, fname),
                cv2.IMREAD_GRAYSCALE
            )
            if img is None:
                continue

            img = cv2.resize(img, (IMG_W, IMG_H))
            X.append(img)
            y.append(label)
            subject_ids.append(int(folder))

    X           = np.array(X, dtype=np.uint8)
    y           = np.array(y)
    subject_ids = np.array(subject_ids)

    print(f"\nTotal images    : {len(X)}")
    print(f"  Male   (0)    : {(y==0).sum()}")
    print(f"  Female (1)    : {(y==1).sum()}")
    print(f"Unique subjects : {len(np.unique(subject_ids))}")

    return X, y, subject_ids


# ---------------------------------------------------
# STEP 3 — SUBJECT-LEVEL SPLIT
# ---------------------------------------------------

def split_data(X, y, subject_ids):

    unique_subjects = np.unique(subject_ids)
    subject_labels  = np.array([
        y[subject_ids == s][0] for s in unique_subjects
    ])

    subj_tv, subj_test, _, _ = train_test_split(
        unique_subjects, subject_labels,
        test_size=0.15, stratify=subject_labels,
        random_state=RANDOM_STATE
    )

    subj_train, subj_val, _, _ = train_test_split(
        subj_tv,
        subject_labels[np.isin(unique_subjects, subj_tv)],
        test_size=0.176,
        stratify=subject_labels[np.isin(unique_subjects, subj_tv)],
        random_state=RANDOM_STATE
    )

    train_idx = np.where(np.isin(subject_ids, subj_train))[0]
    val_idx   = np.where(np.isin(subject_ids, subj_val))[0]
    test_idx  = np.where(np.isin(subject_ids, subj_test))[0]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val,   y_val   = X[val_idx],   y[val_idx]
    X_test,  y_test  = X[test_idx],  y[test_idx]

    print(f"\nSubject-level split:")
    print(f"  Train : {len(subj_train)} subjects → {len(X_train)} images")
    print(f"  Val   : {len(subj_val)}  subjects → {len(X_val)}  images")
    print(f"  Test  : {len(subj_test)} subjects → {len(X_test)} images")
    print(f"  ✓ No subject in more than one split")

    return X_train, X_val, X_test, y_train, y_val, y_test


# ---------------------------------------------------
# STEP 4 — AUGMENTATION
# More augmentation = better generalization on subtle patterns
# ---------------------------------------------------

def augment(X_train, y_train):

    X_aug = list(X_train)
    y_aug = list(y_train)

    for img, label in zip(X_train, y_train):

        # 1. Horizontal flip
        X_aug.append(cv2.flip(img, 1))
        y_aug.append(label)

        # 2. Brightness +
        bright = np.clip(img.astype(np.int16) + 25, 0, 255).astype(np.uint8)
        X_aug.append(bright)
        y_aug.append(label)

        # 3. Brightness -
        dark = np.clip(img.astype(np.int16) - 25, 0, 255).astype(np.uint8)
        X_aug.append(dark)
        y_aug.append(label)

        # 4. Gaussian noise — helps find subtle patterns
        noise = np.random.normal(0, 8, img.shape).astype(np.int16)
        noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        X_aug.append(noisy)
        y_aug.append(label)

        # 5. Contrast stretch
        p2, p98 = np.percentile(img, (2, 98))
        if p98 > p2:
            stretched = np.clip(
                (img.astype(np.float32) - p2) / (p98 - p2) * 255,
                0, 255
            ).astype(np.uint8)
            X_aug.append(stretched)
            y_aug.append(label)

    X_aug = np.array(X_aug, dtype=np.uint8)
    y_aug = np.array(y_aug)

    idx = np.random.permutation(len(X_aug))
    print(f"\nAfter augmentation: {len(X_aug)} training images (5× original)")

    return X_aug[idx], y_aug[idx]


# ---------------------------------------------------
# STEP 5 — THREE MODELS
# All designed for 128×720 iris strips
# ---------------------------------------------------

def se_block(x, ratio=8):
    filters = x.shape[-1]
    se      = layers.GlobalAveragePooling2D()(x)
    se      = layers.Dense(filters // ratio, activation="relu")(se)
    se      = layers.Dense(filters,          activation="sigmoid")(se)
    se      = layers.Reshape((1, 1, filters))(se)
    return layers.Multiply()([x, se])


# ── MODEL 1: IrisNet-Deep ──────────────────────────
# Deeper than before — more layers to find subtle patterns
def build_irisnet_deep(input_shape=(IMG_H, IMG_W, 1)):

    inp = layers.Input(shape=input_shape)
    x   = layers.Rescaling(1.0 / 255)(inp)

    # Block 1
    x = layers.Conv2D(32, (3,3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, (3,3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2,4))(x)              # 64×180
    x = layers.Dropout(0.25)(x)

    # Block 2
    x = layers.Conv2D(64, (3,3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(64, (3,3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2,4))(x)              # 32×45
    x = layers.Dropout(0.25)(x)

    # Block 3
    x = layers.Conv2D(128, (3,3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(128, (3,3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2,3))(x)              # 16×15
    x = layers.Dropout(0.3)(x)

    # Block 4
    x = layers.Conv2D(256, (3,3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(256, (3,3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2,3))(x)              # 8×5
    x = layers.Dropout(0.3)(x)

    # Block 5
    x = layers.Conv2D(512, (3,3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling2D()(x)         # 512

    x   = layers.Dense(512, activation="relu",
                        kernel_regularizer=regularizers.l2(1e-4))(x)
    x   = layers.Dropout(0.5)(x)
    x   = layers.Dense(128, activation="relu")(x)
    x   = layers.Dropout(0.4)(x)
    x   = layers.Dense(32,  activation="relu")(x)
    x   = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)

    return models.Model(inp, out, name="IrisNet_Deep")


# ── MODEL 2: IrisNet-Attention (improved) ──────────
# SE attention on every block — finds gender-specific zones
def build_irisnet_attention(input_shape=(IMG_H, IMG_W, 1)):

    inp = layers.Input(shape=input_shape)
    x   = layers.Rescaling(1.0 / 255)(inp)

    for filters, pool in [(32, (2,4)), (64, (2,4)),
                          (128, (2,3)), (256, (2,3))]:
        x = layers.Conv2D(filters, (3,3), padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, (3,3), padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = se_block(x)
        x = layers.MaxPooling2D(pool)(x)
        x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(512, (3,3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = se_block(x)
    x = layers.GlobalAveragePooling2D()(x)

    x   = layers.Dense(512, activation="relu",
                        kernel_regularizer=regularizers.l2(1e-4))(x)
    x   = layers.Dropout(0.5)(x)
    x   = layers.Dense(128, activation="relu")(x)
    x   = layers.Dropout(0.4)(x)
    out = layers.Dense(1, activation="sigmoid")(x)

    return models.Model(inp, out, name="IrisNet_Attention")


# ── MODEL 3: IrisNet-MultiScale ────────────────────
# Processes strip at 3 different scales simultaneously
# Finds both fine (crypt-level) and coarse (zone-level) patterns
def build_irisnet_multiscale(input_shape=(IMG_H, IMG_W, 1)):

    inp = layers.Input(shape=input_shape)
    x0  = layers.Rescaling(1.0 / 255)(inp)

    # Scale 1 — fine features (small kernels)
    s1 = layers.Conv2D(32, (3,3),  padding="same", activation="relu")(x0)
    s1 = layers.BatchNormalization()(s1)
    s1 = layers.MaxPooling2D((2,4))(s1)            # 64×180

    # Scale 2 — medium features
    s2 = layers.Conv2D(32, (5,5),  padding="same", activation="relu")(x0)
    s2 = layers.BatchNormalization()(s2)
    s2 = layers.MaxPooling2D((2,4))(s2)            # 64×180

    # Scale 3 — coarse features (wide kernel)
    s3 = layers.Conv2D(32, (1,15), padding="same", activation="relu")(x0)
    s3 = layers.BatchNormalization()(s3)
    s3 = layers.MaxPooling2D((2,4))(s3)            # 64×180

    # Merge all scales
    x = layers.Concatenate()([s1, s2, s3])         # 64×180×96

    # Continue processing merged features
    x = layers.Conv2D(128, (3,3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2,4))(x)              # 32×45

    x = layers.Conv2D(256, (3,3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = se_block(x)
    x = layers.MaxPooling2D((2,3))(x)              # 16×15

    x = layers.Conv2D(512, (3,3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = se_block(x)
    x = layers.GlobalAveragePooling2D()(x)

    x   = layers.Dense(512, activation="relu",
                        kernel_regularizer=regularizers.l2(1e-4))(x)
    x   = layers.Dropout(0.5)(x)
    x   = layers.Dense(128, activation="relu")(x)
    x   = layers.Dropout(0.4)(x)
    out = layers.Dense(1, activation="sigmoid")(x)

    return models.Model(inp, out, name="IrisNet_MultiScale")


# ---------------------------------------------------
# STEP 6 — TRAIN
# ---------------------------------------------------

def train_model(model, model_name,
                X_train, y_train,
                X_val,   y_val,
                X_test,  y_test):

    print(f"\n{'='*55}")
    print(f"  Training : {model_name}")
    print(f"{'='*55}")

    X_tr = X_train[..., np.newaxis].astype(np.float32)
    X_v  = X_val  [..., np.newaxis].astype(np.float32)
    X_te = X_test [..., np.newaxis].astype(np.float32)

    n_m = (y_train==0).sum();  n_f = (y_train==1).sum()
    cw  = {0: len(y_train)/(2*n_m), 1: len(y_train)/(2*n_f)}
    print(f"  Class weights → Male: {cw[0]:.2f}  Female: {cw[1]:.2f}")

    # Cosine annealing LR — better for finding subtle patterns
    lr_schedule = tf.keras.optimizers.schedules.CosineDecayRestarts(
        initial_learning_rate = 1e-3,
        first_decay_steps     = 500,
        t_mul                 = 2.0,
        m_mul                 = 0.9,
        alpha                 = 1e-6
    )

    model.compile(
        optimizer = tf.keras.optimizers.Adam(lr_schedule),
        loss      = "binary_crossentropy",
        metrics   = ["accuracy"]
    )
    model.summary()

    save_path = os.path.join(OUT_DIR, f"best_{model_name}.keras")

    cb = [
        callbacks.EarlyStopping(
            monitor="val_loss", patience=15,
            restore_best_weights=True, verbose=1
        ),
        callbacks.ModelCheckpoint(
            save_path, monitor="val_accuracy",
            save_best_only=True, verbose=1
        )
    ]

    history = model.fit(
        X_tr, y_train,
        validation_data = (X_v, y_val),
        epochs          = EPOCHS,
        batch_size      = BATCH_SIZE,
        class_weight    = cw,
        callbacks       = cb,
        verbose         = 1
    )

    y_pred   = (model.predict(X_te, verbose=0).ravel() > 0.5).astype(int)
    test_acc = accuracy_score(y_test, y_pred)

    print(f"\n  ✓ {model_name} Test Accuracy : {test_acc*100:.2f}%")
    print(classification_report(y_test, y_pred,
                                target_names=["Male", "Female"]))
    print(f"  Saved → {save_path}")

    return history.history, y_pred, test_acc


# ---------------------------------------------------
# STEP 7 — PLOT
# ---------------------------------------------------

def plot_comparison(y_test, results):

    n         = len(results)
    fig, axes = plt.subplots(3, n, figsize=(6*n, 15))
    best_name = max(results, key=lambda k: results[k][2])

    for col, (name, (hist, y_pred, acc)) in enumerate(results.items()):

        star = "  ⭐ BEST" if name == best_name else ""

        ConfusionMatrixDisplay(
            confusion_matrix(y_test, y_pred),
            display_labels=["Male", "Female"]
        ).plot(ax=axes[0, col], colorbar=False, cmap="Blues")
        axes[0, col].set_title(
            f"{name}{star}\nTest Acc: {acc*100:.2f}%",
            fontsize=11, fontweight="bold"
        )

        axes[1, col].plot(hist["accuracy"],     label="Train", lw=2)
        axes[1, col].plot(hist["val_accuracy"], label="Val",   lw=2)
        axes[1, col].set_title(f"{name} — Accuracy")
        axes[1, col].set_xlabel("Epoch")
        axes[1, col].set_ylabel("Accuracy")
        axes[1, col].legend(); axes[1, col].grid(alpha=0.3)

        axes[2, col].plot(hist["loss"],     label="Train", lw=2)
        axes[2, col].plot(hist["val_loss"], label="Val",   lw=2)
        axes[2, col].set_title(f"{name} — Loss")
        axes[2, col].set_xlabel("Epoch")
        axes[2, col].set_ylabel("Loss")
        axes[2, col].legend(); axes[2, col].grid(alpha=0.3)

    plt.suptitle(
        "Iris Gender Classification — Improved Strip-based CNNs\n"
        "IrisNet-Deep  |  IrisNet-Attention  |  IrisNet-MultiScale",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig("output/gender_comparison_v3.png",
                dpi=300, bbox_inches="tight")
    print("Saved → output/gender_comparison_v3.png")
    plt.show()


# =================================================================
# PREDICT SINGLE IMAGE
# =================================================================

def predict_single_image(img_path, model):

    print(f"\n{'='*50}")
    print(f"  Image : {img_path}")
    print(f"{'='*50}")

    from iris_pipeline_v4 import (
        get_mask, crop_region, remove_reflection,
        enhance_iris, detect_boundary,
        cut_iris_ring, daugman_normalize, build_feature_ready
    )

    image            = cv2.imread(img_path)
    if image is None:
        raise FileNotFoundError(f"Cannot read: {img_path}")

    mask             = get_mask(image)
    crop_img, crop_m = crop_region(image, mask)
    iris             = cv2.bitwise_and(crop_img,
                           cv2.merge([crop_m, crop_m, crop_m]))
    clean            = remove_reflection(iris)
    enhanced         = enhance_iris(clean)
    cx, cy, r_iris, r_pupil, _ = detect_boundary(crop_m, enhanced)
    iris_ring        = cut_iris_ring(enhanced, cx, cy, r_iris, r_pupil)
    normalized       = daugman_normalize(iris_ring, cx, cy, r_pupil, r_iris)
    feat_ready, _, _ = build_feature_ready(normalized)

    inp = cv2.resize(feat_ready, (IMG_W, IMG_H))
    inp = inp[..., np.newaxis].astype(np.float32)
    inp = np.expand_dims(inp, axis=0)

    prob       = model.predict(inp, verbose=0)[0][0]
    label      = "Female" if prob > 0.5 else "Male"
    confidence = prob if prob > 0.5 else 1 - prob

    print(f"\n  ► Prediction  : {label}")
    print(f"  ► Confidence  : {confidence*100:.1f}%")
    print(f"  ► Male   prob : {(1-prob)*100:.1f}%")
    print(f"  ► Female prob : {prob*100:.1f}%")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Input Eye Image", fontsize=11)
    axes[0].axis("off")
    axes[1].imshow(feat_ready, cmap="gray", aspect="auto")
    axes[1].set_title("Feature-Ready Strip", fontsize=11)
    axes[1].axis("off")

    color  = "#e05555" if label == "Female" else "#4477cc"
    symbol = "♀" if label == "Female" else "♂"
    plt.suptitle(
        f"{symbol}  Predicted: {label}   Confidence: {confidence*100:.1f}%",
        fontsize=14, fontweight="bold", color=color
    )
    plt.tight_layout()
    plt.savefig("output/prediction_result.png", dpi=200, bbox_inches="tight")
    print("  Saved → output/prediction_result.png")
    plt.show()

    return label, confidence


# =================================================================
# MAIN
# =================================================================

df_labels         = load_labels(EXCEL_PATH)
X, y, subject_ids = load_dataset(FEATURE_DIR, df_labels)

X_train, X_val, X_test, \
y_train, y_val,  y_test  = split_data(X, y, subject_ids)

X_train, y_train = augment(X_train, y_train)

model_configs = {
    "IrisNet_Deep"       : build_irisnet_deep(),
    "IrisNet_Attention"  : build_irisnet_attention(),
    "IrisNet_MultiScale" : build_irisnet_multiscale(),
}

results = {}
for name, model in model_configs.items():
    hist, y_pred, acc = train_model(
        model, name,
        X_train, y_train,
        X_val,   y_val,
        X_test,  y_test
    )
    results[name] = (hist, y_pred, acc)

plot_comparison(y_test, results)

print("\n" + "="*55)
print("FINAL RESULTS")
print("="*55)
for name, (_, _, acc) in results.items():
    star = " ⭐" if acc == max(r[2] for r in results.values()) else ""
    print(f"  {name:<22} : {acc*100:.2f}%{star}")
print("="*55)

best_name  = max(results, key=lambda k: results[k][2])
best_model = models.load_model(
    os.path.join(OUT_DIR, f"best_{best_name}.keras")
)
print(f"\n✓ Best model : {best_name}")

# Predict on new image — change path as needed
TEST_IMAGE = "/home/labadmin/Rahilafiroz/Aysha/iris/IrisImage/21/L1.JPG"
label, conf = predict_single_image(TEST_IMAGE, best_model)