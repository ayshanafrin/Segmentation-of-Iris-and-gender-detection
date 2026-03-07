import cv2
import numpy as np
import os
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

IN_CODES    = "output/iris_codes.npy"
IN_STRIPS   = "output/strips.npy"
IN_LABELS   = "output/labels.npy"
IN_SUBJECTS = "output/subject_ids.npy"
OUT_DIR     = "output/models_final"
IMG_H, IMG_W = 128, 720
CODE_LENGTH  = 2048
BATCH_SIZE   = 32
EPOCHS       = 200
RANDOM_STATE = 42

os.makedirs(OUT_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════
# LOAD
# ═══════════════════════════════════════════════════════════════════

def load_features():
    print("\nLoading saved features...")
    codes       = np.load(IN_CODES)
    strips      = np.load(IN_STRIPS)
    y           = np.load(IN_LABELS)
    subject_ids = np.load(IN_SUBJECTS)
    print(f"  Codes   : {codes.shape}")
    print(f"  Strips  : {strips.shape}")
    print(f"  Male={(y==0).sum()}  Female={(y==1).sum()}")
    return codes, strips, y, subject_ids


# ═══════════════════════════════════════════════════════════════════
# SPLIT
# ═══════════════════════════════════════════════════════════════════

def split_data(codes, strips, y, subject_ids):
    unique_subjects = np.unique(subject_ids)
    subject_labels  = np.array([y[subject_ids == s][0] for s in unique_subjects])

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

    print(f"  Train : {len(subj_train)} subjects -> {len(train_idx)} images")
    print(f"  Val   : {len(subj_val)}  subjects -> {len(val_idx)}  images")
    print(f"  Test  : {len(subj_test)} subjects -> {len(test_idx)} images")

    return (
        codes[train_idx],  codes[val_idx],  codes[test_idx],
        strips[train_idx], strips[val_idx], strips[test_idx],
        y[train_idx],      y[val_idx],      y[test_idx]
    )


# ═══════════════════════════════════════════════════════════════════
# AUGMENTATION — 9x richer set
# ═══════════════════════════════════════════════════════════════════

def augment(X_train, y_train):
    X_aug, y_aug = list(X_train), list(y_train)

    for img, label in zip(X_train, y_train):
        h, w = img.shape

        # 1 horizontal flip
        X_aug.append(cv2.flip(img, 1)); y_aug.append(label)

        # 2 brightness up
        X_aug.append(np.clip(img.astype(np.int16) + 30, 0, 255).astype(np.uint8)); y_aug.append(label)

        # 3 brightness down
        X_aug.append(np.clip(img.astype(np.int16) - 30, 0, 255).astype(np.uint8)); y_aug.append(label)

        # 4 gaussian noise
        noise = np.random.normal(0, 10, img.shape).astype(np.int16)
        X_aug.append(np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)); y_aug.append(label)

        # 5 contrast stretch
        mn, mx = img.min(), img.max()
        stretched = ((img.astype(np.float32) - mn) / (mx - mn + 1e-6) * 255).astype(np.uint8)
        X_aug.append(stretched); y_aug.append(label)

        # 6 small horizontal shift
        shift = int(w * 0.05)
        M = np.float32([[1, 0, shift], [0, 1, 0]])
        X_aug.append(cv2.warpAffine(img, M, (w, h))); y_aug.append(label)

        # 7 gamma bright
        gamma_img = np.power(img.astype(np.float32) / 255.0 + 1e-6, 0.7)
        X_aug.append((gamma_img * 255).clip(0, 255).astype(np.uint8)); y_aug.append(label)

        # 8 gamma dark
        gamma_img = np.power(img.astype(np.float32) / 255.0 + 1e-6, 1.4)
        X_aug.append((gamma_img * 255).clip(0, 255).astype(np.uint8)); y_aug.append(label)

    X_aug = np.array(X_aug, dtype=np.uint8)
    y_aug = np.array(y_aug)
    idx   = np.random.permutation(len(X_aug))
    print(f"  After augmentation : {len(X_aug)} images  (9x original)")
    return X_aug[idx], y_aug[idx]


# ═══════════════════════════════════════════════════════════════════
# MODELS
# ═══════════════════════════════════════════════════════════════════

def se_block(x, ratio=8):
    f  = x.shape[-1]
    se = layers.GlobalAveragePooling2D()(x)
    se = layers.Dense(f // ratio, activation="relu")(se)
    se = layers.Dense(f,          activation="sigmoid")(se)
    se = layers.Reshape((1, 1, f))(se)
    return layers.Multiply()([x, se])


def build_iris_code_cnn():
    """
    REDESIGNED to fix severe overfitting.
    Reduced capacity + much stronger regularization + label smoothing.
    """
    inp = layers.Input(shape=(CODE_LENGTH, 1))

    x = layers.Conv1D(32, 15, padding="same")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(4)(x)
    x = layers.Dropout(0.4)(x)

    x = layers.Conv1D(64, 9, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(4)(x)
    x = layers.Dropout(0.4)(x)

    x = layers.Conv1D(128, 5, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(4)(x)
    x = layers.Dropout(0.5)(x)

    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(64, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-3))(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(32, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-3))(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(1, activation="sigmoid")(x)

    return models.Model(inp, out, name="IrisCode_CNN")


def residual_block(x, filters):
    shortcut = x
    x = layers.Conv2D(filters, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, (1, 1), padding="same")(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    x = layers.Add()([x, shortcut])
    x = layers.Activation("relu")(x)
    return x


def build_strip_cnn():
    """
    IMPROVED with residual connections and spatial dropout.
    Multi-scale stem and SE blocks kept (were working well).
    """
    inp = layers.Input(shape=(IMG_H, IMG_W, 1))
    x0  = layers.Rescaling(1.0 / 255)(inp)

    # Multi-scale stem
    s1 = layers.Conv2D(32, (3,  3), padding="same", activation="relu")(x0)
    s1 = layers.BatchNormalization()(s1); s1 = layers.MaxPooling2D((2, 4))(s1)

    s2 = layers.Conv2D(32, (1, 15), padding="same", activation="relu")(x0)
    s2 = layers.BatchNormalization()(s2); s2 = layers.MaxPooling2D((2, 4))(s2)

    s3 = layers.Conv2D(32, (7,  1), padding="same", activation="relu")(x0)
    s3 = layers.BatchNormalization()(s3); s3 = layers.MaxPooling2D((2, 4))(s3)

    x = layers.Concatenate()([s1, s2, s3])

    # Block 1
    x = residual_block(x, 128)
    x = se_block(x)
    x = layers.MaxPooling2D((2, 4))(x)
    x = layers.SpatialDropout2D(0.2)(x)

    # Block 2
    x = residual_block(x, 256)
    x = se_block(x)
    x = layers.MaxPooling2D((2, 3))(x)
    x = layers.SpatialDropout2D(0.3)(x)

    # Block 3
    x = residual_block(x, 512)
    x = se_block(x)
    x = layers.MaxPooling2D((2, 3))(x)
    x = layers.SpatialDropout2D(0.3)(x)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)

    return models.Model(inp, out, name="Strip_CNN")


# ═══════════════════════════════════════════════════════════════════
# TRAIN
# ═══════════════════════════════════════════════════════════════════

def train_model(model, name, X_tr, y_tr, X_v, y_v, X_te, y_te,
                label_smoothing=0.05):
    print(f"\n{'='*55}\n  Training : {name}\n{'='*55}")

    n_m = (y_tr == 0).sum(); n_f = (y_tr == 1).sum()
    cw  = {0: len(y_tr) / (2 * n_m), 1: len(y_tr) / (2 * n_f)}

    loss_fn = tf.keras.losses.BinaryCrossentropy(label_smoothing=label_smoothing)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0),
        loss=loss_fn,
        metrics=["accuracy"]
    )
    model.summary()

    save_path = os.path.join(OUT_DIR, f"best_{name}.keras")
    cb = [
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=25,
            restore_best_weights=True,
            verbose=1,
            mode="max"
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=10,
            min_lr=1e-7,
            verbose=1
        ),
        callbacks.ModelCheckpoint(
            save_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
            mode="max"
        )
    ]

    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_v, y_v),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=cw,
        callbacks=cb,
        verbose=1
    )

    # Test-Time Augmentation for Strip CNN (2D inputs only)
    if len(X_te.shape) == 4:
        prob_orig = model.predict(X_te, verbose=0).ravel()
        prob_flip = model.predict(X_te[:, :, ::-1, :], verbose=0).ravel()
        y_pred    = ((prob_orig + prob_flip) / 2.0 > 0.5).astype(int)
        print("  (TTA applied)")
    else:
        y_pred = (model.predict(X_te, verbose=0).ravel() > 0.5).astype(int)

    test_acc = accuracy_score(y_te, y_pred)
    print(f"\n  ✓ {name} Test Accuracy : {test_acc*100:.2f}%")
    print(classification_report(y_te, y_pred, target_names=["Male", "Female"]))

    return history.history, y_pred, test_acc, model


# ═══════════════════════════════════════════════════════════════════
# PLOT
# ═══════════════════════════════════════════════════════════════════

def plot_results(y_test, results):
    n     = len(results)
    fig, axes = plt.subplots(3, n, figsize=(6 * n, 15))
    if n == 1:
        axes = axes[:, np.newaxis]

    best_name = max(
        {k: v for k, v in results.items() if v[0] is not None},
        key=lambda k: results[k][2]
    )

    for col, (name, (hist, y_pred, acc, _)) in enumerate(results.items()):
        star = "  BEST" if name == best_name else ""

        ConfusionMatrixDisplay(
            confusion_matrix(y_test, y_pred),
            display_labels=["Male", "Female"]
        ).plot(ax=axes[0, col], colorbar=False, cmap="Blues")
        axes[0, col].set_title(
            f"{name}{star}\nTest Acc: {acc*100:.2f}%",
            fontsize=11, fontweight="bold"
        )

        if hist is None:
            axes[1, col].text(0.5, 0.5, f"No training history\n({name})",
                              ha="center", va="center", fontsize=12,
                              transform=axes[1, col].transAxes)
            axes[1, col].axis("off")
            axes[2, col].axis("off")
        else:
            axes[1, col].plot(hist["accuracy"],     label="Train", lw=2)
            axes[1, col].plot(hist["val_accuracy"], label="Val",   lw=2)
            axes[1, col].set_title(f"{name} - Accuracy")
            axes[1, col].legend(); axes[1, col].grid(alpha=0.3)

            axes[2, col].plot(hist["loss"],     label="Train", lw=2)
            axes[2, col].plot(hist["val_loss"], label="Val",   lw=2)
            axes[2, col].set_title(f"{name} - Loss")
            axes[2, col].legend(); axes[2, col].grid(alpha=0.3)

    plt.suptitle(
        "Gender Classification - IrisCode CNN | Strip CNN | Ensemble",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig("output/classification_results.png", dpi=300, bbox_inches="tight")
    print("Saved -> output/classification_results.png")
    plt.show()


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

print("\n" + "="*55)
print("STEP 3 - GENDER CLASSIFICATION (IMPROVED)")
print("="*55)

codes, strips, y, subject_ids = load_features()

print("\nSplitting data (subject-level stratified)...")
(C_tr, C_v, C_te,
 S_tr, S_v, S_te,
 y_tr, y_v, y_te) = split_data(codes, strips, y, subject_ids)

print("\nAugmenting strip training set...")
S_tr_aug, y_tr_aug = augment(S_tr, y_tr)

# Prepare inputs
C_tr_inp = C_tr.astype(np.float32)[..., np.newaxis]
C_v_inp  = C_v.astype(np.float32) [..., np.newaxis]
C_te_inp = C_te.astype(np.float32)[..., np.newaxis]

S_tr_inp = S_tr_aug[..., np.newaxis].astype(np.float32)
S_v_inp  = S_v     [..., np.newaxis].astype(np.float32)
S_te_inp = S_te    [..., np.newaxis].astype(np.float32)

results = {}

# Train IrisCode CNN
code_cnn = build_iris_code_cnn()
hist, y_pred_code, acc_code, code_cnn = train_model(
    code_cnn, "IrisCode_CNN",
    C_tr_inp, y_tr, C_v_inp, y_v, C_te_inp, y_te,
    label_smoothing=0.1
)
results["IrisCode_CNN"] = (hist, y_pred_code, acc_code, code_cnn)

# Train Strip CNN
strip_cnn = build_strip_cnn()
hist, y_pred_strip, acc_strip, strip_cnn = train_model(
    strip_cnn, "Strip_CNN",
    S_tr_inp, y_tr_aug, S_v_inp, y_v, S_te_inp, y_te,
    label_smoothing=0.05
)
results["Strip_CNN"] = (hist, y_pred_strip, acc_strip, strip_cnn)

# Weighted Ensemble (Strip CNN 0.75, IrisCode CNN 0.25)
prob_code  = code_cnn.predict(C_te_inp, verbose=0).ravel()
prob_strip = strip_cnn.predict(S_te_inp, verbose=0).ravel()
prob_strip_flip = strip_cnn.predict(S_te_inp[:, :, ::-1, :], verbose=0).ravel()
prob_strip_tta  = (prob_strip + prob_strip_flip) / 2.0

y_pred_ens = ((0.75 * prob_strip_tta + 0.25 * prob_code) > 0.5).astype(int)
acc_ens    = accuracy_score(y_te, y_pred_ens)
print(f"\n  ✓ Weighted Ensemble (Strip x0.75 + Code x0.25) : {acc_ens*100:.2f}%")
print(classification_report(y_te, y_pred_ens, target_names=["Male", "Female"]))

results["Ensemble"] = (None, y_pred_ens, acc_ens, None)

plot_results(y_te, results)

print("\n" + "="*55 + "  FINAL RESULTS  " + "="*55)
for name, (_, _, acc, _) in results.items():
    star = " BEST" if acc == max(r[2] for r in results.values()) else ""
    print(f"  {name:<20} : {acc*100:.2f}%{star}")
print("="*55)