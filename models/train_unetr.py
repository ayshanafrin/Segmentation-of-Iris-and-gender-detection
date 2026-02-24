import os
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

from model_unetr import build_unetr, dice_coef, iou_coef


# ===============================
# CONFIG
# ===============================
IMG_SIZE = 128
BATCH_SIZE = 4
EPOCHS = 25

OUTPUT_DIR = "output"
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)


# ===============================
# LOAD DATA
# ===============================
def load_splits():
    data = np.load("splits.npz")
    return data["X_train"], data["y_train"], data["X_val"], data["y_val"]


# ===============================
# CHECK IF TRAINING IS OK
# ===============================
def training_is_ok(history, min_epochs=5, stability_thresh=0.01):
    h = history.history

    if len(h["val_dice_coef"]) < min_epochs:
        return False

    if np.isnan(h["val_dice_coef"]).any():
        return False

    last4 = h["val_dice_coef"][-4:]
    diffs = np.abs(np.diff(last4))

    if np.all(diffs < stability_thresh):
        return True

    if last4[-1] > last4[0]:
        return True

    return False


# ===============================
# TRAINING
# ===============================
def main():
    print("\n🚀 Training UNETR")

    X_train, y_train, X_val, y_val = load_splits()

    model = build_unetr((IMG_SIZE, IMG_SIZE, 3))
    model.summary()

    model.compile(
        optimizer=Adam(1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy", dice_coef, iou_coef]
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[
            EarlyStopping(
                monitor="val_dice_coef",
                mode="max",
                patience=6,
                restore_best_weights=True
            )
        ]
    )

    # ===============================
    # SAVE ONLY IF EVERYTHING IS OK
    # ===============================
    if training_is_ok(history):

        # ---- Save model ----
        model_path = os.path.join(MODEL_DIR, "unetr_best.keras")
        model.save(model_path)
        print(f"\n✅ Model saved → {model_path}")

        # ---- Save SMALL metrics table ----
        df = pd.DataFrame({
            "Val_Loss": history.history["val_loss"],
            "Val_Accuracy": history.history["val_accuracy"],
            "Val_Dice": history.history["val_dice_coef"],
            "Val_IoU": history.history["val_iou_coef"],
        })

        last4 = df.tail(4).copy()
        last4.index = range(len(df)-3, len(df)+1)
        last4.index.name = "Epoch"

        table_path = os.path.join(OUTPUT_DIR, "unetr_final_metrics.csv")
        last4.to_csv(table_path)

        print("\n📊 FINAL STABLE METRICS")
        print(last4)

    else:
        print("\n🚫 Training not stable – model & table NOT saved")


# ===============================
if __name__ == "__main__":
    main()