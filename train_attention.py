import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from models.model_attention_unet import (
    build_attention_unet, dice_coef, iou_coef
)

# =====================================================
# CONFIG
# =====================================================
IMG_SIZE   = 128
BATCH_SIZE = 8
EPOCHS     = 20

OUTPUT_DIR = "output"
MODEL_DIR  = os.path.join(OUTPUT_DIR, "models")
PLOT_DIR   = os.path.join(OUTPUT_DIR, "plots")

MODEL_PATH = os.path.join(MODEL_DIR, "attention_unet_best.keras")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

# =====================================================
# LOAD DATA SPLITS
# =====================================================
def load_splits():
    data = np.load("splits.npz")

    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val   = data["X_val"]
    y_val   = data["y_val"]

    print("Train:", X_train.shape, y_train.shape)
    print("Val  :", X_val.shape, y_val.shape)

    return X_train, y_train, X_val, y_val


# =====================================================
# SAVE EPOCH METRICS TABLE
# =====================================================
def save_epoch_table(history):
    df = pd.DataFrame({
        "Epoch": range(1, len(history.history["loss"]) + 1),
        "Train_Loss": history.history["loss"],
        "Val_Loss": history.history["val_loss"],
        "Train_Accuracy": history.history["accuracy"],
        "Val_Accuracy": history.history["val_accuracy"],
        "Train_Dice": history.history["dice_coef"],
        "Val_Dice": history.history["val_dice_coef"],
        "Train_IoU": history.history["iou_coef"],
        "Val_IoU": history.history["val_iou_coef"],
    })

    # Stability indicator (for report)
    df["Trend"] = df["Val_Dice"].diff().fillna(0).apply(
        lambda x: "Stable" if abs(x) < 0.01 else "Improving"
    )

    csv_path = os.path.join(OUTPUT_DIR, "attention_unet_epochs.csv")
    df.to_csv(csv_path, index=False)

    print(f"\n📊 Epoch metrics saved → {csv_path}")
    print(df.tail())


# =====================================================
# PLOT TRAINING CURVES
# =====================================================
def plot_training(history):
    epochs = range(1, len(history.history["loss"]) + 1)

    # Loss
    plt.figure()
    plt.plot(epochs, history.history["loss"])
    plt.plot(epochs, history.history["val_loss"])
    plt.title("Attention U-Net Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(["Train", "Validation"])
    plt.savefig(os.path.join(PLOT_DIR, "att_unet_loss.png"))
    plt.close()

    # Dice
    plt.figure()
    plt.plot(epochs, history.history["dice_coef"])
    plt.plot(epochs, history.history["val_dice_coef"])
    plt.title("Attention U-Net Dice")
    plt.xlabel("Epoch")
    plt.ylabel("Dice")
    plt.legend(["Train", "Validation"])
    plt.savefig(os.path.join(PLOT_DIR, "att_unet_dice.png"))
    plt.close()

    # IoU
    plt.figure()
    plt.plot(epochs, history.history["iou_coef"])
    plt.plot(epochs, history.history["val_iou_coef"])
    plt.title("Attention U-Net IoU")
    plt.xlabel("Epoch")
    plt.ylabel("IoU")
    plt.legend(["Train", "Validation"])
    plt.savefig(os.path.join(PLOT_DIR, "att_unet_iou.png"))
    plt.close()

    print("📈 Training plots saved in output/plots/")


# =====================================================
# TRAINING PIPELINE
# =====================================================
def main():
    print("\n🚀 Starting Attention U-Net Training")

    X_train, y_train, X_val, y_val = load_splits()

    model = build_attention_unet((IMG_SIZE, IMG_SIZE, 3))
    model.summary()

    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy", dice_coef, iou_coef]
    )

    callbacks = [
        EarlyStopping(
            monitor="val_dice_coef",
            mode="max",
            patience=6,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            MODEL_PATH,
            monitor="val_dice_coef",
            mode="max",
            save_best_only=True,
            verbose=1
        )
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    save_epoch_table(history)
    plot_training(history)

    print("\n✅ Attention U-Net training completed successfully")


# =====================================================
if __name__ == "__main__":
    main()