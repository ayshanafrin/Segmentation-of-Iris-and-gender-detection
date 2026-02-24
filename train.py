import os
import pandas as pd
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from models.model_unet import build_unet, dice_coef, iou_coef
from data_loader import load_data  # your split loader

# -------------------------------
# Config
# -------------------------------
IMG_SIZE = 128
BATCH_SIZE = 8
EPOCHS = 15
MODEL_PATH = "output/models/unet_baseline1.h5"

# -------------------------------
# Training
# -------------------------------
def main():
    print("\n🚀 Starting Training")

    train_ds, val_ds = load_data()

    model = build_unet((IMG_SIZE, IMG_SIZE, 3))

    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy", dice_coef, iou_coef]
    )

    early_stop = EarlyStopping(
        monitor="val_dice_coef",
        mode="max",
        patience=5,
        restore_best_weights=True,
        verbose=1
    )

    checkpoint = ModelCheckpoint(
        MODEL_PATH,
        monitor="val_dice_coef",
        mode="max",
        save_best_only=True,
        verbose=1
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[early_stop, checkpoint]
    )

    save_epoch_table(history)
    print("\n✅ Training completed")

# -------------------------------
# Epoch Metrics Table
# -------------------------------
def save_epoch_table(history):
    df = pd.DataFrame({
        "Epoch": range(1, len(history.history["loss"]) + 1),
        "Train_Accuracy": history.history["accuracy"],
        "Val_Accuracy": history.history["val_accuracy"],
        "Train_Dice": history.history["dice_coef"],
        "Val_Dice": history.history["val_dice_coef"],
        "Train_IoU": history.history["iou_coef"],
        "Val_IoU": history.history["val_iou_coef"],
        "Train_Loss": history.history["loss"],
        "Val_Loss": history.history["val_loss"]
    })

    df["Stability"] = df["Val_Dice"].diff().fillna(0).apply(
        lambda x: "Stable" if abs(x) < 0.01 else "Improving"
    )

    os.makedirs("output", exist_ok=True)
    df.to_csv("output/epoch_metrics.csv", index=False)

    print("\n📊 Epoch Metrics Table Saved: output/epoch_metrics.csv")
    print(df.tail())

if __name__ == "__main__":
    main()