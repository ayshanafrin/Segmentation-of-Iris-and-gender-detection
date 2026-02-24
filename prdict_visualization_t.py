import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from models.model_unetr import dice_coef, iou_coef
# (IMPORTANT: use UNETR metrics, not model_unet)

MODEL_PATH = "output/models/unetr_best.keras"
SPLIT_PATH = "splits.npz"


def visualize_predictions(X_test, y_test, num_samples=5):
    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "dice_coef": dice_coef,
            "iou_coef": iou_coef
        }
    )

    preds = model.predict(X_test[:num_samples])

    for i in range(num_samples):
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 3, 1)
        plt.imshow(X_test[i])
        plt.title("Original Image")
        plt.axis("off")

        plt.subplot(1, 3, 2)
        plt.imshow(y_test[i].squeeze(), cmap="gray")
        plt.title("Ground Truth Mask")
        plt.axis("off")

        plt.subplot(1, 3, 3)
        plt.imshow(preds[i].squeeze(), cmap="gray")
        plt.title("Predicted Mask (UNETR)")
        plt.axis("off")

        plt.show()


def main():
    print("🔥 ENTERED PREDICTION VISUALIZATION")

    # ---- Load test data ----
    data = np.load(SPLIT_PATH)
    X_test = data["X_test"]
    y_test = data["y_test"]

    print("Test samples:", X_test.shape[0])

    visualize_predictions(X_test, y_test, num_samples=5)


if __name__ == "__main__":
    main()