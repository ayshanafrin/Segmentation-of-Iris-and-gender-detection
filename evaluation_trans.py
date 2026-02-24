import numpy as np
import tensorflow as tf

from models.model_unet import dice_coef, iou_coef
# OR if testing UNETR:
# from models.model_unetr import dice_coef, iou_coef

# ===============================
# CONFIG
# ===============================
MODEL_PATH = "output/models/unetr_best.keras"  # CHANGE if needed
SPLIT_PATH = "splits.npz"


def main():
    print("\n🚀 Evaluating model on TEST set")

    # ---- Load test data ----
    data = np.load(SPLIT_PATH)
    X_test = data["X_test"]
    y_test = data["y_test"]

    print("Test samples:", X_test.shape[0])

    # ---- Load model ----
    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "dice_coef": dice_coef,
            "iou_coef": iou_coef
        }
    )

    # ---- Evaluate ----
    results = model.evaluate(X_test, y_test, verbose=1)
    metrics = dict(zip(model.metrics_names, results))

    print("\n📊 TEST SET PERFORMANCE")
    for k, v in metrics.items():
        print(f"{k:15s}: {v:.4f}")


# ===============================
if __name__ == "__main__":
    main()