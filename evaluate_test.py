import tensorflow as tf
from models.model_unet import dice_coef, iou_coef

MODEL_PATH = "output/models/unet_baseline.h5"

def evaluate_test_set(X_test, y_test):
    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={"dice_coef": dice_coef, "iou_coef": iou_coef}
    )

    results = model.evaluate(X_test, y_test, verbose=0)

    metrics = dict(zip(model.metrics_names, results))

    print("\n📊 TEST SET PERFORMANCE")
    for k, v in metrics.items():
        print(f"{k:15s}: {v:.4f}")

    return metrics