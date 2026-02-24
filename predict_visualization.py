import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from models.model_unet import dice_coef, iou_coef

MODEL_PATH = "output/models/unetr_best.keras"

def visualize_predictions(X_test, y_test, num_samples=5):
    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={"dice_coef": dice_coef, "iou_coef": iou_coef}
    )

    preds = model.predict(X_test)

    for i in range(num_samples):
        plt.figure(figsize=(12,4))

        plt.subplot(1,3,1)
        plt.imshow(X_test[i])
        plt.title("Original Image")
        plt.axis("off")

        plt.subplot(1,3,2)
        plt.imshow(y_test[i].squeeze(), cmap="gray")
        plt.title("Ground Truth Mask")
        plt.axis("off")

        plt.subplot(1,3,3)
        plt.imshow(preds[i].squeeze(), cmap="gray")
        plt.title("Predicted Mask")
        plt.axis("off")

        plt.show()