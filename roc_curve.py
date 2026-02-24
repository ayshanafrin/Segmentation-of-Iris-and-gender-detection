import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import precision_recall_curve, auc
from models.model_unet import dice_coef, iou_coef

MODEL_PATH = "output/models/unet_best.keras"

data = np.load("splits.npz")
X_test = data["X_test"]
y_test = data["y_test"]

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={"dice_coef": dice_coef, "iou_coef": iou_coef}
)

y_pred = model.predict(X_test)

y_true = y_test.flatten()
y_pred = y_pred.flatten()

precision, recall, _ = precision_recall_curve(y_true, y_pred)
pr_auc = auc(recall, precision)

plt.figure(figsize=(6,5))
plt.plot(recall, precision, label=f"PR AUC = {pr_auc:.3f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall Curve (Segmentation)")
plt.legend()
plt.grid()
plt.savefig("output/plots/pr_curve.png")
plt.show()