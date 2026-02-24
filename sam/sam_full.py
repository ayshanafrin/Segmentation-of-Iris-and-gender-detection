"""
=========================================================
SAM IRIS SEGMENTATION – FULL EVALUATION & VISUALIZATION
---------------------------------------------------------
Outputs:
- Original Image
- Ground Truth Mask
- SAM Predicted Mask
- Dice, IoU, Pixel Accuracy (per image)
- Mean metrics over test set
=========================================================
"""

# =========================
# IMPORTS
# =========================
import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from segment_anything import sam_model_registry, SamAutomaticMaskGenerator


# =========================
# PATH CONFIGURATION
# =========================
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SPLIT_PATH = os.path.join(BASE_DIR, "splits.npz")

SAM_CHECKPOINT = "/home/labadmin/Rahilafiroz/Aysha/iris/code/sam/sam_vit_b_01ec64.pth"
MODEL_TYPE = "vit_b"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_SHOW = 5   # Number of samples to visualize


# =========================
# LOAD TEST DATA
# =========================
data = np.load(SPLIT_PATH)
X_test = data["X_test"]
y_test = data["y_test"]

print("Test samples:", len(X_test))


# =========================
# LOAD SAM MODEL
# =========================
sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
sam.to(device=DEVICE)

mask_generator = SamAutomaticMaskGenerator(
    sam,
    points_per_side=32,
    pred_iou_thresh=0.86,
    stability_score_thresh=0.92,
    min_mask_region_area=500
)

print("SAM model loaded on:", DEVICE)


# =========================
# METRIC FUNCTIONS
# =========================
def compute_metrics(gt, pred):
    gt = gt > 0
    pred = pred > 0

    intersection = np.logical_and(gt, pred).sum()
    union = np.logical_or(gt, pred).sum()

    dice = (2 * intersection) / (gt.sum() + pred.sum() + 1e-6)
    iou = intersection / (union + 1e-6)
    accuracy = (gt == pred).sum() / gt.size

    return dice, iou, accuracy


# =========================
# SAM INFERENCE + EVALUATION
# =========================
dice_scores, iou_scores, acc_scores = [], [], []

for i in range(len(X_test)):

    # ----------------------
    # PREPARE IMAGE
    # ----------------------
    image = X_test[i]

    # Convert [0,1] → [0,255]
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)

    # Ensure 3 channels (RGB)
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)

    gt_mask = y_test[i].squeeze()

    # ----------------------
    # SAM MASK GENERATION
    # ----------------------
    masks = mask_generator.generate(image)
    if len(masks) == 0:
        continue

    # Largest mask assumed as iris
    sam_mask = max(masks, key=lambda x: x["area"])["segmentation"]
    sam_mask = sam_mask.astype(np.uint8) * 255

    # ----------------------
    # METRICS
    # ----------------------
    dice, iou, acc = compute_metrics(gt_mask, sam_mask)

    dice_scores.append(dice)
    iou_scores.append(iou)
    acc_scores.append(acc)

    # ----------------------
    # VISUALIZATION
    # ----------------------
    if i < NUM_SHOW:
        plt.figure(figsize=(13, 4))

        plt.subplot(1, 3, 1)
        plt.imshow(image, vmin=0, vmax=255)
        plt.title("Original Image")
        plt.axis("off")

        plt.subplot(1, 3, 2)
        plt.imshow(gt_mask, cmap="gray", vmin=0, vmax=1)
        plt.title("Ground Truth Mask")
        plt.axis("off")

        plt.subplot(1, 3, 3)
        plt.imshow(sam_mask, cmap="gray", vmin=0, vmax=255)
        plt.title(f"SAM Prediction\nDice={dice:.3f}, IoU={iou:.3f}")
        plt.axis("off")

        plt.show()


# =========================
# FINAL RESULTS
# =========================
mean_dice = np.mean(dice_scores)
mean_iou = np.mean(iou_scores)
mean_acc = np.mean(acc_scores)

print("\n📊 SAM FINAL PERFORMANCE (TEST SET)")
print(f"Mean Dice     : {mean_dice:.4f}")
print(f"Mean IoU      : {mean_iou:.4f}")
print(f"Mean Accuracy : {mean_acc:.4f}")

# =========================
# SAVE RESULTS
# =========================
results_path = os.path.join(OUTPUT_DIR, "sam_full_metrics.csv")

np.savetxt(
    results_path,
    [[mean_dice, mean_iou, mean_acc]],
    delimiter=",",
    header="Dice,IoU,Accuracy",
    comments=""
)

print(f"\n✅ Metrics saved to: {results_path}")