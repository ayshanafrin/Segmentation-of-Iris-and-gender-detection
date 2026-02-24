import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

# =====================================
# PATHS
# =====================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "output", "final_model_comparison.csv")
PLOT_DIR = os.path.join(BASE_DIR, "output", "plots")

os.makedirs(PLOT_DIR, exist_ok=True)

# =====================================
# LOAD DATA
# =====================================
df = pd.read_csv(CSV_PATH)

models = df["Model"]
dice_scores = df["Dice"]
iou_scores = df["IoU"]

x = np.arange(len(models))
width = 0.35

# =====================================
# BAR PLOT WITH ENHANCEMENTS
# =====================================
plt.figure(figsize=(9, 5))

bars1 = plt.bar(
    x - width/2,
    dice_scores,
    width,
    label="Dice",
    color="#4C72B0"
)

bars2 = plt.bar(
    x + width/2,
    iou_scores,
    width,
    label="IoU",
    color="#DD8452"
)

# Axis labels & title
plt.xlabel("Model")
plt.ylabel("Score")
plt.title("Comparison of Segmentation Models (Dice & IoU)")

# IMPORTANT: zoom y-axis to show differences
plt.ylim(0.75, 1.0)

# Grid (this makes differences visible)
plt.grid(
    axis="y",
    linestyle="--",
    linewidth=0.6,
    alpha=0.7
)

plt.xticks(x, models)
plt.legend()

# =====================================
# ADD VALUE LABELS ON BARS
# =====================================
def add_labels(bars):
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width()/2,
            height + 0.003,
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

add_labels(bars1)
add_labels(bars2)

# Save & show
plot_path = os.path.join(PLOT_DIR, "dice_iou_model_comparison.png")
plt.tight_layout()
plt.savefig(plot_path, dpi=300)
plt.show()

print(f"✅ Improved plot saved at: {plot_path}")