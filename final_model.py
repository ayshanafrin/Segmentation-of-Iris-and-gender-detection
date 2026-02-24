import pandas as pd
import numpy as np
import os

# =====================================
# PATHS
# =====================================
PATHS = {
    "U-Net": "output/epoch_metrics.csv",
    "Attention U-Net": "output/attention_unet_epochs.csv",
    "UNETR": "output/unetr_final_metrics.csv",
    "SAM (Inference)": "../sam/output/sam_full_metrics.csv"
}

# =====================================
# HELPER: safe column finder
# =====================================
def find_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

# =====================================
# TRAINED MODELS (last epoch)
# =====================================
def get_final_epoch_metrics(path):
    if not os.path.exists(path):
        print(f"⚠️ File not found: {path}")
        return None

    df = pd.read_csv(path)
    last = df.iloc[-1]

    # Prefer validation metrics if available
    loss_col = find_column(df, ["Val_Loss", "Train_Loss", "loss"])
    acc_col  = find_column(df, ["Val_Accuracy", "Train_Accuracy", "accuracy"])
    dice_col = find_column(df, ["Val_Dice", "Train_Dice", "dice_coef", "Dice"])
    iou_col  = find_column(df, ["Val_IoU", "Train_IoU", "iou_coef", "IoU"])

    return {
        "Loss": last[loss_col] if loss_col else np.nan,
        "Accuracy": last[acc_col] if acc_col else np.nan,
        "Dice": last[dice_col] if dice_col else np.nan,
        "IoU": last[iou_col] if iou_col else np.nan,
    }

# =====================================
# SAM (single-row CSV)
# =====================================
def get_sam_metrics(path):
    if not os.path.exists(path):
        print(f"⚠️ File not found: {path}")
        return None

    df = pd.read_csv(path)
    row = df.iloc[0]

    return {
        "Loss": np.nan,
        "Accuracy": row.get("Accuracy", np.nan),
        "Dice": row.get("Dice", np.nan),
        "IoU": row.get("IoU", np.nan),
    }

# =====================================
# COLLECT ALL MODELS
# =====================================
results = []

for model, path in PATHS.items():
    if model == "SAM (Inference)":
        metrics = get_sam_metrics(path)
    else:
        metrics = get_final_epoch_metrics(path)

    if metrics is not None:
        results.append({"Model": model, **metrics})

# =====================================
# FINAL TABLE
# =====================================
df_final = pd.DataFrame(results)

if df_final.empty:
    raise RuntimeError("❌ No valid results found.")

# Sort by Dice (main segmentation metric)
df_final = df_final.sort_values(by="Dice", ascending=False).reset_index(drop=True)

print("\n📊 FINAL MODEL COMPARISON TABLE")
print(df_final.round(4))

# Save CSV
df_final.to_csv("output/final_model_comparison.csv", index=False)

# =====================================
# BEST MODEL
# =====================================
best = df_final.iloc[0]

print("\n🏆 BEST MODEL")
print(f"Model    : {best['Model']}")
print(f"Dice     : {best['Dice']:.4f}")
print(f"IoU      : {best['IoU']:.4f}")
print(f"Accuracy : {best['Accuracy']:.4f}")
print(f"Loss     : {best['Loss'] if not np.isnan(best['Loss']) else 'N/A'}")