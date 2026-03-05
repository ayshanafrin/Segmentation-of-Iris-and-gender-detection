import cv2
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

# ---------------------------------------------------
# CONFIG — same as your main code
# ---------------------------------------------------
FEATURE_DIR = "output/feature_ready"
EXCEL_PATH  = "/home/labadmin/Rahilafiroz/Aysha/iris/code/METADATA.xlsx"
IMAGE_DIR   = "/home/labadmin/Rahilafiroz/Aysha/iris/IrisImage"

# ---------------------------------------------------
# CHECK 1 — Label balance
# ---------------------------------------------------
print("\n" + "="*50)
print("CHECK 1 — LABEL BALANCE")
print("="*50)

df           = pd.read_excel(EXCEL_PATH, header=None)
df.columns   = ["gender"]
df["folder"] = (df.index + 1).astype(str)
df["gender"] = df["gender"].astype(str).str.strip().str.upper()
df["label"]  = df["gender"].map({"M": 0, "F": 1})
df           = df.dropna(subset=["label"])

n_male   = (df["label"] == 0).sum()
n_female = (df["label"] == 1).sum()
total    = len(df)
ratio    = n_male / max(n_female, 1)

print(f"  Total subjects : {total}")
print(f"  Male           : {n_male}  ({n_male/total*100:.1f}%)")
print(f"  Female         : {n_female}  ({n_female/total*100:.1f}%)")
print(f"  M:F ratio      : {ratio:.2f}")

if ratio > 1.5:
    print(f"\n  ⚠  SEVERELY IMBALANCED — too many Males")
    print(f"     Model will just predict Male every time → fake high accuracy")
elif ratio < 0.67:
    print(f"\n  ⚠  SEVERELY IMBALANCED — too many Females")
else:
    print(f"\n  ✓  Balanced enough")

# Plot balance
plt.figure(figsize=(5, 4))
plt.bar(["Male", "Female"], [n_male, n_female],
        color=["#4477cc", "#e05555"])
plt.title("Dataset Balance", fontweight="bold")
plt.ylabel("Number of subjects")
for i, v in enumerate([n_male, n_female]):
    plt.text(i, v + 2, str(v), ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("output/check_balance.png", dpi=150)
plt.show()

# ---------------------------------------------------
# CHECK 2 — Feature ready strips quality
# ---------------------------------------------------
print("\n" + "="*50)
print("CHECK 2 — FEATURE READY STRIP QUALITY")
print("="*50)

label_map = dict(zip(df["folder"], df["label"]))
samples_m = []  # male samples
samples_f = []  # female samples

folders = sorted(
    [f for f in os.listdir(FEATURE_DIR)
     if os.path.isdir(os.path.join(FEATURE_DIR, f))],
    key=lambda x: int(x)
)

for folder in folders:
    if folder not in label_map:
        continue
    label       = label_map[folder]
    folder_path = os.path.join(FEATURE_DIR, folder)
    files       = sorted([f for f in os.listdir(folder_path)
                          if f.endswith(".png")])
    if not files:
        continue
    img = cv2.imread(os.path.join(folder_path, files[0]),
                     cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue
    if label == 0 and len(samples_m) < 4:
        samples_m.append((folder, img))
    if label == 1 and len(samples_f) < 4:
        samples_f.append((folder, img))
    if len(samples_m) >= 4 and len(samples_f) >= 4:
        break

# Show sample strips
fig, axes = plt.subplots(2, 4, figsize=(16, 5))
for i, (folder, img) in enumerate(samples_m):
    axes[0, i].imshow(img, cmap="gray", aspect="auto")
    axes[0, i].set_title(f"MALE  (subj {folder})", fontsize=9)
    axes[0, i].axis("off")
for i, (folder, img) in enumerate(samples_f):
    axes[1, i].imshow(img, cmap="gray", aspect="auto")
    axes[1, i].set_title(f"FEMALE (subj {folder})", fontsize=9)
    axes[1, i].axis("off")
plt.suptitle("Sample Feature-Ready Strips — Male vs Female\n"
             "Do you see any visual difference?",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("output/check_strips.png", dpi=150)
plt.show()
print("  Saved → output/check_strips.png")
print("  LOOK at this image — can YOU tell male from female visually?")
print("  If not, the model cannot either.")

# ---------------------------------------------------
# CHECK 3 — How many images per subject
# ---------------------------------------------------
print("\n" + "="*50)
print("CHECK 3 — IMAGES PER SUBJECT")
print("="*50)

counts = []
for folder in folders:
    folder_path = os.path.join(FEATURE_DIR, folder)
    n = len([f for f in os.listdir(folder_path) if f.endswith(".png")])
    counts.append(n)

counts = np.array(counts)
print(f"  Min images per subject : {counts.min()}")
print(f"  Max images per subject : {counts.max()}")
print(f"  Avg images per subject : {counts.mean():.1f}")
print(f"  Total images           : {counts.sum()}")

# ---------------------------------------------------
# CHECK 4 — Are feature_ready strips actually different from normalized?
# ---------------------------------------------------
print("\n" + "="*50)
print("CHECK 4 — ORIGINAL EYE IMAGE vs STRIP")
print("="*50)

# Show original eye + normalized + feature_ready side by side
test_folder = folders[0]
test_label  = "Male" if label_map.get(test_folder, 0) == 0 else "Female"

# Original image
orig_path = os.path.join(IMAGE_DIR, test_folder)
orig_files = [f for f in os.listdir(orig_path)
              if f.lower().endswith(('.jpg','.jpeg','.png'))]
orig_img  = cv2.imread(os.path.join(orig_path, orig_files[0]))

# Feature ready strip
strip_path = os.path.join(FEATURE_DIR, test_folder)
strip_file = sorted(os.listdir(strip_path))[0]
strip_img  = cv2.imread(os.path.join(strip_path, strip_file),
                        cv2.IMREAD_GRAYSCALE)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].imshow(cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB))
axes[0].set_title(f"Original Eye Image\n(Subject {test_folder} — {test_label})",
                  fontsize=11)
axes[0].axis("off")

axes[1].imshow(strip_img, cmap="gray", aspect="auto")
axes[1].set_title(f"Feature-Ready Strip\n(128×720)", fontsize=11)
axes[1].axis("off")

plt.suptitle("What the model sees", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("output/check_input.png", dpi=150)
plt.show()
print("  Saved → output/check_input.png")

# ---------------------------------------------------
# SUMMARY
# ---------------------------------------------------
print("\n" + "="*50)
print("DIAGNOSIS SUMMARY")
print("="*50)
print(f"  1. Balance    : M={n_male} F={n_female} ratio={ratio:.2f}")
print(f"  2. Strips     : Saved to output/check_strips.png")
print(f"  3. Img/subj   : avg={counts.mean():.1f} total={counts.sum()}")
print(f"  4. Input vis  : Saved to output/check_input.png")
print()
print("  ► NEXT STEP: Look at output/check_strips.png")
print("    Can you visually see a difference between")
print("    Male and Female strips?")
print("    Share the result and we will decide what to do next.")
print("="*50)