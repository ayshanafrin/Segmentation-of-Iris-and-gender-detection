"""
check_images.py
Checks all normalized iris images and reports:
- Unreadable images (corrupted/missing)
- Too dark images (mostly black)
- Too small images (bad crop)
- Empty/blank images
- Summary of bad vs good

Usage: python check_images.py
"""

import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

FEATURE_DIR = "output/normalized"
EXCEL_PATH  = "METADATA.xlsx"

# Thresholds
MIN_MEAN_BRIGHTNESS = 10    # below this = too dark / blank
MIN_STD             = 5     # below this = no texture / blank
MIN_HEIGHT          = 10    # pixels
MIN_WIDTH           = 10    # pixels

print("\n" + "="*55)
print("  IMAGE QUALITY CHECK")
print("="*55)

# Load Excel labels
df = pd.read_excel(EXCEL_PATH, header=None, nrows=705).head(704)
df.columns = ["gender"]
df["folder"] = (df.index + 1).astype(str)
df["gender"] = df["gender"].astype(str).str.strip().str.upper()
label_map    = dict(zip(df["folder"], df["gender"]))

# Get all subject folders
subfolders = sorted(
    [f for f in os.listdir(FEATURE_DIR)
     if os.path.isdir(os.path.join(FEATURE_DIR, f))],
    key=lambda x: int(x) if x.isdigit() else x
)

print(f"\n  Total folders found : {len(subfolders)}")

# Track issues
unreadable  = []   # cannot open
too_dark    = []   # mean brightness < threshold
no_texture  = []   # std dev too low (blank)
too_small   = []   # image too small after crop
good        = []   # all fine

for folder in tqdm(subfolders, desc="  Checking"):
    fp   = os.path.join(FEATURE_DIR, folder)
    imgs = sorted([f for f in os.listdir(fp) if f.lower().endswith(".png")])

    if len(imgs) == 0:
        unreadable.append({
            "folder": folder,
            "file":   "—",
            "issue":  "No PNG files in folder",
            "gender": label_map.get(folder, "?"),
        })
        continue

    for fname in imgs:
        fpath = os.path.join(fp, fname)
        img   = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)

        if img is None:
            unreadable.append({
                "folder": folder,
                "file":   fname,
                "issue":  "Cannot read / corrupted",
                "gender": label_map.get(folder, "?"),
            })
            continue

        h, w = img.shape
        mean = float(np.mean(img))
        std  = float(np.std(img))

        if h < MIN_HEIGHT or w < MIN_WIDTH:
            too_small.append({
                "folder": folder,
                "file":   fname,
                "issue":  f"Too small: {w}×{h}px",
                "mean":   f"{mean:.1f}",
                "std":    f"{std:.1f}",
                "gender": label_map.get(folder, "?"),
            })
        elif mean < MIN_MEAN_BRIGHTNESS:
            too_dark.append({
                "folder": folder,
                "file":   fname,
                "issue":  f"Too dark: mean={mean:.1f}",
                "mean":   f"{mean:.1f}",
                "std":    f"{std:.1f}",
                "gender": label_map.get(folder, "?"),
            })
        elif std < MIN_STD:
            no_texture.append({
                "folder": folder,
                "file":   fname,
                "issue":  f"No texture: std={std:.1f}",
                "mean":   f"{mean:.1f}",
                "std":    f"{std:.1f}",
                "gender": label_map.get(folder, "?"),
            })
        else:
            good.append(fpath)

# ── Summary ──
total_images = len(good) + len(unreadable) + len(too_dark) + len(no_texture) + len(too_small)
bad_all      = unreadable + too_dark + no_texture + too_small

print("\n" + "="*55)
print("  RESULTS SUMMARY")
print("="*55)
print(f"\n  Total images checked : {total_images}")
print(f"  ✅ Good images       : {len(good)}")
print(f"  ❌ Unreadable        : {len(unreadable)}")
print(f"  ❌ Too dark/blank    : {len(too_dark)}")
print(f"  ❌ No texture        : {len(no_texture)}")
print(f"  ❌ Too small         : {len(too_small)}")
print(f"  ❌ TOTAL BAD         : {len(bad_all)}")

# ── Print bad images ──
if bad_all:
    print(f"\n{'─'*65}")
    print(f"  {'Folder':<10} {'File':<12} {'Gender':<8} {'Issue'}")
    print(f"{'─'*65}")
    for item in bad_all:
        print(f"  {item['folder']:<10} {item['file']:<12} "
              f"{item['gender']:<8} {item['issue']}")

    # Save to CSV
    bad_df = pd.DataFrame(bad_all)
    bad_df.to_csv("output/bad_images.csv", index=False)
    print(f"\n  Bad images list saved → output/bad_images.csv")
else:
    print("\n  ✅ All images are readable and good quality!")

# ── Folders with missing images ──
print(f"\n{'─'*55}")
print("  Folders with fewer than 6 images:")
print(f"{'─'*55}")
few_count = 0
for folder in subfolders:
    fp   = os.path.join(FEATURE_DIR, folder)
    imgs = [f for f in os.listdir(fp) if f.lower().endswith(".png")]
    if len(imgs) < 6:
        print(f"  Folder {folder:<6} → {len(imgs)} images  "
              f"(gender: {label_map.get(folder,'?')})")
        few_count += 1

if few_count == 0:
    print("  All folders have 6 images ✅")

print(f"\n{'='*55}")
print("  CHECK COMPLETE")
print(f"{'='*55}\n")