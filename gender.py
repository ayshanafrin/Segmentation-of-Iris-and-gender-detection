"""
data_check.py — Run this FIRST before training
Checks: Excel labels + disk folders + images per subject
Usage: python data_check.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import Counter

FEATURE_DIR = "output/normalized"
EXCEL_PATH  = "METADATA.xlsx"
OUT_DIR     = "output/model"
os.makedirs(OUT_DIR, exist_ok=True)

print("\n" + "="*55)
print("  DATA CHECK REPORT")
print("="*55)

# ══════════════════════════════════════════════
# CHECK 1 — Excel labels
# ══════════════════════════════════════════════
print("\n── CHECK 1: Excel Labels ──")
df = pd.read_excel(EXCEL_PATH, header=None, nrows=705)
df = df.head(704)   # strictly rows 1–704 only
df.columns = ["gender"]
df["folder"] = (df.index + 1).astype(str)
df["gender_clean"] = (
    df["gender"].astype(str)
    .str.strip()
    .str.replace(r'\s+', '', regex=True)
    .str.replace(r'[^\x00-\x7F]', '', regex=True)
    .str.upper()
)
df["label"] = df["gender_clean"].map(
    {"M": 0, "F": 1, "MALE": 0, "FEMALE": 1, "0": 0, "1": 1}
)

bad = df["label"].isna().sum()
print(f"  Total Excel rows  : {len(df)}")
print(f"  Unique values     : {df['gender_clean'].unique().tolist()}")
print(f"  Male  (M→0)       : {(df['label']==0).sum()}")
print(f"  Female(F→1)       : {(df['label']==1).sum()}")
print(f"  Bad/unmapped rows : {bad}")
if bad > 0:
    print(f"  Bad values        : {df.loc[df['label'].isna(),'gender_clean'].unique().tolist()}")
    print(f"  Bad folders       : {df.loc[df['label'].isna(),'folder'].tolist()}")
    df = df.dropna(subset=["label"])
else:
    print(f"  Status            : ALL LABELS CLEAN")

df["label"] = df["label"].astype(int)
label_map = dict(zip(df["folder"], df["label"]))

# ══════════════════════════════════════════════
# CHECK 2 — Disk folders
# ══════════════════════════════════════════════
print("\n── CHECK 2: Disk Folders ──")
if not os.path.exists(FEATURE_DIR):
    print(f"  ERROR: {FEATURE_DIR} not found!")
    exit()

disk_folders  = sorted(
    [f for f in os.listdir(FEATURE_DIR)
     if os.path.isdir(os.path.join(FEATURE_DIR, f))],
    key=lambda x: int(x) if x.isdigit() else x
)
excel_folders = set(df["folder"].tolist())   # master: folders 1–704
disk_set      = set(disk_folders)
matched       = excel_folders & disk_set     # must exist in BOTH
no_images     = excel_folders - disk_set     # in Excel but no images
extra_disk    = disk_set - excel_folders     # beyond 704 → IGNORED

print(f"  Excel rows (master)         : {len(excel_folders)}  ← folders 1–704")
print(f"  Matched on disk             : {len(matched)}")
print(f"  Missing images on disk      : {len(no_images)}  ← skipped")
print(f"  Extra disk folders (ignored): {len(extra_disk)}  ← not in Excel")

matched_df = df[df["folder"].isin(matched)]
print(f"\n  Usable Male                 : {(matched_df['label']==0).sum()}")
print(f"  Usable Female               : {(matched_df['label']==1).sum()}")
print(f"  TOTAL USABLE                : {len(matched_df)} / 704")

# ══════════════════════════════════════════════
# CHECK 3 — Images per folder
# ══════════════════════════════════════════════
print("\n── CHECK 3: Images Per Folder ──")
img_counts    = []
empty_folders = []
zero_img_labs = []

for folder in sorted(matched, key=lambda x: int(x) if x.isdigit() else x):
    fp    = os.path.join(FEATURE_DIR, folder)
    imgs  = [f for f in os.listdir(fp) if f.lower().endswith(".png")]
    count = len(imgs)
    img_counts.append((folder, count, label_map[folder]))
    if count == 0:
        empty_folders.append(folder)

counts_only = [c for _, c, _ in img_counts]
print(f"  Total images            : {sum(counts_only)}")
print(f"  Min images per folder   : {min(counts_only)}")
print(f"  Max images per folder   : {max(counts_only)}")
print(f"  Avg images per folder   : {sum(counts_only)/len(counts_only):.1f}")
print(f"  Empty folders (0 imgs)  : {len(empty_folders)}")
if empty_folders:
    print(f"  Empty folder list       : {empty_folders}")

dist = Counter(counts_only)
print(f"\n  Distribution:")
for k in sorted(dist.keys()):
    bar = "█" * min(dist[k], 40)
    print(f"    {k:>3} imgs : {dist[k]:>4} folders  {bar}")

# ══════════════════════════════════════════════
# CHECK 4 — Per-label image count
# ══════════════════════════════════════════════
print("\n── CHECK 4: Images per Label ──")
male_imgs   = sum(c for _, c, l in img_counts if l == 0)
female_imgs = sum(c for _, c, l in img_counts if l == 1)
print(f"  Male   images total : {male_imgs}")
print(f"  Female images total : {female_imgs}")
print(f"  Total images        : {male_imgs + female_imgs}")
ratio = female_imgs / male_imgs if male_imgs > 0 else 0
print(f"  F/M ratio           : {ratio:.2f}  {'(balanced)' if 0.8<ratio<1.2 else '(IMBALANCED — class weights needed)'}")

# ══════════════════════════════════════════════
# SAVE REPORT IMAGE
# ══════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Data Check Report — Iris Gender Dataset",
             fontsize=15, fontweight="bold")

# Plot 1: Label distribution bar
male_n   = (matched_df["label"]==0).sum()
female_n = (matched_df["label"]==1).sum()
bar_colors = ["#4C72B0" if l==0 else "#DD8452"
              for _, _, l in img_counts]
axes[0,0].bar(range(len(img_counts)), [1]*len(img_counts),
              color=bar_colors, width=1.0, edgecolor="none")
axes[0,0].set_title("All Usable Subjects (Blue=Male, Orange=Female)",
                    fontsize=11, fontweight="bold")
axes[0,0].set_xlabel("Subject index")
axes[0,0].set_yticks([])
axes[0,0].legend(handles=[
    mpatches.Patch(color="#4C72B0", label=f"Male   = {male_n}"),
    mpatches.Patch(color="#DD8452", label=f"Female = {female_n}"),
], fontsize=10)

# Plot 2: Pie chart
axes[0,1].pie([male_n, female_n],
              labels=[f"Male\n{male_n}", f"Female\n{female_n}"],
              colors=["#4C72B0","#DD8452"],
              autopct="%1.1f%%", startangle=90,
              textprops={"fontsize":12})
axes[0,1].set_title("Label Distribution", fontsize=11, fontweight="bold")

# Plot 3: Images per folder histogram
axes[1,0].hist(counts_only, bins=range(min(counts_only), max(counts_only)+2),
               color="#55A868", edgecolor="black", alpha=0.8)
axes[1,0].set_title("Images per Subject Folder", fontsize=11, fontweight="bold")
axes[1,0].set_xlabel("Number of images")
axes[1,0].set_ylabel("Number of folders")
axes[1,0].axvline(np.mean(counts_only), color="red",
                  linestyle="--", lw=2,
                  label=f"Mean = {np.mean(counts_only):.1f}")
axes[1,0].legend(fontsize=10)
axes[1,0].grid(alpha=0.3)

# Plot 4: Summary table
axes[1,1].axis("off")
summary = [
    ["Metric",                  "Value",                        "Status"],
    ["Excel rows (master)",     "704",                          "OK"],
    ["Bad labels",              str(bad),                       "OK" if bad==0 else "FIX"],
    ["Matched on disk",         str(len(matched)),              "OK"],
    ["Missing (no images)",     str(len(no_images)),            "INFO"],
    ["Extra disk (ignored)",    str(len(extra_disk)),           "INFO"],
    ["Total images",            str(sum(counts_only)),          "OK"],
    ["Avg imgs/subject",        f"{np.mean(counts_only):.1f}",  "OK"],
    ["Male subjects",           str(male_n),                    "OK"],
    ["Female subjects",         str(female_n),                  "OK"],
    ["Male images",             str(male_imgs),                 "OK"],
    ["Female images",           str(female_imgs),               "OK"],
    ["Class balance (F/M)",     f"{ratio:.2f}",                 "OK" if 0.7<ratio<1.3 else "IMBALANCED"],
]
tbl = axes[1,1].table(
    cellText=summary[1:],
    colLabels=summary[0],
    cellLoc="center", loc="center"
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1.2, 1.6)
# Color status column
for row_idx in range(1, len(summary)):
    status = summary[row_idx][2]
    color  = "#d4edda" if status=="OK" else "#fff3cd" if status=="INFO" else "#f8d7da"
    tbl[row_idx, 2].set_facecolor(color)
axes[1,1].set_title("Summary Table", fontsize=11, fontweight="bold")

plt.tight_layout()
out_path = os.path.join(OUT_DIR, "data_check_report.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
plt.close()

print(f"\n  Report saved → {out_path}")
print("\n" + "="*55)
print("  DATA CHECK COMPLETE")
print("="*55)
print("\n  If all statuses are OK → safe to run iris_gender_train.py")