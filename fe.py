import cv2
import numpy as np
import os
import pandas as pd
from tqdm import tqdm


# ═══════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════

FEATURE_DIR  = "output/feature_ready"   # strips from batch_normalize.py
OUT_CODES    = "output/iris_codes.npy"  # save extracted iris codes
OUT_MASKS    = "output/iris_masks.npy"  # save masks
OUT_LABELS   = "output/labels.npy"      # save labels
OUT_SUBJECTS = "output/subject_ids.npy" # save subject ids
EXCEL_PATH   = "/home/labadmin/Rahilafiroz/Aysha/iris/code/METADATA.xlsx"

IMG_H        = 128
IMG_W        = 720

# Daugman iris code settings
N_RADIAL     = 8
N_ANGULAR    = 128
CODE_LENGTH  = N_RADIAL * N_ANGULAR * 2   # = 2048 bits

os.makedirs("output", exist_ok=True)


# ═══════════════════════════════════════════════════════════════════
# STEP 1 — LOAD LABELS
# ═══════════════════════════════════════════════════════════════════

def load_labels(excel_path):

    df           = pd.read_excel(excel_path, header=None)
    df.columns   = ["gender"]
    df["folder"] = (df.index + 1).astype(str)
    df["gender"] = df["gender"].astype(str).str.strip().str.upper()
    df["label"]  = df["gender"].map({"M": 0, "F": 1})
    df           = df.dropna(subset=["label"])
    df["label"]  = df["label"].astype(int)

    print(f"\nTotal subjects : {len(df)}")
    print(f"  Male   (0)  : {(df['label']==0).sum()}")
    print(f"  Female (1)  : {(df['label']==1).sum()}")

    return df


# ═══════════════════════════════════════════════════════════════════
# STEP 2 — LOAD STRIPS
# ═══════════════════════════════════════════════════════════════════

def load_strips(feature_dir, df_labels):
    """
    Load feature-ready strips saved by batch_normalize.py
    """
    label_map   = dict(zip(df_labels["folder"], df_labels["label"]))
    strips      = []
    y           = []
    subject_ids = []

    folders = sorted(
        [f for f in os.listdir(feature_dir)
         if os.path.isdir(os.path.join(feature_dir, f))],
        key=lambda x: int(x)
    )

    for folder in tqdm(folders, desc="Loading strips"):

        if folder not in label_map:
            continue

        label       = label_map[folder]
        folder_path = os.path.join(feature_dir, folder)

        for fname in sorted(os.listdir(folder_path)):

            if not fname.lower().endswith(".png"):
                continue

            img = cv2.imread(
                os.path.join(folder_path, fname),
                cv2.IMREAD_GRAYSCALE
            )
            if img is None:
                continue

            img = cv2.resize(img, (IMG_W, IMG_H))
            strips.append(img)
            y.append(label)
            subject_ids.append(int(folder))

    strips      = np.array(strips,      dtype=np.uint8)
    y           = np.array(y)
    subject_ids = np.array(subject_ids)

    print(f"\nLoaded {len(strips)} strips")
    print(f"  Male   (0) : {(y==0).sum()}")
    print(f"  Female (1) : {(y==1).sum()}")
    print(f"  Shape      : {strips[0].shape}")

    return strips, y, subject_ids


# ═══════════════════════════════════════════════════════════════════
# STEP 3 — DAUGMAN IRIS CODE VECTORIZATION
# ═══════════════════════════════════════════════════════════════════

def generate_iris_codes(strips):
    """
    Generate Daugman iris codes for ALL strips.
    Fully vectorized using numpy broadcasting.

    Input:  strips shape (N, 128, 720)
    Output:
        codes shape (N, 2048) — binary iris code vectors
        masks shape (N, 2048) — validity masks
    """

    N = len(strips)

    patch_h = IMG_H // N_RADIAL    # 128 / 8  = 16 pixels
    patch_w = IMG_W // N_ANGULAR   # 720 / 128 = 5 pixels

    H_trim  = N_RADIAL  * patch_h  # 128
    W_trim  = N_ANGULAR * patch_w  # 640

    print(f"\nIris Code Vectorization:")
    print(f"  Strips          : {N} images")
    print(f"  Patch size      : {patch_h} × {patch_w} pixels")
    print(f"  Patches         : {N_RADIAL} radial × {N_ANGULAR} angular"
          f" = {N_RADIAL*N_ANGULAR} patches")
    print(f"  Bits per patch  : 2 (from quadrature Gabor phase)")
    print(f"  Total bits      : {N_RADIAL*N_ANGULAR*2} = iris code length")

    # ── Trim and reshape ALL strips into patches ──────────────────
    strips_trim = strips[:, :H_trim, :W_trim].astype(np.float32)
    # shape: (N, 128, 640)

    patches = strips_trim.reshape(
        N, N_RADIAL, patch_h, N_ANGULAR, patch_w
    ).transpose(0, 1, 3, 2, 4)
    # shape: (N, 8, 128, 16, 5)

    # ── FIX: Build Gabor kernels manually ────────────────────────
    # cv2.getGaborKernel takes (width, height) and rounds to odd size,
    # which causes shape mismatches. We build exact (patch_h, patch_w)
    # kernels manually instead.
    y_coords = np.arange(patch_h, dtype=np.float32) - patch_h // 2  # (16,)
    x_coords = np.arange(patch_w, dtype=np.float32) - patch_w // 2  # (5,)
    yy, xx   = np.meshgrid(y_coords, x_coords, indexing='ij')        # (16, 5)

    sigma  = 2.0
    lam    = 4.0
    gamma  = 0.5
    theta  = 0.0

    x_rot  = xx * np.cos(theta) + yy * np.sin(theta)
    y_rot  = -xx * np.sin(theta) + yy * np.cos(theta)

    gauss  = np.exp(-(x_rot**2 + (gamma**2) * y_rot**2) / (2 * sigma**2))
    k_real = (gauss * np.cos(2 * np.pi * x_rot / lam)).astype(np.float32)  # (16, 5)
    k_imag = (gauss * np.sin(2 * np.pi * x_rot / lam)).astype(np.float32)  # (16, 5)

    # ── Apply kernels to ALL patches simultaneously ───────────────
    # Broadcasting: (N,8,128,16,5) * (1,1,1,16,5) → sum axes (3,4)
    real_resp = np.sum(
        patches * k_real[np.newaxis, np.newaxis, np.newaxis, :, :],
        axis=(3, 4)
    )
    # shape: (N, 8, 128)

    imag_resp = np.sum(
        patches * k_imag[np.newaxis, np.newaxis, np.newaxis, :, :],
        axis=(3, 4)
    )
    # shape: (N, 8, 128)

    # ── Phase → 2 bits per patch (vectorized) ────────────────────
    bit1 = (real_resp < 0).astype(np.uint8)   # (N, 8, 128)
    bit2 = (imag_resp < 0).astype(np.uint8)   # (N, 8, 128)

    # Flatten: (N, 8, 128) → (N, 1024)
    bit1_flat = bit1.reshape(N, -1)
    bit2_flat = bit2.reshape(N, -1)

    # Interleave bits → (N, 2048)
    codes          = np.empty((N, CODE_LENGTH), dtype=np.uint8)
    codes[:, 0::2] = bit1_flat
    codes[:, 1::2] = bit2_flat

    # ── Generate validity masks ───────────────────────────────────
    patch_std      = np.std(patches, axis=(3, 4))   # (N, 8, 128)
    mask_bits      = (patch_std > 5.0).astype(np.uint8)
    mask_flat      = mask_bits.reshape(N, -1)        # (N, 1024)

    masks          = np.empty((N, CODE_LENGTH), dtype=np.uint8)
    masks[:, 0::2] = mask_flat
    masks[:, 1::2] = mask_flat

    print(f"\nDone:")
    print(f"  Iris codes shape : {codes.shape}")
    print(f"  Masks shape      : {masks.shape}")
    print(f"  Avg valid bits   : {masks.mean()*100:.1f}%")

    return codes, masks


# ═══════════════════════════════════════════════════════════════════
# STEP 4 — BALANCE CLASSES (undersample majority)
# ═══════════════════════════════════════════════════════════════════

def balance_classes(codes, masks, y, subject_ids, strips, seed=42):
    """
    Undersample the majority class so Male == Female sample count.
    Randomly drops excess samples from the majority class.
    """
    np.random.seed(seed)

    male_idx   = np.where(y == 0)[0]
    female_idx = np.where(y == 1)[0]

    n_min = min(len(male_idx), len(female_idx))

    male_idx_bal   = np.random.choice(male_idx,   n_min, replace=False)
    female_idx_bal = np.random.choice(female_idx, n_min, replace=False)

    keep = np.sort(np.concatenate([male_idx_bal, female_idx_bal]))

    print(f"\nClass Balancing (random undersampling):")
    print(f"  Before → Male: {len(male_idx)}  Female: {len(female_idx)}"
          f"  Total: {len(y)}")
    print(f"  After  → Male: {n_min}  Female: {n_min}"
          f"  Total: {n_min*2}")

    return (
        codes[keep],
        masks[keep],
        y[keep],
        subject_ids[keep],
        strips[keep]
    )


# ═══════════════════════════════════════════════════════════════════
# STEP 5 — VISUALIZE ONE IRIS CODE
# ═══════════════════════════════════════════════════════════════════

def visualize(strip, code, mask, label):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(14, 8))

    axes[0].imshow(strip, cmap="gray", aspect="auto")
    axes[0].set_title(
        f"Feature-Ready Strip (128×720) — "
        f"{'Male' if label==0 else 'Female'}",
        fontsize=11, fontweight="bold"
    )
    axes[0].axis("off")

    axes[1].imshow(code.reshape(32, 64), cmap="binary", aspect="auto")
    axes[1].set_title(
        f"Iris Code — {CODE_LENGTH} bits  "
        f"(ones={code.sum()}  zeros={CODE_LENGTH-code.sum()})",
        fontsize=11, fontweight="bold"
    )
    axes[1].axis("off")

    axes[2].imshow(mask.reshape(32, 64), cmap="binary", aspect="auto")
    axes[2].set_title(
        f"Validity Mask — {mask.sum()} / {CODE_LENGTH} bits valid",
        fontsize=11, fontweight="bold"
    )
    axes[2].axis("off")

    plt.suptitle(
        "Feature Extraction — Daugman Iris Code Vectorization",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig("output/iris_code_sample.png",
                dpi=150, bbox_inches="tight")
    print("Saved → output/iris_code_sample.png")
    plt.show()


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

print("\n" + "="*55)
print("STEP 2 — FEATURE EXTRACTION")
print("Input  : output/feature_ready/ (strips)")
print("Output : output/iris_codes.npy (iris codes)")
print("="*55)

# Load labels
df_labels = load_labels(EXCEL_PATH)

# Load strips
strips, y, subject_ids = load_strips(FEATURE_DIR, df_labels)

# Generate iris codes — fully vectorized
codes, masks = generate_iris_codes(strips)

# Balance classes — undersample majority to match minority
codes, masks, y, subject_ids, strips = balance_classes(
    codes, masks, y, subject_ids, strips
)

# Save everything
np.save(OUT_CODES,    codes)
np.save(OUT_MASKS,    masks)
np.save(OUT_LABELS,   y)
np.save(OUT_SUBJECTS, subject_ids)
np.save("output/strips.npy", strips)

print(f"\n✅ Saved:")
print(f"  {OUT_CODES}    — iris codes  {codes.shape}")
print(f"  {OUT_MASKS}    — masks       {masks.shape}")
print(f"  output/strips.npy     — strips      {strips.shape}")
print(f"  {OUT_LABELS}   — labels      {y.shape}")
print(f"  {OUT_SUBJECTS} — subject ids {subject_ids.shape}")

# Visualize one sample
import matplotlib.pyplot as plt
visualize(strips[0], codes[0], masks[0], y[0])

print("\n✅ Feature extraction complete!")
print("   Next step → run: python gender_classification.py")