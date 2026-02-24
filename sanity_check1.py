# sanity_check.py

import os
import numpy as np
import matplotlib.pyplot as plt


def run_sanity_checks(X, y, visual_samples=5,
                      save_dir="sanity_outputs"):

    print("\n🔍 RUNNING SANITY CHECKS")

    # ------------------------------------------------
    # Create output directory
    # ------------------------------------------------
    os.makedirs(save_dir, exist_ok=True)

    # -------------------------------
    # 1️⃣ MASK COVERAGE RATIO
    # -------------------------------
    mask_pixels = y.reshape(len(y), -1)
    coverage_ratio = mask_pixels.mean(axis=1)

    print("\n📊 Mask Coverage Statistics")
    print("Min :", coverage_ratio.min())
    print("Max :", coverage_ratio.max())
    print("Mean:", coverage_ratio.mean())
    print("Std :", coverage_ratio.std())

    # -------------------------------
    # 2️⃣ EMPTY MASK CHECK
    # -------------------------------
    empty_masks = (coverage_ratio == 0).sum()
    print("\n🚨 Empty masks found:", empty_masks)

    # -------------------------------
    # 3️⃣ BINARY MASK CHECK
    # -------------------------------
    unique_vals = np.unique(y)
    print("\n🔍 Mask unique values:", unique_vals)

    if not set(unique_vals).issubset({0, 1}):
        print("⚠️ WARNING: Masks are NOT binary")
    else:
        print("✅ Masks are binary")

    # -------------------------------
    # 4️⃣ DISTRIBUTION PLOT (SAVE ONLY)
    # -------------------------------
    plt.figure(figsize=(6,4))
    plt.hist(coverage_ratio, bins=40)
    plt.xlabel("Iris Pixel Ratio")
    plt.ylabel("Number of Images")
    plt.title("Mask Coverage Distribution")
    plt.grid(True)

    hist_path = os.path.join(save_dir, "mask_coverage_distribution.png")
    plt.savefig(hist_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"📁 Saved coverage histogram → {hist_path}")

    # -------------------------------
    # 5️⃣ OVERLAY VISUAL CHECK (SHOW + SAVE)
    # -------------------------------
    idxs = np.random.choice(len(X), visual_samples, replace=False)

    for idx, i in enumerate(idxs):
        plt.figure(figsize=(10,3))

        # ---- Original Image ----
        plt.subplot(1,3,1)
        plt.imshow(X[i])
        plt.title("Image")
        plt.axis("off")

        # ---- Ground Truth Mask ----
        plt.subplot(1,3,2)
        plt.imshow(y[i].squeeze(), cmap="gray")
        plt.title("Mask")
        plt.axis("off")

        # ---- Overlay (EXACTLY like your example) ----
        plt.subplot(1,3,3)
        plt.imshow(X[i])
        plt.imshow(y[i].squeeze(), cmap="jet", alpha=0.5)
        plt.title("Overlay")
        plt.axis("off")

        # ---- SAVE overlay figure ----
        overlay_path = os.path.join(
            save_dir, f"overlay_sample_{idx}.png"
        )
        plt.savefig(overlay_path, dpi=200, bbox_inches="tight")

        # ---- SHOW overlay ----
        plt.show()

        plt.close()

        print(f"📁 Saved overlay → {overlay_path}")

    print(f"\n✅ Sanity overlays SHOWN and SAVED in: {save_dir}")