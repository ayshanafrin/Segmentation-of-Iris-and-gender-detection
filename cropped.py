import cv2
import numpy as np
import matplotlib.pyplot as plt
import os


# ---------------------------------------------------
# FUNCTION: ZOOM + CROP
# ---------------------------------------------------
def zoom_crop(image, zoom_factor=0.7):

    h, w = image.shape[:2]

    crop_size = int(min(h, w) * zoom_factor)

    start_x = w // 2 - crop_size // 2
    start_y = h // 2 - crop_size // 2

    cropped = image[start_y:start_y + crop_size,
                    start_x:start_x + crop_size]

    return cropped


# ---------------------------------------------------
# MAIN
# ---------------------------------------------------
if __name__ == "__main__":

    # ---------------------------------------------------
    # LOAD IMAGES
    # ---------------------------------------------------
    original = cv2.imread("/home/labadmin/Rahilafiroz/Aysha/iris/IrisImage/1/L1.JPG")
    mask = cv2.imread("/home/labadmin/Rahilafiroz/Aysha/iris/P1_Mask/P1_mask/1/L1.png",
                      cv2.IMREAD_GRAYSCALE)

    # ---------------------------------------------------
    # ZOOM CROP
    # ---------------------------------------------------
    cropped_original = zoom_crop(original)
    cropped_mask = zoom_crop(mask)

    # ---------------------------------------------------
    # CREATE MASK OVERLAY
    # ---------------------------------------------------
    overlay = cropped_original.copy()

    green_layer = np.zeros_like(cropped_original)
    green_layer[:, :, 1] = 255

    mask_pixels = cropped_mask > 0

    overlay[mask_pixels] = cv2.addWeighted(
        cropped_original[mask_pixels],
        0.85,
        green_layer[mask_pixels],
        0.15,
        0
    )

    # ---------------------------------------------------
    # DETECT IRIS BOUNDARY FROM MASK
    # ---------------------------------------------------
    contours, _ = cv2.findContours(
        cropped_mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    largest = max(contours, key=cv2.contourArea)

    (center_x, center_y), iris_radius = cv2.minEnclosingCircle(largest)

    center = (int(center_x), int(center_y))
    iris_radius = int(iris_radius)

    # ---------------------------------------------------
    # DRAW BOUNDARY
    # ---------------------------------------------------
    boundary_overlay = overlay.copy()

    cv2.circle(boundary_overlay, center, iris_radius, (0, 0, 200), 8)

    # ---------------------------------------------------
    # EXTRACT IRIS REGION FROM ORIGINAL IMAGE
    # ---------------------------------------------------
    iris_mask = (cropped_mask > 0).astype(np.uint8)

    iris_mask_3 = cv2.merge([iris_mask, iris_mask, iris_mask])

    iris_only = cropped_original * iris_mask_3

    # Final zoom of iris output
    final_zoom = zoom_crop(iris_only, zoom_factor=0.6)

    # ---------------------------------------------------
    # DISPLAY RESULTS (6 IMAGES, 2 PER ROW)
    # ---------------------------------------------------

    fig, axes = plt.subplots(3,2, figsize=(8,10))

    # Cropped Original
    axes[0,0].imshow(cv2.cvtColor(cropped_original, cv2.COLOR_BGR2RGB))
    axes[0,0].set_title("Cropped Eye Region")
    axes[0,0].set_xlabel("Zoomed eye portion")
    axes[0,0].axis("off")

    # Cropped Mask
    axes[0,1].imshow(cropped_mask, cmap="gray")
    axes[0,1].set_title("Cropped Mask")
    axes[0,1].set_xlabel("Zoomed iris mask")
    axes[0,1].axis("off")

    # Overlay
    axes[1,0].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    axes[1,0].set_title("Mask Overlay")
    axes[1,0].set_xlabel("Mask applied to iris")
    axes[1,0].axis("off")

    # Boundary
    axes[1,1].imshow(cv2.cvtColor(boundary_overlay, cv2.COLOR_BGR2RGB))
    axes[1,1].set_title("Detected Iris Boundary")
    axes[1,1].set_xlabel("Circle fitted from mask")
    axes[1,1].axis("off")

    # Iris Only
    axes[2,0].imshow(cv2.cvtColor(iris_only, cv2.COLOR_BGR2RGB))
    axes[2,0].set_title("Extracted Iris Region")
    axes[2,0].set_xlabel("Iris isolated from eye")
    axes[2,0].axis("off")

    # Final Zoom
    axes[2,1].imshow(cv2.cvtColor(final_zoom, cv2.COLOR_BGR2RGB))
    axes[2,1].set_title("Final Zoomed Iris")
    axes[2,1].set_xlabel("Ready for normalization")
    axes[2,1].axis("off")

    plt.tight_layout()

    # ---------------------------------------------------
    # MAIN TITLE
    # ---------------------------------------------------
    plt.suptitle(
        "Iris Segmentation and Extraction Pipeline",
        fontsize=16,
        y=1.02
    )

    # ---------------------------------------------------
    # SAVE RESULT
    # ---------------------------------------------------
    os.makedirs("results", exist_ok=True)

    save_path = "results/iris_extraction_pipeline.png"

    plt.savefig(save_path, dpi=300, bbox_inches="tight")

    print("Saved at:", save_path)

    plt.show()