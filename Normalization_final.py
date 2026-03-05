import cv2
import numpy as np
import os
from tqdm import tqdm
from tensorflow.keras.models import load_model
from models.model_attention_unet import dice_coef, iou_coef


# ---------------------------------------------------
# CONFIG  — mirrors your data_loader.py paths exactly
# ---------------------------------------------------

IMG_SIZE     = 128
RADIAL_RES   = 128
ANGULAR_RES  = 720

ORIGINAL_PATH = "/home/labadmin/Rahilafiroz/Aysha/iris/IrisImage"
MASK_PATH     = "/home/labadmin/Rahilafiroz/Aysha/iris/P1_Mask/P1_mask"
MODEL_PATH    = "output/models/attention_unet_best.keras"

# Output dirs — same folder/file structure as input
OUT_NORM      = "output/normalized"      # raw Daugman strip   (128 × 720)
OUT_FEATURE   = "output/feature_ready"  # feature-ready strip (128 × 720)

os.makedirs(OUT_NORM,    exist_ok=True)
os.makedirs(OUT_FEATURE, exist_ok=True)


# ---------------------------------------------------
# LOAD MODEL ONCE
# ---------------------------------------------------

model = None

def get_model():
    global model
    if model is None:
        print("Loading segmentation model...")
        model = load_model(
            MODEL_PATH,
            custom_objects={"dice_coef": dice_coef, "iou_coef": iou_coef},
            compile=False
        )
    return model


# ---------------------------------------------------
# PIPELINE FUNCTIONS  (same as approved single-image code)
# ---------------------------------------------------

def get_mask(image, folder, base):
    """Try all mask extensions exactly like data_loader does."""
    for ext in [".png", ".jpg", ".jpeg"]:
        p = os.path.join(MASK_PATH, folder, base + ext)
        if os.path.exists(p):
            mask = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask,
                              (image.shape[1], image.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
            return (mask > 127).astype(np.uint8) * 255

    # No mask file found — use model
    m    = get_model()
    inp  = np.expand_dims(
               cv2.resize(image, (IMG_SIZE, IMG_SIZE)) / 255.0, axis=0)
    pred = m.predict(inp, verbose=0)[0]
    mask = (pred > 0.5).astype(np.uint8).squeeze()
    mask = cv2.resize(mask,
                      (image.shape[1], image.shape[0]),
                      interpolation=cv2.INTER_NEAREST) * 255
    return mask


def crop_region(image, mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise ValueError("Empty mask — no iris pixels found")

    cx = int(np.mean(xs));  cy = int(np.mean(ys))
    iris_radius = int(np.max(np.sqrt((xs-cx)**2 + (ys-cy)**2)))
    r  = int(iris_radius * 1.3)

    x1 = max(cx-r, 0);  y1 = max(cy-r, 0)
    x2 = min(cx+r, image.shape[1])
    y2 = min(cy+r, image.shape[0])

    crop_img  = image[y1:y2, x1:x2]
    crop_mask = (mask[y1:y2, x1:x2] > 127).astype(np.uint8) * 255
    return crop_img, crop_mask


def remove_reflection(image):
    gray       = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    reflection = cv2.inRange(gray, 200, 255)
    reflection = cv2.dilate(reflection,
                            np.ones((5,5), np.uint8), iterations=2)
    return cv2.inpaint(image, reflection, 5, cv2.INPAINT_TELEA)


def enhance_iris(image):
    gray     = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray     = cv2.bilateralFilter(gray, 9, 75, 75)
    enhanced = cv2.createCLAHE(clipLimit=3.5,
                                tileGridSize=(8,8)).apply(gray)
    sharpen  = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    return cv2.filter2D(enhanced, -1, sharpen)


def detect_boundary(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8),
                                   cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No contours found in mask")

    largest               = max(contours, key=cv2.contourArea)
    (cx, cy), iris_radius = cv2.minEnclosingCircle(largest)
    cx, cy, iris_radius   = int(cx), int(cy), int(iris_radius)
    pupil_radius          = int(iris_radius * 0.35)
    return cx, cy, iris_radius, pupil_radius


def cut_iris_ring(enhanced, cx, cy, iris_radius, pupil_radius):
    outer = np.zeros_like(enhanced)
    inner = np.zeros_like(enhanced)
    cv2.circle(outer, (cx, cy), iris_radius,  255, -1)
    cv2.circle(inner, (cx, cy), pupil_radius, 255, -1)
    ring = cv2.subtract(outer, inner)
    return cv2.bitwise_and(enhanced, enhanced, mask=ring)


def daugman_normalize(img, cx, cy, r_pupil, r_iris):
    r     = np.linspace(0, 1, RADIAL_RES)[:, np.newaxis]
    theta = np.linspace(0, 2*np.pi, ANGULAR_RES)[np.newaxis, :]

    xs = np.clip(((1-r)*(cx + r_pupil*np.cos(theta)) +
                    r  *(cx + r_iris *np.cos(theta))).astype(int),
                 0, img.shape[1]-1)
    ys = np.clip(((1-r)*(cy + r_pupil*np.sin(theta)) +
                    r  *(cy + r_iris *np.sin(theta))).astype(int),
                 0, img.shape[0]-1)

    return img[ys, xs]   # (RADIAL_RES, ANGULAR_RES)


def build_feature_ready(normalized):
    norm_u8   = normalized.astype(np.uint8)
    clahe_out = cv2.createCLAHE(clipLimit=5.0,
                                 tileGridSize=(4,2)).apply(norm_u8)

    blur  = cv2.GaussianBlur(clahe_out, (0,0), sigmaX=1.2)
    sharp = cv2.addWeighted(clahe_out, 2.5, blur, -1.5, 0)

    def gabor(img, theta):
        k = cv2.getGaborKernel((21,21), 3.0, theta, 6.0, 0.5, 0,
                               ktype=cv2.CV_32F)
        return cv2.filter2D(img.astype(np.float32), cv2.CV_32F, k)

    gmax = np.maximum(
               np.maximum(np.abs(gabor(sharp, 0)),
                          np.abs(gabor(sharp, np.pi/2))),
               np.abs(gabor(sharp, np.pi/4))
           )
    gmax_norm = cv2.normalize(gmax, None, 0, 255,
                              cv2.NORM_MINMAX).astype(np.uint8)
    blended   = cv2.addWeighted(sharp, 0.60, gmax_norm, 0.40, 0)

    hb  = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]], dtype=np.float32)
    out = np.clip(cv2.filter2D(blended, -1, hb), 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------
# PROCESS ONE IMAGE
# ---------------------------------------------------

def process_one(img_path, folder, base):

    image = cv2.imread(img_path)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")

    mask             = get_mask(image, folder, base)
    crop_img, crop_m = crop_region(image, mask)

    iris     = cv2.bitwise_and(crop_img,
                               cv2.merge([crop_m, crop_m, crop_m]))
    clean    = remove_reflection(iris)
    enhanced = enhance_iris(clean)

    cx, cy, r_iris, r_pupil = detect_boundary(crop_m)

    iris_ring  = cut_iris_ring(enhanced, cx, cy, r_iris, r_pupil)
    normalized = daugman_normalize(iris_ring, cx, cy, r_pupil, r_iris)
    feat_ready = build_feature_ready(normalized)

    # Save — mirrors input structure exactly:
    #   output/normalized/21/L1.png
    #   output/feature_ready/21/L1.png
    out_norm = os.path.join(OUT_NORM,    folder, base + ".png")
    out_feat = os.path.join(OUT_FEATURE, folder, base + ".png")

    os.makedirs(os.path.dirname(out_norm), exist_ok=True)
    os.makedirs(os.path.dirname(out_feat), exist_ok=True)

    cv2.imwrite(out_norm, normalized)
    cv2.imwrite(out_feat, feat_ready)


# ---------------------------------------------------
# BATCH LOOP
# Mirrors data_loader.py exactly:
#   folders = sorted(os.listdir(ORIGINAL_PATH), key=lambda x: int(x))
#   for folder → for fname in folder
# ---------------------------------------------------

# skip any stray files in root — only process numeric subject folders
folders = sorted(
    [f for f in os.listdir(ORIGINAL_PATH)
     if os.path.isdir(os.path.join(ORIGINAL_PATH, f))],
    key=lambda x: int(x)
)

total  = 0
failed = []

for folder in tqdm(folders, desc="Folders"):

    folder_path = os.path.join(ORIGINAL_PATH, folder)

    for fname in sorted(os.listdir(folder_path)):

        base, ext = os.path.splitext(fname)

        if ext.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        img_path = os.path.join(folder_path, fname)
        total   += 1

        # Skip already-done — safe to re-run after interruption
        out_feat = os.path.join(OUT_FEATURE, folder, base + ".png")
        if os.path.exists(out_feat):
            continue

        try:
            process_one(img_path, folder, base)

        except Exception as e:
            failed.append((img_path, str(e)))


# ---------------------------------------------------
# SUMMARY
# ---------------------------------------------------

print(f"\n✓  Done.  Processed: {total - len(failed)} / {total}")

if failed:
    print(f"\n✗  Failed ({len(failed)}):")
    for path, err in failed:
        print(f"   {path}  →  {err}")

    os.makedirs("output", exist_ok=True)
    with open("output/failed_images.txt", "w") as f:
        for path, err in failed:
            f.write(f"{path}\t{err}\n")
    print("   Log saved → output/failed_images.txt")