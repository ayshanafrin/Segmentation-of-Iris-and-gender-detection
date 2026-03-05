import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
from scipy.ndimage import uniform_filter1d, label as ndlabel
from tensorflow.keras.models import load_model
from models.model_attention_unet import dice_coef, iou_coef


# ---------------------------------------------------
# CONFIG
# ---------------------------------------------------

IMG_SIZE = 128

IMAGE_PATH = "/home/labadmin/Rahilafiroz/Aysha/iris/IrisImage/21/L1.JPG"
MASK_PATH  = "/home/labadmin/Rahilafiroz/Aysha/iris/P1_Mask/P1_mask/21/L1.png"

MODEL_PATH = "output/models/attention_unet_best.keras"


# ---------------------------------------------------
# LOAD IMAGE
# ---------------------------------------------------

def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found at: {path}")
    return img


# ---------------------------------------------------
# GET MASK
# ---------------------------------------------------

def get_mask(image):

    if os.path.exists(MASK_PATH):
        print("Using dataset mask")
        mask = cv2.imread(MASK_PATH, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
        mask = (mask > 127).astype(np.uint8) * 255

    else:
        print("Using trained model")
        model = load_model(
            MODEL_PATH,
            custom_objects={"dice_coef": dice_coef, "iou_coef": iou_coef},
            compile=False
        )
        resized = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
        inp     = np.expand_dims(resized / 255.0, axis=0)
        pred    = model.predict(inp)[0]
        mask    = (pred > 0.5).astype(np.uint8).squeeze()
        mask    = cv2.resize(mask, (image.shape[1], image.shape[0]),
                             interpolation=cv2.INTER_NEAREST) * 255

    return mask


# ---------------------------------------------------
# CROP IRIS REGION
# ---------------------------------------------------

def crop_region(image, mask):

    ys, xs = np.where(mask > 0)

    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("Mask is empty — no iris region found.")

    cx = int(np.mean(xs))
    cy = int(np.mean(ys))

    dist        = np.sqrt((xs - cx)**2 + (ys - cy)**2)
    iris_radius = int(np.max(dist))
    r           = int(iris_radius * 1.3)

    x1 = max(cx - r, 0);  y1 = max(cy - r, 0)
    x2 = min(cx + r, image.shape[1])
    y2 = min(cy + r, image.shape[0])

    crop_img  = image[y1:y2, x1:x2]
    crop_mask = (mask[y1:y2, x1:x2] > 127).astype(np.uint8) * 255

    return crop_img, crop_mask


# ---------------------------------------------------
# MASK OVERLAY
# ---------------------------------------------------

def create_overlay(image, mask):
    overlay      = image.copy()
    green        = np.zeros_like(image)
    green[:,:,1] = 255
    pixels       = mask > 0
    overlay[pixels] = cv2.addWeighted(image[pixels], 0.85,
                                      green[pixels], 0.15, 0)
    return overlay


# ---------------------------------------------------
# EXTRACT IRIS
# ---------------------------------------------------

def extract_iris(image, mask):
    mask3 = cv2.merge([mask, mask, mask])
    return cv2.bitwise_and(image, mask3)


# ---------------------------------------------------
# REMOVE REFLECTION
# ---------------------------------------------------

def remove_reflection(image):
    gray       = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    reflection = cv2.inRange(gray, 200, 255)
    kernel     = np.ones((5, 5), np.uint8)
    reflection = cv2.dilate(reflection, kernel, iterations=2)
    return cv2.inpaint(image, reflection, 5, cv2.INPAINT_TELEA)


# ---------------------------------------------------
# ENHANCE IRIS
# ---------------------------------------------------

def enhance_iris(image):
    gray     = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray     = cv2.bilateralFilter(gray, 9, 75, 75)
    clahe    = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    sharpen  = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    return cv2.filter2D(enhanced, -1, sharpen)


# ---------------------------------------------------
# BOUNDARY DETECTION  — returns cx,cy,iris_r,pupil_r
#                       + enhanced image with circles drawn
# ---------------------------------------------------

def detect_boundary(mask, enhanced):

    contours, _ = cv2.findContours(mask.astype(np.uint8),
                                   cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No contours found in mask.")

    largest                  = max(contours, key=cv2.contourArea)
    (cx, cy), iris_radius    = cv2.minEnclosingCircle(largest)
    cx, cy, iris_radius      = int(cx), int(cy), int(iris_radius)
    pupil_radius             = int(iris_radius * 0.35)

    # Draw circles ON the enhanced image (image 5)
    visual = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    cv2.circle(visual, (cx, cy), iris_radius,  (0, 230, 0),   2)   # green  = iris
    cv2.circle(visual, (cx, cy), pupil_radius, (0, 120, 255), 2)   # orange = pupil
    cv2.circle(visual, (cx, cy), 3,            (0, 220, 255), -1)  # centre dot

    return cx, cy, iris_radius, pupil_radius, visual


# ---------------------------------------------------
# CUT IRIS RING
# ---------------------------------------------------

def cut_iris_ring(enhanced, cx, cy, iris_radius, pupil_radius):
    outer = np.zeros_like(enhanced)
    inner = np.zeros_like(enhanced)
    cv2.circle(outer, (cx, cy), iris_radius,  255, -1)
    cv2.circle(inner, (cx, cy), pupil_radius, 255, -1)
    ring_mask = cv2.subtract(outer, inner)
    iris_ring = cv2.bitwise_and(enhanced, enhanced, mask=ring_mask)
    return iris_ring, ring_mask


# ---------------------------------------------------
# DAUGMAN NORMALIZATION  (vectorized)
# ---------------------------------------------------

def daugman_normalize(img, cx, cy, r_pupil, r_iris,
                      radial_res=128, angular_res=720):

    r     = np.linspace(0, 1, radial_res)[:, np.newaxis]
    theta = np.linspace(0, 2 * np.pi, angular_res)[np.newaxis, :]

    x_p = cx + r_pupil * np.cos(theta)
    y_p = cy + r_pupil * np.sin(theta)
    x_i = cx + r_iris  * np.cos(theta)
    y_i = cy + r_iris  * np.sin(theta)

    xs = np.clip(((1-r)*x_p + r*x_i).astype(int), 0, img.shape[1]-1)
    ys = np.clip(((1-r)*y_p + r*y_i).astype(int), 0, img.shape[0]-1)

    return img[ys, xs]   # shape: (radial_res, angular_res)


# ---------------------------------------------------
# FEATURE-READY ENHANCED NORMALIZED
#   Steps:  CLAHE  →  Gabor texture  →  Normalize 0-255
#   This is the final image fed into feature extraction
# ---------------------------------------------------

def build_feature_ready(normalized):

    norm_u8 = normalized.astype(np.uint8)

    # Step 1 — Tight CLAHE: small tiles so crypts & furrows get
    #           strong local contrast boost
    clahe     = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(4, 2))
    clahe_out = clahe.apply(norm_u8)

    # Step 2 — Unsharp mask to pop fine structure before Gabor
    blur     = cv2.GaussianBlur(clahe_out, (0, 0), sigmaX=1.2)
    sharp    = cv2.addWeighted(clahe_out, 2.5, blur, -1.5, 0)

    # Step 3 — Gabor filter bank
    #   • theta=0        → horizontal furrows (circular bands)
    #   • theta=pi/2     → radial fibres / spokes
    #   • theta=pi/4     → diagonal crypts
    def gabor(img, theta):
        k = cv2.getGaborKernel((21, 21), 3.0, theta, 6.0, 0.5, 0,
                               ktype=cv2.CV_32F)
        return cv2.filter2D(img.astype(np.float32), cv2.CV_32F, k)

    g0   = gabor(sharp, 0)
    g90  = gabor(sharp, np.pi / 2)
    g45  = gabor(sharp, np.pi / 4)
    gmax = np.maximum(np.maximum(np.abs(g0), np.abs(g90)), np.abs(g45))

    gmax_norm = cv2.normalize(gmax, None, 0, 255,
                              cv2.NORM_MINMAX).astype(np.uint8)

    # Step 4 — Blend: favour the sharpened CLAHE so texture is
    #           visible but Gabor edges reinforce crypt boundaries
    blended = cv2.addWeighted(sharp, 0.60, gmax_norm, 0.40, 0)

    # Step 5 — High-boost kernel: makes crypt edges crisp
    hb = np.array([[-1, -1, -1],
                   [-1,  9, -1],
                   [-1, -1, -1]], dtype=np.float32)
    feature_ready = cv2.filter2D(blended, -1, hb)

    # Step 6 — Clip any overflow from the kernel
    feature_ready = np.clip(feature_ready, 0, 255).astype(np.uint8)

    return feature_ready, clahe_out, gmax_norm


# ---------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------

original     = load_image(IMAGE_PATH)
original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

mask                    = get_mask(original)
crop_img, crop_mask     = crop_region(original, mask)
overlay                 = create_overlay(crop_img, crop_mask)
iris                    = extract_iris(crop_img, crop_mask)
clean                   = remove_reflection(iris)
enhanced                = enhance_iris(clean)

cx, cy, iris_radius, pupil_radius, enhanced_with_circles = detect_boundary(
    crop_mask, enhanced
)

iris_ring, ring_mask = cut_iris_ring(enhanced, cx, cy, iris_radius, pupil_radius)

normalized = daugman_normalize(
    iris_ring, cx, cy, pupil_radius, iris_radius
)   # shape (128, 720)

feature_ready, clahe_strip, gabor_energy = build_feature_ready(normalized)

H, W = feature_ready.shape   # 128 x 720


# ---------------------------------------------------
# VISUALIZATION  —  3 × 2  grid
#
#  Row 0:  Original            |  Mask
#  Row 1:  Cropped Eye         |  Mask Overlay
#  Row 2:  Enhanced + circles  |  [IMAGE 6] Normalized strip  (plain)
#  --- then a taller final row ---
#  Row 3 (full width):  [IMAGE 7] Feature-ready strip with markings
# ---------------------------------------------------

fig = plt.figure(figsize=(14, 15))

gs_top = fig.add_gridspec(3, 2,
                           hspace=0.35, wspace=0.25,
                           top=0.97, bottom=0.38)

gs_bot = fig.add_gridspec(1, 1,
                           top=0.33, bottom=0.03)

ax00 = fig.add_subplot(gs_top[0, 0])
ax01 = fig.add_subplot(gs_top[0, 1])
ax10 = fig.add_subplot(gs_top[1, 0])
ax11 = fig.add_subplot(gs_top[1, 1])
ax20 = fig.add_subplot(gs_top[2, 0])
ax21 = fig.add_subplot(gs_top[2, 1])   # IMAGE 6
ax_feat = fig.add_subplot(gs_bot[0])   # IMAGE 7  (full width)

# --- Image 1: Original ---
ax00.imshow(original_rgb)
ax00.set_title("① Original Image", fontsize=10, fontweight='bold')
ax00.axis("off")

# --- Image 2: Mask ---
ax01.imshow(crop_mask, cmap="gray")
ax01.set_title("② Predicted / Dataset Mask", fontsize=10, fontweight='bold')
ax01.axis("off")

# --- Image 3: Cropped Eye ---
ax10.imshow(cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB))
ax10.set_title("③ Cropped Eye Region", fontsize=10, fontweight='bold')
ax10.axis("off")

# --- Image 4: Mask Overlay ---
ax11.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
ax11.set_title("④ Mask Overlay", fontsize=10, fontweight='bold')
ax11.axis("off")

# --- Image 5: Enhanced iris WITH circles drawn on it ---
ax20.imshow(cv2.cvtColor(enhanced_with_circles, cv2.COLOR_BGR2RGB))
ax20.set_title("⑤ Enhanced Iris + Detected Boundaries", fontsize=10, fontweight='bold')
ax20.axis("off")
p1 = mpatches.Patch(color='lime',       label=f'Iris   r={iris_radius}px')
p2 = mpatches.Patch(color='dodgerblue', label=f'Pupil  r={pupil_radius}px')
ax20.legend(handles=[p1, p2], loc='lower left', fontsize=7,
            framealpha=0.65, facecolor='black', labelcolor='white')

# --- Image 6: Raw Daugman Normalized Strip ---
ax21.imshow(normalized, cmap="gray", aspect="auto", origin="upper",
            extent=[0, 360, H, 0])

# Angle markers
for angle, lbl in [(0,'0°'),(90,'90°'),(180,'180°'),(270,'270°'),(355,'360°')]:
    ax21.axvline(x=angle, color='white', linewidth=0.7, linestyle='--', alpha=0.45)
    ax21.text(angle+1, H+4, lbl, fontsize=7, color='white', va='top')

# Radial zone bands
ax21.axhspan(0,        H*0.25, alpha=0.10, color='dodgerblue')
ax21.axhspan(H*0.75,   H,      alpha=0.10, color='lime')
ax21.annotate('Pupil edge', xy=(5, H*0.12), fontsize=7, color='dodgerblue',
              bbox=dict(boxstyle='round,pad=0.15', fc='black', alpha=0.5))
ax21.annotate('Iris edge',  xy=(5, H*0.88), fontsize=7, color='lime',
              bbox=dict(boxstyle='round,pad=0.15', fc='black', alpha=0.5))

ax21.set_xlim(0, 370);  ax21.set_ylim(H+8, -4)
ax21.set_title("⑥ Daugman Normalized Iris Strip  (raw)", fontsize=10, fontweight='bold')
ax21.set_xlabel("Angular direction (°)", fontsize=8)
ax21.set_ylabel("Pupil → Iris", fontsize=8)
ax21.tick_params(labelsize=7)


# =================================================================
# --- Image 7: Feature-Ready Enhanced Normalized (full width) ---
#              Pure grayscale — no colour overlays
# =================================================================

ax_feat.imshow(feature_ready, cmap="gray", aspect="auto", origin="upper",
               extent=[0, 360, H, 0])

# ── Subtle white dashed zone dividers (lines only, no colour fill) ──
for y_div, lbl, side in [
    (H*0.20, 'Pupil edge  (r≈0)',          'left'),
    (H*0.50, 'Inner iris zone',             'left'),
    (H*0.80, 'Mid iris / primary texture',  'left'),
]:
    ax_feat.axhline(y=y_div, color='white', linewidth=0.7,
                    linestyle='--', alpha=0.45)
    ax_feat.text(3, y_div - 2, lbl, fontsize=6.5, color='white',
                 va='bottom',
                 bbox=dict(boxstyle='round,pad=0.15', fc='black', alpha=0.45))

ax_feat.text(3, H - 3, 'Iris boundary  (r≈1)', fontsize=6.5, color='white',
             va='bottom',
             bbox=dict(boxstyle='round,pad=0.15', fc='black', alpha=0.45))

# ── Angle guide lines (white, very faint) ────────────────────────
for angle, lbl in [(0,'0°'),(45,'45°'),(90,'90°'),(135,'135°'),
                    (180,'180°'),(225,'225°'),(270,'270°'),(315,'315°'),(355,'360°')]:
    ax_feat.axvline(x=angle, color='white', linewidth=0.5,
                    linestyle='--', alpha=0.25)
    ax_feat.text(angle + 0.5, H + 5, lbl, fontsize=6, color='gray', va='top')

# ── Auto-detect texture feature columns ──────────────────────────
mid_strip  = feature_ready[int(H*0.25):int(H*0.75), :]
col_mean   = mid_strip.mean(axis=0)
smoothed   = uniform_filter1d(col_mean, size=18)
threshold  = smoothed.mean() + smoothed.std() * 0.75
peaks      = smoothed > threshold
labeled, n = ndlabel(peaks)

feature_centres = []
for k in range(1, n+1):
    region = np.where(labeled == k)[0]
    if len(region) > 5:
        feature_centres.append(int(region.mean()))

feature_centres = feature_centres[:8]

for i, col in enumerate(feature_centres):
    angle_deg = col * 360 / W
    ax_feat.axvline(x=angle_deg, color='white', linewidth=0.9,
                    linestyle=':', alpha=0.6)
    ax_feat.annotate(
        f'F{i+1}',
        xy        = (angle_deg, H * 0.50),
        fontsize  = 7,
        color     = 'white',
        ha        = 'center',
        fontweight= 'bold',
        bbox      = dict(boxstyle='round,pad=0.2', fc='black', alpha=0.55)
    )

# ── Radial direction arrow (white) ───────────────────────────────
ax_feat.annotate('',
                 xy=(358, H - 4), xytext=(358, 4),
                 arrowprops=dict(arrowstyle='->', color='white', lw=1.2))
ax_feat.text(360.5, H // 2, 'Radial\n(pupil→iris)',
             fontsize=6, color='white', va='center', rotation=90)

# ── Row intensity profile (white/gray) ───────────────────────────
row_mean  = feature_ready.mean(axis=1)
row_norm  = (row_mean - row_mean.min()) / (row_mean.max() - row_mean.min() + 1e-6)
profile_x = row_norm * 22
profile_y = np.linspace(0, H, len(row_mean))
ax_feat.fill_betweenx(profile_y, 0, profile_x,
                      color='white', alpha=0.18, linewidth=0)
ax_feat.plot(profile_x, profile_y, color='white', linewidth=0.8, alpha=0.5)
ax_feat.text(2, -3, 'Intensity\nprofile', fontsize=6, color='white', va='bottom')

ax_feat.set_xlim(0, 395)
ax_feat.set_ylim(H + 10, -8)

ax_feat.set_title(
    "⑦  Feature-Ready Enhanced Normalized Iris  "
    "— CLAHE + Gabor Blend  |  Input to Feature Extraction",
    fontsize=10, fontweight='bold'
)
ax_feat.set_xlabel("Angular direction  (0° → 360°)", fontsize=9)
ax_feat.set_ylabel("Pupil  →  Iris  (radial)", fontsize=9)
ax_feat.tick_params(labelsize=7)

# ── Legend (grayscale only) ───────────────────────────────────────
handles = [
    mpatches.Patch(color='white', alpha=0.6, label='Zone dividers  (radial bands)'),
    mpatches.Patch(color='white', alpha=0.9, label='Detected texture features  F1–F8'),
    mpatches.Patch(color='white', alpha=0.3, label='Radial intensity profile'),
]
ax_feat.legend(handles=handles, loc='upper right', fontsize=6.5,
               framealpha=0.6, facecolor='black', labelcolor='white',
               ncol=1, borderpad=0.6)

plt.suptitle(
    "Iris Recognition Pipeline  —  Segmentation → Enhancement → Daugman Normalization → Feature Extraction",
    fontsize=11, fontweight="bold", y=0.995
)

os.makedirs("results", exist_ok=True)
plt.savefig("results/iris_full_pipeline.png", dpi=300, bbox_inches="tight")
print("Saved → results/iris_full_pipeline.png")

plt.show()