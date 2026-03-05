import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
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
        raise FileNotFoundError("Image not found")

    return img


# ---------------------------------------------------
# GET MASK
# ---------------------------------------------------

def get_mask(image):

    if os.path.exists(MASK_PATH):

        print("Using dataset mask")

        mask = cv2.imread(MASK_PATH, cv2.IMREAD_GRAYSCALE)

        mask = cv2.resize(
            mask,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

        mask = (mask > 127).astype(np.uint8) * 255

    else:

        print("Using trained model")

        model = load_model(
            MODEL_PATH,
            custom_objects={
                "dice_coef": dice_coef,
                "iou_coef": iou_coef
            },
            compile=False
        )

        resized = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

        inp = resized / 255.0
        inp = np.expand_dims(inp, axis=0)

        mask = model.predict(inp)[0]

        mask = (mask > 0.5).astype(np.uint8)
        mask = mask.squeeze()

        mask = cv2.resize(
            mask,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

        mask = mask * 255

    return mask


# ---------------------------------------------------
# CROP IRIS REGION
# ---------------------------------------------------

def crop_region(image, mask):

    ys, xs = np.where(mask > 0)

    cx = int(np.mean(xs))
    cy = int(np.mean(ys))

    dist = np.sqrt((xs - cx)**2 + (ys - cy)**2)

    iris_radius = int(np.max(dist))

    r = int(iris_radius * 1.3)

    x1 = max(cx - r, 0)
    y1 = max(cy - r, 0)

    x2 = min(cx + r, image.shape[1])
    y2 = min(cy + r, image.shape[0])

    crop_img = image[y1:y2, x1:x2]
    crop_mask = mask[y1:y2, x1:x2]

    crop_mask = (crop_mask > 127).astype(np.uint8) * 255

    return crop_img, crop_mask


# ---------------------------------------------------
# MASK OVERLAY
# ---------------------------------------------------

def create_overlay(image, mask):

    overlay = image.copy()

    green = np.zeros_like(image)
    green[:,:,1] = 255

    pixels = mask > 0

    overlay[pixels] = cv2.addWeighted(
        image[pixels],0.85,
        green[pixels],0.15,
        0
    )

    return overlay


# ---------------------------------------------------
# EXTRACT IRIS
# ---------------------------------------------------

def extract_iris(image, mask):

    mask3 = cv2.merge([mask,mask,mask])

    iris = cv2.bitwise_and(image, mask3)

    return iris


# ---------------------------------------------------
# REMOVE REFLECTION
# ---------------------------------------------------

def remove_reflection(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    reflection = cv2.inRange(gray, 200, 255)

    kernel = np.ones((5,5), np.uint8)
    reflection = cv2.dilate(reflection, kernel, iterations=2)

    cleaned = cv2.inpaint(
        image,
        reflection,
        5,
        cv2.INPAINT_TELEA
    )

    return cleaned


# ---------------------------------------------------
# ENHANCE IRIS
# ---------------------------------------------------

def enhance_iris(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    gray = cv2.bilateralFilter(gray, 9, 75, 75)

    clahe = cv2.createCLAHE(
        clipLimit=3.5,
        tileGridSize=(8,8)
    )

    enhanced = clahe.apply(gray)

    sharpen = np.array([
        [0,-1,0],
        [-1,5,-1],
        [0,-1,0]
    ])

    enhanced = cv2.filter2D(enhanced,-1,sharpen)

    return enhanced


# ---------------------------------------------------
# BOUNDARY DETECTION
# ---------------------------------------------------

def detect_boundary(mask, enhanced):

    contours,_ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    largest = max(contours, key=cv2.contourArea)

    (cx,cy),iris_radius = cv2.minEnclosingCircle(largest)

    cx = int(cx)
    cy = int(cy)
    iris_radius = int(iris_radius)

    pupil_radius = int(iris_radius * 0.35)

    boundary = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    cv2.circle(boundary,(cx,cy),iris_radius,(0,255,0),2)
    cv2.circle(boundary,(cx,cy),pupil_radius,(255,0,0),2)

    return boundary, cx, cy, iris_radius, pupil_radius


# ---------------------------------------------------
# CUT CIRCULAR IRIS
# ---------------------------------------------------

def cut_circular_iris(enhanced, cx, cy, iris_radius):

    circle_mask = np.zeros_like(enhanced)

    cv2.circle(circle_mask,(cx,cy),iris_radius,255,-1)

    iris_circle = cv2.bitwise_and(
        enhanced,
        enhanced,
        mask=circle_mask
    )

    return iris_circle


# ---------------------------------------------------
# DAUGMAN NORMALIZATION
# ---------------------------------------------------

def daugman_normalize(img,cx,cy,r_pupil,r_iris,
                      radial_res=128,angular_res=720):

    normalized = np.zeros((radial_res,angular_res))

    theta = np.linspace(0,2*np.pi,angular_res)

    for i in range(radial_res):

        r = i / radial_res

        for j in range(angular_res):

            angle = theta[j]

            x_p = cx + r_pupil*np.cos(angle)
            y_p = cy + r_pupil*np.sin(angle)

            x_i = cx + r_iris*np.cos(angle)
            y_i = cy + r_iris*np.sin(angle)

            x = int((1-r)*x_p + r*x_i)
            y = int((1-r)*y_p + r*y_i)

            x = np.clip(x,0,img.shape[1]-1)
            y = np.clip(y,0,img.shape[0]-1)

            normalized[radial_res-i-1,j] = img[y,x]

    return normalized


# ---------------------------------------------------
# GABOR FEATURE
# ---------------------------------------------------

def gabor_response(image):

    kernel = cv2.getGaborKernel(
        (31,31),
        4.0,
        np.pi/4,
        10,
        0.5,
        0
    )

    response = cv2.filter2D(
        image.astype(np.float32),
        cv2.CV_32F,
        kernel
    )

    response = cv2.normalize(
        response,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return response.astype(np.uint8)


# ---------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------

original = load_image(IMAGE_PATH)

original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

mask = get_mask(original)

crop_img, crop_mask = crop_region(original, mask)

overlay = create_overlay(crop_img, crop_mask)

iris = extract_iris(crop_img, crop_mask)

clean = remove_reflection(iris)

enhanced = enhance_iris(clean)

boundary, cx, cy, iris_radius, pupil_radius = detect_boundary(crop_mask, enhanced)

iris_circle = cut_circular_iris(enhanced, cx, cy, iris_radius)

normalized = daugman_normalize(
    iris_circle,
    cx,
    cy,
    pupil_radius,
    iris_radius
)

gabor = gabor_response(normalized)


# ---------------------------------------------------
# VISUALIZATION
# ---------------------------------------------------

fig, axes = plt.subplots(4,2, figsize=(10,12))

axes[0,0].imshow(original_rgb)
axes[0,0].set_title("Original Image")
axes[0,0].axis("off")

axes[0,1].imshow(crop_mask,cmap="gray")
axes[0,1].set_title("Predicted / Dataset Mask")
axes[0,1].axis("off")

axes[1,0].imshow(cv2.cvtColor(crop_img,cv2.COLOR_BGR2RGB))
axes[1,0].set_title("Cropped Eye Region")
axes[1,0].axis("off")

axes[1,1].imshow(cv2.cvtColor(overlay,cv2.COLOR_BGR2RGB))
axes[1,1].set_title("Mask Overlay")
axes[1,1].axis("off")

axes[2,0].imshow(cv2.cvtColor(clean,cv2.COLOR_BGR2RGB))
axes[2,0].set_title("Reflection Removed Iris")
axes[2,0].axis("off")

axes[2,1].imshow(enhanced,cmap="gray")
axes[2,1].set_title("Enhanced Iris (CLAHE)")
axes[2,1].axis("off")

axes[3,0].imshow(normalized,cmap="gray",aspect="auto")
axes[3,0].set_title("Daugman Normalized Iris")
axes[3,0].set_xlabel("Angular Direction")
axes[3,0].set_ylabel("Radial Direction")

axes[3,1].imshow(gabor,cmap="gray",aspect="auto")
axes[3,1].set_title("Gabor Feature Response")
axes[3,1].axis("off")


plt.suptitle(
"Iris Segmentation → Enhancement → Boundary → Daugman Normalization → Gabor Features",
fontsize=14
)

plt.tight_layout()

os.makedirs("results",exist_ok=True)

plt.savefig(
"results/iris_full_pipeline.png",
dpi=300
)

plt.show()