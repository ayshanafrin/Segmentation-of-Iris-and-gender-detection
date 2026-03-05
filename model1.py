import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf


# ---------------------------------------------------
# LOAD TRAINED MODEL
# ---------------------------------------------------

MODEL_PATH = "/home/labadmin/Rahilafiroz/Aysha/iris/code/output/models/attention_unet_best.keras"

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)


# ---------------------------------------------------
# IMAGE PATH
# ---------------------------------------------------

IMAGE_PATH = "/home/labadmin/Rahilafiroz/Aysha/iris/IrisImage/16/L1.JPG"


# ---------------------------------------------------
# LOAD IMAGE
# ---------------------------------------------------

img = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)

orig = img.copy()

img = cv2.resize(img,(128,128))
img = img / 255.0

img = np.expand_dims(img,-1)
img = np.expand_dims(img,0)


# ---------------------------------------------------
# PREDICT MASK
# ---------------------------------------------------

pred = model.predict(img)[0,:,:,0]

mask = (pred > 0.5).astype(np.uint8)


# ---------------------------------------------------
# MORPHOLOGICAL CLEANING
# ---------------------------------------------------

kernel = np.ones((5,5),np.uint8)

mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


# ---------------------------------------------------
# KEEP LARGEST COMPONENT
# ---------------------------------------------------

num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)

largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

clean_mask = (labels == largest).astype(np.uint8)


# ---------------------------------------------------
# SMOOTH MASK
# ---------------------------------------------------

clean_mask = cv2.GaussianBlur(clean_mask.astype(np.float32),(5,5),0)
clean_mask = (clean_mask > 0.5).astype(np.uint8)


# ---------------------------------------------------
# RESIZE MASK BACK TO ORIGINAL SIZE
# ---------------------------------------------------

clean_mask = cv2.resize(
    clean_mask,
    (orig.shape[1], orig.shape[0]),
    interpolation=cv2.INTER_NEAREST
)


# ---------------------------------------------------
# HOUGH CIRCLE DETECTION
# ---------------------------------------------------

circles = cv2.HoughCircles(
    orig,
    cv2.HOUGH_GRADIENT,
    dp=1.5,
    minDist=100,
    param1=100,
    param2=30,
    minRadius=30,
    maxRadius=150
)


circle_img = cv2.cvtColor(orig, cv2.COLOR_GRAY2BGR)

if circles is not None:

    circles = np.uint16(np.around(circles))

    for x,y,r in circles[0,:1]:

        cv2.circle(circle_img,(x,y),r,(0,255,0),2)
        cv2.circle(circle_img,(x,y),2,(0,0,255),3)


# ---------------------------------------------------
# DISPLAY RESULTS
# ---------------------------------------------------

plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(orig,cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(clean_mask,cmap="gray")
plt.title("Clean Segmentation Mask")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(circle_img[:,:,::-1])
plt.title("Detected Iris Circle")
plt.axis("off")

plt.tight_layout()
plt.show()