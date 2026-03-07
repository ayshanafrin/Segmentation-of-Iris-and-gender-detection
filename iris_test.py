import cv2
import numpy as np
import tensorflow as tf
import sys

MODEL_PATH = "output/model/iris_gender_model.keras"
IMG_SIZE = 224


def crop_iris_region(img):

    mask = img > 10
    coords = np.column_stack(np.where(mask))

    if len(coords)==0:
        return img

    y0,x0 = coords.min(axis=0)
    y1,x1 = coords.max(axis=0)

    return img[y0:y1,x0:x1]


def preprocess(image_path):

    img = cv2.imread(image_path,cv2.IMREAD_GRAYSCALE)

    img = crop_iris_region(img)

    img = cv2.resize(img,(IMG_SIZE,IMG_SIZE))

    img = img.astype(np.float32)/255.0

    img = np.stack([img,img,img],axis=-1)

    img = np.expand_dims(img,axis=0)

    return img


if len(sys.argv)<2:

    print("Usage: python iris_test.py image.png")
    exit()


image_path = sys.argv[1]

print("Loading model...")

model = tf.keras.models.load_model(MODEL_PATH)

img = preprocess(image_path)

pred = model.predict(img)[0][0]

gender = "Female" if pred>0.5 else "Male"

print("\nPrediction:",gender)
print("Confidence:",float(pred))