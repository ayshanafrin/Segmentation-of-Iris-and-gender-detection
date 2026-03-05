# data_loader.py

import os, cv2, numpy as np
from tqdm import tqdm
from config import IMG_SIZE, ORIGINAL_PATH, MASK_PATH, VISUAL_DIR

os.makedirs(VISUAL_DIR, exist_ok=True)

def preprocess_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(2.0, (8,8))
    img = clahe.apply(gray)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img / 255.0

def load_data(max_samples=None):
    X, y = [], []
    folders = sorted(os.listdir(ORIGINAL_PATH), key=lambda x: int(x))

    for folder in tqdm(folders, desc="Loading dataset"):
        for fname in os.listdir(f"{ORIGINAL_PATH}/{folder}"):
            base, _ = os.path.splitext(fname)
            img = cv2.imread(f"{ORIGINAL_PATH}/{folder}/{fname}")

            mask = None
            for ext in [".png",".jpg",".jpeg"]:
                p = f"{MASK_PATH}/{folder}/{base}{ext}"
                if os.path.exists(p):
                    mask = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                    break

            if img is None or mask is None:
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = preprocess_image(img)

            mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE),
                              interpolation=cv2.INTER_NEAREST)
            mask = (mask > 127).astype(np.float32)[...,None]

            X.append(img)
            y.append(mask)

    X, y = np.array(X), np.array(y)
    np.save("X.npy", X)
    np.save("y.npy", y)

    return X, y