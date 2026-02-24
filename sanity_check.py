# sanity_check.py- to show the overlay images(it will show mask above original)

import numpy as np
import matplotlib.pyplot as plt

X = np.load("X.npy")
y = np.load("y.npy")

def sanity_visual(n=5):
    idxs = np.random.choice(len(X), n, replace=False)
    for i in idxs:
        plt.figure(figsize=(10,3))
        plt.subplot(1,3,1); plt.imshow(X[i]); plt.title("Image"); plt.axis("off")
        plt.subplot(1,3,2); plt.imshow(y[i].squeeze(), cmap="gray"); plt.title("Mask"); plt.axis("off")
        plt.subplot(1,3,3); plt.imshow(X[i]); plt.imshow(y[i].squeeze(), cmap="jet", alpha=0.5); plt.title("Overlay")
        plt.axis("off")
        plt.show()

sanity_visual()