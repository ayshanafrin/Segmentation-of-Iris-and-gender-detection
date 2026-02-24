# dataset_split.py

import numpy as np
from sklearn.model_selection import train_test_split
from config import SEED

def main():
    X = np.load("X.npy")
    y = np.load("y.npy")

    print("Total samples:", len(X))

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=SEED, shuffle=True
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=2/3, random_state=SEED, shuffle=True
    )

    np.savez(
        "splits.npz",
        X_train=X_train, y_train=y_train,
        X_val=X_val,     y_val=y_val,
        X_test=X_test,   y_test=y_test
    )

    print("✅ Dataset split completed")
    print("Train:", len(X_train))
    print("Val  :", len(X_val))
    print("Test :", len(X_test))


if __name__ == "__main__":
    main()