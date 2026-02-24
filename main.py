# main.py
# ============================================
# ENTRY POINT: DATA LOADING + SANITY CHECK
# ============================================

from data_loader import load_data
from sanity_check1 import run_sanity_checks
import dataset_split

def main():
    print("\n🚀 Starting sanity check pipeline\n")

    # Step 1: Load data (or load saved X.npy, y.npy if already created)
    X, y = load_data()

    print("\nData loaded successfully")
    print("Images shape:", X.shape)
    print("Masks  shape:", y.shape)

    # Step 2: Run sanity checks (quantitative + visual)
    run_sanity_checks(X, y)

    print("\n✅ Sanity checks completed successfully")
    print(" Dataset is safe to proceed for splitting & training")

    # Step 3: Dataset split
    # -------------------------------
    print("\n Splitting dataset")
    dataset_split.main()

    print("\nsplitting done")

if __name__ == "__main__":
    main()