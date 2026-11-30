from pathlib import Path
import numpy as np
import pandas as pd

# --- 1. Paths ---
PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_PATH    = PROJECT_DIR / "Dataset" / "crops.csv"   # Adjust if crops.csv is directly inside PROJECT_DIR
EMB_DIR     = PROJECT_DIR / "embeddings"
CLEAN_DIR   = PROJECT_DIR / "embeddings_clean"
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

# --- 2. Load table and embeddings ---
df = pd.read_csv(CSV_PATH)
emb_thermal = np.load(EMB_DIR / "dinov3_vits16_thermal.npy")
emb_rgb     = np.load(EMB_DIR / "dinov3_vits16_rgb.npy")

print(f"Total rows loaded: {len(df)}")

# --- 3. Build Boolean Masks ---
# A. Valid Thermal crops (not black border, positive thermal contrast)
mask_thermal = (df["t_black"] < 0.2) & (df["t_contrast"] >= 5.0)

# B. Valid Clean RGB crops (file exists, not black border, detector-confirmed 'owl' or 'smoothed')
mask_rgb_clean = (
    df["rgb_path"].fillna("").ne("") &
    (df["rgb_black"] < 0.2) &
    (df["rgb_source"].isin(["owl", "smoothed"]))
)

# C. Tree-top / Consensus RGB crops (kept separate as hard-negative test set)
mask_rgb_trees = (
    df["rgb_path"].fillna("").ne("") &
    (df["rgb_black"] < 0.2) &
    (~df["rgb_source"].isin(["owl", "smoothed"]))
)

# D. Clean Paired Multimodal (both Thermal AND RGB are clean on the same observation)
mask_paired = mask_thermal & mask_rgb_clean

# --- 4. Save Filtered Embeddings & Matching Metadata CSVs ---
subsets = {
    "thermal_clean": (mask_thermal,   emb_thermal),
    "rgb_clean":     (mask_rgb_clean, emb_rgb),
    "rgb_trees":     (mask_rgb_trees, emb_rgb),
    "paired_thermal":(mask_paired,    emb_thermal),
    "paired_rgb":    (mask_paired,    emb_rgb),
}

for name, (mask, emb_matrix) in subsets.items():
    sub_df = df.loc[mask].reset_index(drop=True)
    sub_emb = emb_matrix[mask.values]
    
    np.save(CLEAN_DIR / f"{name}.npy", sub_emb)
    sub_df.to_csv(CLEAN_DIR / f"{name}.csv", index=False)
    print(f"Saved {name:<15} -> {len(sub_df):>5} samples | shape {sub_emb.shape}")