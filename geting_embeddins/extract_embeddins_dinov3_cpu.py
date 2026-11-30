import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoImageProcessor, AutoModel

# --- 1. Local Paths (Update these to your local folders) ---
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "Dataset" / "crops_all"   # Onde estão as pastas thermal/ e rgb/
CSV_PATH = PROJECT_DIR / "Dataset" / "crops.csv"   # Onde está o crops.csv (ajusta se estiver noutra subpasta)
OUT_DIR  = PROJECT_DIR / "embeddings"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "facebook/dinov3-vits16-pretrain-lvd1689m"  # Fast 21M model for CPU
BATCH_SIZE = 16

# --- 2. Load Model on CPU ---
processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModel.from_pretrained(MODEL_ID).eval()

# --- 3. Dataset Aligned with crops.csv ---
class BambiCropDataset(Dataset):
    def __init__(self, df, root_dir, path_col):
        self.paths = df[path_col].fillna("").tolist()
        self.root = Path(root_dir)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        rel = self.paths[idx]
        full_path = self.root / rel
        if not rel or not full_path.exists():
            return Image.new("RGB", (224, 224), (0, 0, 0))
        return Image.open(full_path).convert("RGB")

def collate_fn(batch):
    return processor(images=list(batch), return_tensors="pt")

# --- 4. Extraction Function ---
@torch.inference_mode()
def extract_modality(df, path_col, save_name):
    ds = BambiCropDataset(df, DATA_DIR, path_col)
    # num_workers=0 prevents multiprocessing hangs on Windows CPU
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=collate_fn)
    
    all_embs = []
    for inputs in tqdm(loader, desc=f"Extracting {save_name}"):
        outputs = model(**inputs)
        cls_emb = outputs.last_hidden_state[:, 0, :]
        cls_emb = torch.nn.functional.normalize(cls_emb, p=2, dim=-1)
        all_embs.append(cls_emb.numpy())

    embs = np.vstack(all_embs)
    np.save(OUT_DIR / f"{save_name}.npy", embs)
    print(f"Saved {save_name}.npy -> shape {embs.shape}")
    return embs

# --- 5. Run ---
df = pd.read_csv(CSV_PATH)
extract_modality(df, "thermal_path", "dinov3_vits16_thermal")
extract_modality(df, "rgb_path",     "dinov3_vits16_rgb")