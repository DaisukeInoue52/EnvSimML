# train_ae_weighted_normal.py
# Weighted AutoEncoder for sparse 70x70 (4900) hourly maps (NORMAL)
# - meta_open.csv + pixel_csv/case_******.csv
# - Outputs: ae_full_out_normal/ weights + previews + ae_config.json

import os
import json
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# =========================
# Settings
# =========================
DATASET_DIR = os.path.dirname(os.path.abspath(__file__))
META_PATH   = os.path.join(DATASET_DIR, "meta_open.csv")
PIX_DIR     = os.path.join(DATASET_DIR, "pixel_csv_open")

OUT_DIR     = os.path.join(DATASET_DIR, "ae_full_out_normal")
os.makedirs(OUT_DIR, exist_ok=True)

W, H = 70, 70
PIXEL_COUNT = W * H

# Training settings (match lb_dataset/train_ae_weighted_full.py)
LATENT_DIM = 64
EPOCHS = 80
BATCH  = 64
LR     = 1e-3
NUM_WORKERS = 0

# Normalization: 0..5h -> 0..1
Y_CLIP_MAX = 5.0

# Non-zero weight
POS_WEIGHT = 50.0

# Preview output
SAVE_PREVIEW_N = 12
SCALE = 10

# Grayscale rule
CLIP_MAX = 5.0
LEVELS = 10

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
np.random.seed(0)

# =========================
# Image helpers
# =========================
def hours_to_gray(h: float) -> int:
    x = min(max(float(h), 0.0), CLIP_MAX) / CLIP_MAX
    level = int(round(x * (LEVELS - 1)))
    gray = int(round(level * 255.0 / (LEVELS - 1)))
    return gray

def vec4900_to_img(vec4900_hours: np.ndarray) -> Image.Image:
    mat = np.array(vec4900_hours, dtype=float).reshape((H, W), order="F")
    mat = np.flipud(mat)
    gray = np.vectorize(hours_to_gray)(mat).astype(np.uint8)
    img = Image.fromarray(gray, mode="L")
    img = img.resize((W * SCALE, H * SCALE), resample=Image.NEAREST)
    return img

# =========================
# Data
# =========================
def load_pixel_csv(case_id: str) -> np.ndarray:
    path = os.path.join(PIX_DIR, f"{case_id}.csv")
    df = pd.read_csv(path, encoding="utf-8-sig")
    vals = df["h"].to_numpy() if "h" in df.columns else df.iloc[:, 0].to_numpy()
    if len(vals) != PIXEL_COUNT:
        raise ValueError(f"{case_id}: pixel count {len(vals)} != {PIXEL_COUNT}")
    return vals.astype(np.float32)

class ImgDataset(Dataset):
    """AE dataset: x=y=normalized image"""
    def __init__(self, case_ids):
        self.case_ids = case_ids

    def __len__(self):
        return len(self.case_ids)

    def __getitem__(self, idx):
        cid = self.case_ids[idx]
        y = load_pixel_csv(cid)
        y = np.clip(y, 0.0, Y_CLIP_MAX) / Y_CLIP_MAX
        x = y.copy()
        return torch.from_numpy(x), torch.from_numpy(y), cid

# =========================
# AE model
# =========================
class AutoEncoder(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(PIXEL_COUNT, 1024),
            nn.ReLU(),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Linear(256, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1024),
            nn.ReLU(),
            nn.Linear(1024, PIXEL_COUNT),
        )

    def forward(self, x):
        z = self.encoder(x)
        y = self.decoder(z)
        y = torch.clamp(y, 0.0, 1.0)
        return y, z

def weighted_mse(pred, target, pos_weight=50.0):
    mask = (target > 0.0).float()
    w = 1.0 + pos_weight * mask
    return (w * (pred - target) ** 2).mean()

# =========================
# main
# =========================
def main():
    meta = pd.read_csv(META_PATH, encoding="utf-8-sig")
    case_ids = meta["case_id"].astype(str).tolist()

    print(f"cases: {len(case_ids)}  latent_dim: {LATENT_DIM}  device: {DEVICE}")

    ds = ImgDataset(case_ids)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, drop_last=False, num_workers=NUM_WORKERS)

    model = AutoEncoder(latent_dim=LATENT_DIM).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    model.train()
    for ep in range(1, EPOCHS + 1):
        losses = []
        for xb, yb, _ in dl:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            rec, _ = model(xb)
            loss = weighted_mse(rec, yb, POS_WEIGHT)

            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        if ep % 5 == 0 or ep == 1:
            print(f"epoch {ep:3d}/{EPOCHS} | loss {float(np.mean(losses)):.6f}")

    weights_path = os.path.join(OUT_DIR, "ae_weights.pt")
    torch.save(model.state_dict(), weights_path)
    print("saved:", weights_path)

    cfg = dict(
        dataset_dir=os.path.basename(DATASET_DIR),
        meta_csv="meta_open.csv",
        pixel_dir="pixel_csv_open",
        pixels=PIXEL_COUNT,
        latent_dim=LATENT_DIM,
        h_clip_max=Y_CLIP_MAX,
        weighted_alpha=POS_WEIGHT,
        epochs=EPOCHS,
        batch_size=BATCH,
        lr=LR,
        seed=0,
    )
    with open(os.path.join(OUT_DIR, "ae_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    # Preview output
    model.eval()
    with torch.no_grad():
        preview_ids = case_ids[:min(SAVE_PREVIEW_N, len(case_ids))]
        for cid in preview_ids:
            y = load_pixel_csv(cid)
            y01 = np.clip(y, 0.0, Y_CLIP_MAX) / Y_CLIP_MAX
            xb = torch.from_numpy(y01.astype(np.float32)).unsqueeze(0).to(DEVICE)

            rec01, _ = model(xb)
            rec01 = rec01.squeeze(0).cpu().numpy()

            rec_h = rec01 * Y_CLIP_MAX
            gt_h  = y01 * Y_CLIP_MAX

            print(
                cid,
                "rec_h(min/mean/max)=",
                float(rec_h.min()), float(rec_h.mean()), float(rec_h.max()),
                "gt_h(min/mean/max)=",
                float(gt_h.min()), float(gt_h.mean()), float(gt_h.max())
            )

            rec_img = vec4900_to_img(rec_h)
            gt_img  = vec4900_to_img(gt_h)

            combo = Image.new("L", (gt_img.width * 2, gt_img.height))
            combo.paste(gt_img, (0, 0))
            combo.paste(rec_img, (gt_img.width, 0))
            combo.save(os.path.join(OUT_DIR, f"{cid}_GT_REC.png"))

    print("done. previews saved in:", OUT_DIR)

if __name__ == "__main__":
    main()
