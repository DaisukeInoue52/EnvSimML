# make_latent_normal.py
# Use trained AE (NORMAL) encoder to export latent vectors for all cases.
# Output: lb_dataset_normal/latent_normal.csv (case_id + z00..z63)

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# =========================
# CONFIG
# =========================
DATASET_DIR = os.path.dirname(os.path.abspath(__file__))
META_CSV    = os.path.join(DATASET_DIR, "meta_open.csv")
PIX_DIR     = os.path.join(DATASET_DIR, "pixel_csv_open")

AE_DIR      = os.path.join(DATASET_DIR, "ae_full_out_normal")
AE_WEIGHTS  = os.path.join(AE_DIR, "ae_weights.pt")
AE_CONFIG   = os.path.join(AE_DIR, "ae_config.json")

OUT_LATENT  = os.path.join(DATASET_DIR, "latent_normal.csv")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# Load cfg
# =========================
with open(AE_CONFIG, "r", encoding="utf-8") as f:
    cfg = json.load(f)

PIXELS     = int(cfg["pixels"])
LATENT_DIM = int(cfg["latent_dim"])
H_CLIP_MAX = float(cfg["h_clip_max"])

# =========================
# Model (must match training)
# =========================
class AE(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(PIXELS, 1024),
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
            nn.Linear(1024, PIXELS),
        )

    def forward(self, x):
        z = self.encoder(x)
        y = self.decoder(z)
        return y, z

def read_pixel_csv(path: str) -> np.ndarray:
    df = pd.read_csv(path, encoding="utf-8-sig")
    col = "h" if "h" in df.columns else df.columns[0]
    arr = np.asarray(df[col].values, dtype=np.float32)
    return arr

def preprocess_h(vec_h: np.ndarray) -> np.ndarray:
    v = np.clip(vec_h, 0.0, H_CLIP_MAX) / H_CLIP_MAX
    return v.astype(np.float32)

def main():
    meta = pd.read_csv(META_CSV, encoding="utf-8-sig")
    case_ids = meta["case_id"].astype(str).tolist()

    model = AE(latent_dim=LATENT_DIM).to(DEVICE)
    sd = torch.load(AE_WEIGHTS, map_location=DEVICE)
    model.load_state_dict(sd, strict=True)
    model.eval()

    Z = []
    for k, cid in enumerate(case_ids):
        p = os.path.join(PIX_DIR, f"{cid}.csv")
        x = read_pixel_csv(p)
        if x.shape[0] != PIXELS:
            raise ValueError(f"{cid}: pixel length {x.shape[0]} != {PIXELS}")
        x = preprocess_h(x)
        xt = torch.from_numpy(x).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            z = model.encoder(xt).cpu().numpy()[0]

        Z.append(z)

        if (k + 1) % 200 == 0:
            print(f"encoded {k+1}/{len(case_ids)}")

    Z = np.asarray(Z, dtype=np.float32)

    cols = ["case_id"] + [f"z{d:02d}" for d in range(LATENT_DIM)]
    out = pd.DataFrame(np.column_stack([np.array(case_ids), Z]), columns=cols)

    for d in range(LATENT_DIM):
        out[f"z{d:02d}"] = out[f"z{d:02d}"].astype(float)

    out.to_csv(OUT_LATENT, index=False, encoding="utf-8-sig")
    print("saved:", OUT_LATENT)

if __name__ == "__main__":
    main()
