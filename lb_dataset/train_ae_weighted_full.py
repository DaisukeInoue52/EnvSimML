# train_ae_weighted_full.py
# Weighted AutoEncoder for sparse 70x70 (4900) hourly maps
# - meta.csv + pixel_csv/case_******.csv を使用
# - 出力: ae_full_out/ に weights とサンプル復元画像

import os
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# =========================
# 設定
# =========================
DATASET_DIR = os.path.dirname(os.path.abspath(__file__))
META_PATH   = os.path.join(DATASET_DIR, "meta.csv")
PIX_DIR     = os.path.join(DATASET_DIR, "pixel_csv")

OUT_DIR     = os.path.join(DATASET_DIR, "ae_full_out")
os.makedirs(OUT_DIR, exist_ok=True)

W, H = 70, 70
PIXEL_COUNT = W * H

# 学習設定
LATENT_DIM = 64
EPOCHS = 80           # まずは 50〜100 推奨（増やしたければ後で）
BATCH  = 64           # GPUなら 64〜256, CPUなら 16〜64
LR     = 1e-3
NUM_WORKERS = 0       # Windowsなら 0 が無難

# 正規化: 0..5h を 0..1 に
Y_CLIP_MAX = 5.0

# 非ゼロ重み（重要）
POS_WEIGHT = 50.0     # 20〜200で調整可

# 画像プレビュー出力
SAVE_PREVIEW_N = 12   # 何枚プレビュー出すか
SCALE = 10            # PNG拡大（NEAREST）

# グレースケール表示: 0黒、5以上白、10分割
CLIP_MAX = 5.0
LEVELS = 10

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
np.random.seed(0)

# =========================
# 画像化ユーティリティ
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
# データ
# =========================
def load_pixel_csv(case_id: str) -> np.ndarray:
    path = os.path.join(PIX_DIR, f"{case_id}.csv")
    df = pd.read_csv(path, encoding="utf-8-sig")
    vals = df["h"].to_numpy() if "h" in df.columns else df.iloc[:, 0].to_numpy()
    if len(vals) != PIXEL_COUNT:
        raise ValueError(f"{case_id}: pixel count {len(vals)} != {PIXEL_COUNT}")
    return vals.astype(np.float32)

class ImgDataset(Dataset):
    """AE用: x=y=画像（4900）"""
    def __init__(self, case_ids):
        self.case_ids = case_ids

    def __len__(self):
        return len(self.case_ids)

    def __getitem__(self, idx):
        cid = self.case_ids[idx]
        y = load_pixel_csv(cid)                       # h（生）
        y = np.clip(y, 0.0, Y_CLIP_MAX) / Y_CLIP_MAX  # 0..1
        x = y.copy()
        return torch.from_numpy(x), torch.from_numpy(y), cid

# =========================
# AE（出力は線形＋clamp）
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
            nn.Linear(1024, PIXEL_COUNT),  # Sigmoidなし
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

    # 学習
    model.train()
    for ep in range(1, EPOCHS + 1):
        losses = []
        for xb, yb, _ in dl:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            rec, z = model(xb)
            loss = weighted_mse(rec, yb, POS_WEIGHT)

            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        if ep % 5 == 0 or ep == 1:
            print(f"epoch {ep:3d}/{EPOCHS} | loss {float(np.mean(losses)):.6f}")

    # 保存
    weights_path = os.path.join(OUT_DIR, "ae_weights.pt")
    torch.save(model.state_dict(), weights_path)
    print("saved:", weights_path)

    # プレビュー出力（先頭N件だけ）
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
