# make_latent_csv.py
# 学習済みAE(encoder)で各caseの画像(4900)→latent(64)を計算してCSV保存

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# =========================
# 設定
# =========================
DATASET_DIR = os.path.dirname(os.path.abspath(__file__))
META_PATH   = os.path.join(DATASET_DIR, "meta.csv")
PIX_DIR     = os.path.join(DATASET_DIR, "pixel_csv")

AE_WEIGHTS  = os.path.join(DATASET_DIR, "ae_full_out", "ae_weights.pt")
OUT_PATH    = os.path.join(DATASET_DIR, "latent.csv")

W, H = 70, 70
PIXEL_COUNT = W * H
LATENT_DIM  = 64

# 正規化（学習時と同じ）
Y_CLIP_MAX = 5.0

BATCH = 256  # GPUなら 256〜1024, CPUなら 32〜256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# AE定義（encoderだけ使う）
# =========================
class Encoder(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(PIXEL_COUNT, 1024),
            nn.ReLU(),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Linear(256, latent_dim),
        )

    def forward(self, x):
        return self.net(x)

# =========================
# pixel csv 読み込み
# =========================
def load_pixel_vec(case_id: str) -> np.ndarray:
    path = os.path.join(PIX_DIR, f"{case_id}.csv")
    df = pd.read_csv(path, encoding="utf-8-sig")
    vals = df["h"].to_numpy() if "h" in df.columns else df.iloc[:, 0].to_numpy()
    if len(vals) != PIXEL_COUNT:
        raise ValueError(f"{case_id}: pixel count {len(vals)} != {PIXEL_COUNT}")
    y = vals.astype(np.float32)
    y = np.clip(y, 0.0, Y_CLIP_MAX) / Y_CLIP_MAX  # 0..1
    return y

# =========================
# main
# =========================
def main():
    meta = pd.read_csv(META_PATH, encoding="utf-8-sig")
    case_ids = meta["case_id"].astype(str).tolist()
    n = len(case_ids)
    print("cases:", n, "device:", DEVICE)

    # encoder用意
    enc = Encoder(latent_dim=LATENT_DIM).to(DEVICE)

    # weightsロード：ae_weights.pt は model.state_dict() なので、encoder部分だけ抜き取る
    sd = torch.load(AE_WEIGHTS, map_location=DEVICE)

    # train_ae_weighted_full.py の model.encoder.* に合わせて取り出す
    enc_sd = {}
    for k, v in sd.items():
        if k.startswith("encoder."):
            enc_sd[k.replace("encoder.", "net.")] = v
    missing, unexpected = enc.load_state_dict(enc_sd, strict=False)
    print("missing:", missing)
    print("unexpected:", unexpected)

    enc.eval()

    # 出力用バッファ
    out_rows = []

    # バッチ処理
    for s in range(0, n, BATCH):
        batch_ids = case_ids[s:s+BATCH]

        xs = np.stack([load_pixel_vec(cid) for cid in batch_ids], axis=0)  # (B,4900)
        xb = torch.from_numpy(xs).to(DEVICE)

        with torch.no_grad():
            zb = enc(xb).cpu().numpy()  # (B,64)

        for cid, z in zip(batch_ids, zb):
            out_rows.append([cid] + z.astype(float).tolist())

        if (s // BATCH) % 10 == 0:
            print(f"processed {min(s+BATCH, n)}/{n}")

    # CSV保存
    cols = ["case_id"] + [f"z{i:02d}" for i in range(LATENT_DIM)]
    df_out = pd.DataFrame(out_rows, columns=cols)
    df_out.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print("saved:", OUT_PATH)

if __name__ == "__main__":
    main()
