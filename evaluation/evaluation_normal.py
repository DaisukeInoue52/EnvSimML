import os
import math
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn

# =========================
# Settings
# =========================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
DATASET_DIR = os.path.join(ROOT_DIR, "lb_dataset_normal")
META_PATH = os.path.join(DATASET_DIR, "meta_open.csv")
PIX_DIR = os.path.join(DATASET_DIR, "pixel_csv_open")

REGRESSOR_PKL = os.path.join(DATASET_DIR, "latent_reg_out_normal_mlp", "latent_regressor.pkl")
AE_WEIGHTS = os.path.join(DATASET_DIR, "ae_full_out_normal", "ae_weights.pt")

OUT_DIR = os.path.join(SCRIPT_DIR, "evaluation_out_normal")
os.makedirs(OUT_DIR, exist_ok=True)
METRICS_TXT = os.path.join(OUT_DIR, "metrics.txt")

W, H = 70, 70
PIXEL_COUNT = W * H
LATENT_DIM = 64
Y_CLIP_MAX = 5.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
MAX_CASES =5000 # evaluate only first 100 cases

# =========================
# Model: decoder only
# =========================
class Decoder(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1024),
            nn.ReLU(),
            nn.Linear(1024, PIXEL_COUNT),
        )

    def forward(self, z):
        y = self.net(z)
        y = torch.clamp(y, 0.0, 1.0)
        return y


def load_decoder(ae_weights_path: str) -> Decoder:
    sd = torch.load(ae_weights_path, map_location=DEVICE)
    dec = Decoder(latent_dim=LATENT_DIM).to(DEVICE)

    dec_sd = {}
    for k, v in sd.items():
        if k.startswith("decoder."):
            dec_sd[k.replace("decoder.", "net.")] = v

    dec.load_state_dict(dec_sd, strict=False)
    dec.eval()
    return dec


def load_pixel_csv(case_id: str) -> np.ndarray:
    path = os.path.join(PIX_DIR, f"{case_id}.csv")
    df = pd.read_csv(path, encoding="utf-8-sig")
    if "h" in df.columns:
        vals = df["h"].to_numpy()
    else:
        vals = df.iloc[:, 0].to_numpy()

    if len(vals) != PIXEL_COUNT:
        raise ValueError(f"{case_id}: pixel count {len(vals)} != {PIXEL_COUNT}")
    return vals.astype(np.float32)


def main():
    meta = pd.read_csv(META_PATH, encoding="utf-8-sig")
    meta = meta.drop_duplicates(subset=["case_id"], keep="first").copy()
    meta["case_id"] = meta["case_id"].astype(str)

    num_cols = [
        "w",
        "h_win",
        "orient_deg",
        "sill",
        "div",
        "thk",
        "month",
        "day",
    ]
    cat_cols = [
        "orient_label",
        "season_name",
    ]

    need = ["case_id"] + num_cols + cat_cols
    missing = [c for c in need if c not in meta.columns]
    if missing:
        raise ValueError("missing columns in meta_open.csv: " + ", ".join(missing))

    has_gt = meta["case_id"].apply(
        lambda cid: os.path.exists(os.path.join(PIX_DIR, f"{cid}.csv"))
    )
    missing_gt = int((~has_gt).sum())
    meta = meta[has_gt].reset_index(drop=True)

    if MAX_CASES is not None:
        meta = meta.head(MAX_CASES).copy()

    if len(meta) == 0:
        raise ValueError("no cases found with GT pixel_csv")

    X = meta[num_cols + cat_cols].copy()
    case_ids = meta["case_id"].tolist()

    reg = joblib.load(REGRESSOR_PKL)
    dec = load_decoder(AE_WEIGHTS)

    sum_abs = 0.0
    sum_sq = 0.0
    sum_y = 0.0
    sum_y_sq = 0.0
    n_total = 0

    for start in range(0, len(X), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(X))
        X_batch = X.iloc[start:end]
        batch_ids = case_ids[start:end]

        z_pred = reg.predict(X_batch)
        z_pred = np.asarray(z_pred, dtype=np.float32)

        with torch.no_grad():
            zb = torch.from_numpy(z_pred).to(DEVICE)
            y01 = dec(zb).cpu().numpy()

        gt_list = []
        for cid in batch_ids:
            gt_list.append(load_pixel_csv(cid))
        gt = np.stack(gt_list, axis=0)

        gt = np.clip(gt, 0.0, Y_CLIP_MAX)
        pred = np.clip(y01 * Y_CLIP_MAX, 0.0, Y_CLIP_MAX)

        diff = pred - gt
        sum_abs += float(np.abs(diff).sum())
        sum_sq += float((diff ** 2).sum())
        sum_y += float(gt.sum())
        sum_y_sq += float((gt ** 2).sum())
        n_total += diff.size

    mae = sum_abs / n_total
    rmse = math.sqrt(sum_sq / n_total)
    mean_y = sum_y / n_total
    sst = sum_y_sq - n_total * (mean_y ** 2)
    r2 = float("nan") if sst <= 0 else 1.0 - (sum_sq / sst)

    print("EVALUATION metrics (pixel-wise)")
    print("cases:", len(meta))
    print("missing_gt:", missing_gt)
    print("R2  :", r2)
    print("MAE :", mae)
    print("RMSE:", rmse)

    with open(METRICS_TXT, "w", encoding="utf-8") as f:
        f.write("EVALUATION metrics (pixel-wise)\n")
        f.write(f"cases: {len(meta)}\n")
        f.write(f"missing_gt: {missing_gt}\n")
        f.write(f"R2  : {r2}\n")
        f.write(f"MAE : {mae}\n")
        f.write(f"RMSE: {rmse}\n")

    print("saved:", METRICS_TXT)


if __name__ == "__main__":
    main()
