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
DATASET_DIR = os.path.join(ROOT_DIR, "lb_dataset")
META_PATH = os.path.join(DATASET_DIR, "meta.csv")
PIX_DIR = os.path.join(DATASET_DIR, "pixel_csv")

REGRESSOR_PKL = os.path.join(DATASET_DIR, "latent_reg_out", "latent_regressor.pkl")
AE_WEIGHTS = os.path.join(DATASET_DIR, "ae_full_out", "ae_weights.pt")

OUT_DIR = os.path.join(SCRIPT_DIR, "evaluation_out")
os.makedirs(OUT_DIR, exist_ok=True)
METRICS_TXT = os.path.join(OUT_DIR, "metrics.txt")

W, H = 70, 70
PIXEL_COUNT = W * H
LATENT_DIM = 64
Y_CLIP_MAX = 5.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
MAX_CASES = 5000  # set to an int to evaluate on a subset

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
        "window_width",
        "window_height",
        "orientation_deg",
        "sill_height",
        "division_count",
        "louver_thickness",
        "month",
        "day",
    ]
    cat_cols = [
        "orientation_label",
        "season_name",
    ]

    need = ["case_id"] + num_cols + cat_cols
    missing = [c for c in need if c not in meta.columns]
    if missing:
        raise ValueError("missing columns in meta.csv: " + ", ".join(missing))

    # keep only rows that have GT pixel csv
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

    sum_sq_nz = 0.0
    sum_y_nz = 0.0
    sum_y_sq_nz = 0.0
    n_total_nz = 0

    r2_per_case = []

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

        mask_nz = gt > 0.0
        if mask_nz.any():
            diff_nz = diff[mask_nz]
            gt_nz = gt[mask_nz]
            sum_sq_nz += float((diff_nz ** 2).sum())
            sum_y_nz += float(gt_nz.sum())
            sum_y_sq_nz += float((gt_nz ** 2).sum())
            n_total_nz += int(mask_nz.sum())

        for i in range(gt.shape[0]):
            gt_i = gt[i].ravel()
            pred_i = pred[i].ravel()
            diff_i = pred_i - gt_i
            sum_sq_i = float((diff_i ** 2).sum())
            mean_gt_i = float(gt_i.mean())
            sst_i = float(((gt_i - mean_gt_i) ** 2).sum())
            r2_i = float("nan") if sst_i <= 0 else 1.0 - (sum_sq_i / sst_i)
            r2_per_case.append(r2_i)

    mae = sum_abs / n_total
    rmse = math.sqrt(sum_sq / n_total)
    mean_y = sum_y / n_total
    sst = sum_y_sq - n_total * (mean_y ** 2)
    r2 = float("nan") if sst <= 0 else 1.0 - (sum_sq / sst)

    if n_total_nz > 0:
        mean_y_nz = sum_y_nz / n_total_nz
        sst_nz = sum_y_sq_nz - n_total_nz * (mean_y_nz ** 2)
        r2_nz = float("nan") if sst_nz <= 0 else 1.0 - (sum_sq_nz / sst_nz)
    else:
        r2_nz = float("nan")

    r2_per_case_arr = np.asarray(r2_per_case, dtype=float)
    r2_per_case_mean = float(np.nanmean(r2_per_case_arr))
    r2_per_case_median = float(np.nanmedian(r2_per_case_arr))

    print("EVALUATION metrics (pixel-wise)")
    print("cases:", len(meta))
    print("missing_gt:", missing_gt)
    print("R2  :", r2)
    print("R2_nonzero:", r2_nz)
    print("R2_per_case_mean:", r2_per_case_mean)
    print("R2_per_case_median:", r2_per_case_median)
    print("MAE :", mae)
    print("RMSE:", rmse)

    with open(METRICS_TXT, "w", encoding="utf-8") as f:
        f.write("EVALUATION metrics (pixel-wise)\n")
        f.write(f"cases: {len(meta)}\n")
        f.write(f"missing_gt: {missing_gt}\n")
        f.write(f"R2  : {r2}\n")
        f.write(f"R2_nonzero: {r2_nz}\n")
        f.write(f"R2_per_case_mean: {r2_per_case_mean}\n")
        f.write(f"R2_per_case_median: {r2_per_case_median}\n")
        f.write(f"MAE : {mae}\n")
        f.write(f"RMSE: {rmse}\n")

    print("saved:", METRICS_TXT)


if __name__ == "__main__":
    main()
