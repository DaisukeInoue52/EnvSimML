import os
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn

try:
    from skimage.metrics import structural_similarity as ssim
except Exception as exc:
    raise ImportError("scikit-image is required: pip install scikit-image") from exc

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

OUT_DIR = os.path.join(SCRIPT_DIR, "evaluation_out_ssim")
os.makedirs(OUT_DIR, exist_ok=True)
METRICS_TXT = os.path.join(OUT_DIR, "metrics.txt")
PER_CASE_CSV = os.path.join(OUT_DIR, "ssim_per_case.csv")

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


def vec4900_to_img(vec4900: np.ndarray) -> np.ndarray:
    mat = np.array(vec4900, dtype=float).reshape((H, W), order="F")
    mat = np.flipud(mat)
    return mat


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

    per_case = []
    for start in range(0, len(X), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(X))
        X_batch = X.iloc[start:end]
        batch_ids = case_ids[start:end]

        z_pred = reg.predict(X_batch)
        z_pred = np.asarray(z_pred, dtype=np.float32)

        with torch.no_grad():
            zb = torch.from_numpy(z_pred).to(DEVICE)
            y01 = dec(zb).cpu().numpy()

        for idx, cid in enumerate(batch_ids):
            gt = load_pixel_csv(cid)
            gt = np.clip(gt, 0.0, Y_CLIP_MAX)
            pred = np.clip(y01[idx] * Y_CLIP_MAX, 0.0, Y_CLIP_MAX)

            gt_img = vec4900_to_img(gt)
            pred_img = vec4900_to_img(pred)

            score = float(ssim(gt_img, pred_img, data_range=Y_CLIP_MAX))
            per_case.append({"case_id": cid, "ssim": score})

    ssim_vals = np.array([r["ssim"] for r in per_case], dtype=float)
    mean_ssim = float(ssim_vals.mean())
    median_ssim = float(np.median(ssim_vals))
    std_ssim = float(ssim_vals.std())
    min_ssim = float(ssim_vals.min())
    max_ssim = float(ssim_vals.max())

    print("SSIM metrics (image shape)")
    print("cases:", len(meta))
    print("missing_gt:", missing_gt)
    print("mean  :", mean_ssim)
    print("median:", median_ssim)
    print("std   :", std_ssim)
    print("min   :", min_ssim)
    print("max   :", max_ssim)

    with open(METRICS_TXT, "w", encoding="utf-8") as f:
        f.write("SSIM metrics (image shape)\n")
        f.write(f"cases: {len(meta)}\n")
        f.write(f"missing_gt: {missing_gt}\n")
        f.write(f"mean  : {mean_ssim}\n")
        f.write(f"median: {median_ssim}\n")
        f.write(f"std   : {std_ssim}\n")
        f.write(f"min   : {min_ssim}\n")
        f.write(f"max   : {max_ssim}\n")

    pd.DataFrame(per_case).to_csv(PER_CASE_CSV, index=False, encoding="utf-8-sig")
    print("saved:", METRICS_TXT)
    print("saved:", PER_CASE_CSV)


if __name__ == "__main__":
    main()
