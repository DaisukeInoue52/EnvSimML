import os
import random
import numpy as np
import pandas as pd
import joblib
from PIL import Image, ImageDraw, ImageFont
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

NORMAL_DATASET_DIR = os.path.join(ROOT_DIR, "lb_dataset_normal")
NORMAL_META_PATH = os.path.join(NORMAL_DATASET_DIR, "meta_open.csv")
NORMAL_PIX_DIR = os.path.join(NORMAL_DATASET_DIR, "pixel_csv_open")

NORMAL_REGRESSOR_PKL = os.path.join(NORMAL_DATASET_DIR, "latent_reg_out_normal_mlp", "latent_regressor.pkl")
NORMAL_AE_WEIGHTS = os.path.join(NORMAL_DATASET_DIR, "ae_full_out_normal", "ae_weights.pt")

OUT_DIR = os.path.join(DATASET_DIR, "compare_out")
os.makedirs(OUT_DIR, exist_ok=True)

W, H = 70, 70
PIXEL_COUNT = W * H
LATENT_DIM = 64
Y_CLIP_MAX = 5.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SCALE = 10
N_SAMPLES = 50
RANDOM_SEED = 42

# =========================
# Decoder only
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


def load_pixel_csv(case_id: str, pix_dir: str) -> np.ndarray:
    path = os.path.join(pix_dir, f"{case_id}.csv")
    df = pd.read_csv(path, encoding="utf-8-sig")
    if "h" in df.columns:
        vals = df["h"].to_numpy()
    else:
        vals = df.iloc[:, 0].to_numpy()
    if len(vals) != PIXEL_COUNT:
        raise ValueError(f"{case_id}: pixel count {len(vals)} != {PIXEL_COUNT}")
    return vals.astype(np.float32)


def vec4900_to_pil(vec4900_hours: np.ndarray) -> Image.Image:
    mat = np.array(vec4900_hours, dtype=float).reshape((H, W), order="F")
    mat = np.flipud(mat)
    mat = np.clip(mat, 0.0, Y_CLIP_MAX) / Y_CLIP_MAX
    gray = (mat * 255.0).round().astype(np.uint8)
    img = Image.fromarray(gray, mode="L")
    img = img.resize((W * SCALE, H * SCALE), resample=Image.NEAREST)
    return img.convert("RGB")


def label_image(img: Image.Image, text: str) -> Image.Image:
    pad = 6
    label_h = 24
    canvas = Image.new("RGB", (img.width, img.height + label_h + pad), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    draw.text((pad, 4), text, fill=(0, 0, 0), font=font)
    canvas.paste(img, (0, label_h + pad))
    return canvas


def main():
    meta = pd.read_csv(META_PATH, encoding="utf-8-sig")
    meta = meta.drop_duplicates(subset=["case_id"], keep="first").copy()
    meta["case_id"] = meta["case_id"].astype(str)

    meta_norm = pd.read_csv(NORMAL_META_PATH, encoding="utf-8-sig")
    meta_norm = meta_norm.drop_duplicates(subset=["case_id"], keep="first").copy()
    meta_norm["case_id"] = meta_norm["case_id"].astype(str)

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

    need_norm = ["case_id", "w", "h_win", "orient_deg", "sill", "div", "thk", "month", "day", "orient_label", "season_name"]
    missing_norm = [c for c in need_norm if c not in meta_norm.columns]
    if missing_norm:
        raise ValueError("missing columns in meta_open.csv: " + ", ".join(missing_norm))

    has_gt = meta["case_id"].apply(
        lambda cid: os.path.exists(os.path.join(PIX_DIR, f"{cid}.csv"))
    )
    meta = meta[has_gt].reset_index(drop=True)
    if len(meta) == 0:
        raise ValueError("no cases found with GT pixel_csv in grid dataset")

    has_gt_norm = meta_norm["case_id"].apply(
        lambda cid: os.path.exists(os.path.join(NORMAL_PIX_DIR, f"{cid}.csv"))
    )
    meta_norm = meta_norm[has_gt_norm].reset_index(drop=True)
    if len(meta_norm) == 0:
        raise ValueError("no cases found with GT pixel_csv in normal dataset")

    random.seed(RANDOM_SEED)
    sample_n_grid = min(N_SAMPLES, len(meta))
    sample_idx_grid = random.sample(range(len(meta)), sample_n_grid)
    sample_grid = meta.iloc[sample_idx_grid].reset_index(drop=True)

    random.seed(RANDOM_SEED + 1)
    sample_n_norm = min(N_SAMPLES, len(meta_norm))
    sample_idx_norm = random.sample(range(len(meta_norm)), sample_n_norm)
    sample_norm = meta_norm.iloc[sample_idx_norm].reset_index(drop=True)

    X_grid = sample_grid[num_cols + cat_cols].copy()
    grid_case_ids = sample_grid["case_id"].tolist()

    X_normal = pd.DataFrame(
        {
            "w": sample_norm["w"].astype(float),
            "h_win": sample_norm["h_win"].astype(float),
            "orient_deg": sample_norm["orient_deg"].astype(float),
            "sill": sample_norm["sill"].astype(float),
            "div": sample_norm["div"].astype(float),
            "thk": sample_norm["thk"].astype(float),
            "month": sample_norm["month"].astype(float),
            "day": sample_norm["day"].astype(float),
            "orient_label": sample_norm["orient_label"].astype(str),
            "season_name": sample_norm["season_name"].astype(str),
        }
    )
    norm_case_ids = sample_norm["case_id"].tolist()

    reg = joblib.load(REGRESSOR_PKL)
    dec = load_decoder(AE_WEIGHTS)

    reg_normal = joblib.load(NORMAL_REGRESSOR_PKL)
    dec_normal = load_decoder(NORMAL_AE_WEIGHTS)

    z_pred = reg.predict(X_grid)
    z_pred = np.asarray(z_pred, dtype=np.float32)
    with torch.no_grad():
        zb = torch.from_numpy(z_pred).to(DEVICE)
        y01 = dec(zb).cpu().numpy()

    z_pred_normal = reg_normal.predict(X_normal)
    z_pred_normal = np.asarray(z_pred_normal, dtype=np.float32)
    with torch.no_grad():
        zb_normal = torch.from_numpy(z_pred_normal).to(DEVICE)
        y01_normal = dec_normal(zb_normal).cpu().numpy()

    for idx, cid_grid in enumerate(grid_case_ids):
        gt_grid = load_pixel_csv(cid_grid, PIX_DIR)
        pred_grid = y01[idx] * Y_CLIP_MAX

        img_gt = label_image(vec4900_to_pil(gt_grid), "GT_GRID")
        img_pred = label_image(vec4900_to_pil(pred_grid), "PRED_GRID")

        combo = Image.new(
            "RGB",
            (img_gt.width + img_pred.width, max(img_gt.height, img_pred.height)),
            (255, 255, 255),
        )
        combo.paste(img_gt, (0, 0))
        combo.paste(img_pred, (img_gt.width, 0))

        out_path = os.path.join(OUT_DIR, f"grid_{idx:02d}_{cid_grid}_GT_PRED.png")
        combo.save(out_path)
        print("saved:", out_path)

    for idx, cid_norm in enumerate(norm_case_ids):
        gt_norm = load_pixel_csv(cid_norm, NORMAL_PIX_DIR)
        pred_norm = y01_normal[idx] * Y_CLIP_MAX

        img_gt_norm = label_image(vec4900_to_pil(gt_norm), "GT_NORMAL")
        img_pred_norm = label_image(vec4900_to_pil(pred_norm), "PRED_NORMAL")

        combo = Image.new(
            "RGB",
            (img_gt_norm.width + img_pred_norm.width, max(img_gt_norm.height, img_pred_norm.height)),
            (255, 255, 255),
        )
        combo.paste(img_gt_norm, (0, 0))
        combo.paste(img_pred_norm, (img_gt_norm.width, 0))

        out_path = os.path.join(OUT_DIR, f"normal_{idx:02d}_{cid_norm}_GT_PRED.png")
        combo.save(out_path)
        print("saved:", out_path)

    print("done. images in:", OUT_DIR)


if __name__ == "__main__":
    main()
