# predict_image_from_inputs.py
# 7入力(+month/day/ラベル) → latent(64)予測 → AE decoderで画像(4900)復元 → PNG保存

import os
import numpy as np
import pandas as pd
from PIL import Image
import joblib
import torch
import torch.nn as nn

# =========================
# 設定
# =========================
DATASET_DIR = os.path.dirname(os.path.abspath(__file__))

REGRESSOR_PKL = os.path.join(DATASET_DIR, "latent_reg_out", "latent_regressor.pkl")
AE_WEIGHTS    = os.path.join(DATASET_DIR, "ae_full_out", "ae_weights.pt")

OUT_DIR       = os.path.join(DATASET_DIR, "pred_images")
os.makedirs(OUT_DIR, exist_ok=True)

# 画像設定
W, H = 70, 70
PIXEL_COUNT = W * H

LATENT_DIM  = 64

# 0..5h の表示（0黒、5以上白、10分割）
CLIP_MAX = 5.0
LEVELS   = 10
SCALE    = 10  # 見やすさ（10〜20推奨）

# AE学習時と合わせる（decoder出力は0..1なので *5）
Y_CLIP_MAX = 5.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# 可視化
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
# AE Decoder定義（decoderだけ使う）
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
        y = torch.clamp(y, 0.0, 1.0)  # 0..1
        return y

def load_decoder(ae_weights_path: str) -> Decoder:
    sd = torch.load(ae_weights_path, map_location=DEVICE)

    dec = Decoder(latent_dim=LATENT_DIM).to(DEVICE)

    # model.decoder.* を decoder.net.* にマップ
    dec_sd = {}
    for k, v in sd.items():
        if k.startswith("decoder."):
            dec_sd[k.replace("decoder.", "net.")] = v

    missing, unexpected = dec.load_state_dict(dec_sd, strict=False)
    print("decoder missing:", missing)
    print("decoder unexpected:", unexpected)

    dec.eval()
    return dec

# =========================
# メイン
# =========================
def main():
    # 1) latent回帰器（前処理込み）をロード
    reg = joblib.load(REGRESSOR_PKL)
    print("loaded regressor:", REGRESSOR_PKL)

    # 2) decoderロード
    dec = load_decoder(AE_WEIGHTS)
    print("loaded decoder:", AE_WEIGHTS)

    # 3) 予測したい入力例（ここを書き換える）
    # meta.csv と同じ列名で作るのがポイント
    #  - 数値: window_width, window_height, orientation_deg, sill_height, division_count, louver_thickness, month, day
    #  - カテゴリ: orientation_label, season_name
    samples = [
        dict(
            window_width=1200,
            window_height=1200,
            orientation_deg=180.0,
            sill_height=800,
            division_count=6,
            louver_thickness=60,
            season_name="夏至",
            month=6,
            day=21,
            orientation_label="S",
        ),
        # 2件目以降も追加OK
    ]

    X = pd.DataFrame(samples)

    # 4) latent予測
    z_pred = reg.predict(X)  # (N,64)
    z_pred = np.asarray(z_pred, dtype=np.float32)
    print("z_pred shape:", z_pred.shape)

    # 5) decoderで4900復元 → PNG保存
    with torch.no_grad():
        zb = torch.from_numpy(z_pred).to(DEVICE)
        y01 = dec(zb).cpu().numpy()  # (N,4900) 0..1

    for idx, y in enumerate(y01):
        # 0..1 -> 0..5h
        y_h = y * Y_CLIP_MAX

        img = vec4900_to_img(y_h)

        out_path = os.path.join(OUT_DIR, f"pred_{idx:03d}.png")
        img.save(out_path)

        print(f"saved: {out_path}  pred_h(min/mean/max)={y_h.min():.4f}/{y_h.mean():.4f}/{y_h.max():.4f}")

    print("done. images in:", OUT_DIR)

if __name__ == "__main__":
    main()
