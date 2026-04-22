import os
import numpy as np
import pandas as pd
from PIL import Image

# ====== 設定 ======
DATASET_DIR = os.path.dirname(os.path.abspath(__file__))
PIX_DIR = os.path.join(DATASET_DIR, "pixel_csv")
OUT_DIR = os.path.join(DATASET_DIR, "preview_png")
META_PATH = os.path.join(DATASET_DIR, "meta.csv")

W = 70
H = 70
PIXEL_COUNT = W * H

# グレースケール変換ルール：0→黒、5以上→白、0〜5を10分割
CLIP_MAX = 5.0  # 5以上は白に飽和
LEVELS = 10     # 10分割（0..9）

def hours_to_gray(h):
    """
    h: float/int (hours)
    0 -> 0 (black)
    >=5 -> 255 (white)
    0..5 を 10段階（0..9）に量子化
    """
    x = min(max(float(h), 0.0), CLIP_MAX) / CLIP_MAX  # 0..1
    level = int(round(x * (LEVELS - 1)))              # 0..9
    gray = int(round(level * 255.0 / (LEVELS - 1)))   # 0..255
    return gray

def load_pixel_csv(csv_path):
    """
    case_xxxxxx.csv から 4900値を読み込み（縦1列 "h" を想定）
    """
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if "h" not in df.columns:
        # もし列名が無い/違う場合は 1列目を使う
        vals = df.iloc[:, 0].to_numpy()
    else:
        vals = df["h"].to_numpy()

    if len(vals) != PIXEL_COUNT:
        raise ValueError(f"Pixel count mismatch: {len(vals)} (expected {PIXEL_COUNT})")

    return vals

def vector_to_image(vals):
    mat = np.array(vals, dtype=float).reshape((H, W), order="F")
    mat = np.flipud(mat)

    gray = np.vectorize(hours_to_gray)(mat).astype(np.uint8)

    img = Image.fromarray(gray, mode="L")

    # ===== 拡大（重要）=====
    SCALE = 10  # 5, 10, 20 など自由
    img = img.resize((W * SCALE, H * SCALE), resample=Image.NEAREST)

    return img

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # case_id一覧の取り方：meta.csv があればそれを優先
    if os.path.exists(META_PATH):
        meta = pd.read_csv(META_PATH, encoding="utf-8-sig")
        case_ids = meta["case_id"].astype(str).tolist()
    else:
        # metaが無い場合は pixel_csv をスキャン
        case_ids = [os.path.splitext(f)[0] for f in os.listdir(PIX_DIR) if f.lower().endswith(".csv")]
        case_ids.sort()

    print(f"Found {len(case_ids)} cases.")
    ok = 0

    for cid in case_ids:
        in_path = os.path.join(PIX_DIR, f"{cid}.csv")
        if not os.path.exists(in_path):
            print(f"[SKIP] missing: {in_path}")
            continue

        try:
            vals = load_pixel_csv(in_path)
            img = vector_to_image(vals)

            out_path = os.path.join(OUT_DIR, f"{cid}.png")
            img.save(out_path)  # PNG推奨（劣化なし）
            ok += 1

        except Exception as e:
            print(f"[ERROR] {cid}: {e}")

    print(f"Done. Saved {ok} images to: {OUT_DIR}")

if __name__ == "__main__":
    main()
