# train_latent_regressor.py
# meta.csv + latent.csv を結合し、入力(窓パラメータ等) → latent(64) を回帰で学習
# 出力:
#  - out/latent_regressor.pkl  (前処理 + モデル一式)
#  - out/metrics.txt
#  - out/pred_latent_sample.csv (任意)

import os
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# =========================
# 設定
# =========================
DATASET_DIR = os.path.dirname(os.path.abspath(__file__))
META_PATH   = os.path.join(DATASET_DIR, "meta.csv")
LATENT_PATH = os.path.join(DATASET_DIR, "latent.csv")
OUT_DIR     = os.path.join(DATASET_DIR, "latent_reg_out")
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_PATH  = os.path.join(OUT_DIR, "latent_regressor.pkl")
METRICS_TXT = os.path.join(OUT_DIR, "metrics.txt")

LATENT_DIM = 64
RANDOM_STATE = 42

# =========================
# 読み込み & 結合
# =========================
meta = pd.read_csv(META_PATH, encoding="utf-8-sig")
lat  = pd.read_csv(LATENT_PATH, encoding="utf-8-sig")

# 念のため重複除去（case_idをキー）
meta = meta.drop_duplicates(subset=["case_id"], keep="first").copy()
lat  = lat.drop_duplicates(subset=["case_id"], keep="first").copy()

# latent列名を推定（z00〜z63）
latent_cols = [c for c in lat.columns if c.startswith("z")]
if len(latent_cols) != LATENT_DIM:
    raise ValueError(f"latent cols count={len(latent_cols)} != {LATENT_DIM}. "
                     f"Expected z00..z63, got: {latent_cols[:5]}...")

# 結合
df = pd.merge(meta, lat, on="case_id", how="inner")

print("meta rows:", len(meta))
print("latent rows:", len(lat))
print("merged rows:", len(df))

# =========================
# 特徴量（X）/ 目的変数（Y）
# =========================
# meta.csv の列名に合わせて選ぶ（あなたのmetaのヘッダに合わせてあります）
# 数値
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
# カテゴリ
cat_cols = [
    "orientation_label",
    "season_name",
]

# 必須列チェック
need = ["case_id"] + num_cols + cat_cols + latent_cols
missing = [c for c in need if c not in df.columns]
if missing:
    raise ValueError("missing columns in merged df: " + ", ".join(missing))

X = df[num_cols + cat_cols].copy()
Y = df[latent_cols].to_numpy(dtype=np.float32)

# =========================
# train/valid split
# =========================
X_train, X_valid, y_train, y_valid = train_test_split(
    X, Y, test_size=0.2, random_state=RANDOM_STATE
)

# =========================
# 前処理 + モデル
# =========================
preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ],
    remainder="drop",
)

# MLPRegressor は multi-output にそのまま対応（yが (N,64) でOK）
model = MLPRegressor(
    hidden_layer_sizes=(256, 256),
    activation="relu",
    solver="adam",
    alpha=1e-4,
    learning_rate_init=1e-3,
    max_iter=500,
    early_stopping=True,
    n_iter_no_change=20,
    random_state=RANDOM_STATE,
    verbose=True,
)

pipe = Pipeline(
    steps=[
        ("preprocess", preprocess),
        ("model", model),
    ]
)

# =========================
# 学習
# =========================
pipe.fit(X_train, y_train)

# =========================
# 評価（latent空間）
# =========================
y_pred = pipe.predict(X_valid)

mse  = mean_squared_error(y_valid, y_pred)
rmse = float(np.sqrt(mse))
mae  = mean_absolute_error(y_valid, y_pred)

# R2 は multioutput なので平均で見る（あくまで目安）
r2 = r2_score(y_valid, y_pred, multioutput="uniform_average")

print("LATENT metrics")
print("R2  :", r2)
print("MAE :", mae)
print("RMSE:", rmse)

with open(METRICS_TXT, "w", encoding="utf-8") as f:
    f.write("LATENT metrics (predict z00..z63)\n")
    f.write(f"rows_total: {len(df)}\n")
    f.write(f"rows_train: {len(X_train)}\n")
    f.write(f"rows_valid: {len(X_valid)}\n")
    f.write(f"R2  : {r2}\n")
    f.write(f"MAE : {mae}\n")
    f.write(f"RMSE: {rmse}\n")

# =========================
# 保存（前処理+モデル一体）
# =========================
joblib.dump(pipe, MODEL_PATH)
print("saved:", MODEL_PATH)

# おまけ：valid先頭10件の予測latentを保存（デバッグ用）
sample_n = min(10, len(X_valid))
sample = pd.DataFrame(y_pred[:sample_n], columns=latent_cols)
sample.insert(0, "case_id", df.loc[X_valid.index[:sample_n], "case_id"].values)
sample.to_csv(os.path.join(OUT_DIR, "pred_latent_sample.csv"), index=False, encoding="utf-8-sig")
print("saved sample preds")
