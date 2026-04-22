# train_latent_regressor_normal_mlp.py
# meta_open.csv + latent_normal.csv -> train regressor that predicts 64-dim latent (MLP)
# Output:
#   lb_dataset_normal/latent_reg_out_normal_mlp/latent_regressor.pkl
#   lb_dataset_normal/latent_reg_out_normal_mlp/metrics.txt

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
# Settings
# =========================
DATASET_DIR = os.path.dirname(os.path.abspath(__file__))
META_PATH   = os.path.join(DATASET_DIR, "meta_open.csv")
LATENT_PATH = os.path.join(DATASET_DIR, "latent_normal.csv")
OUT_DIR     = os.path.join(DATASET_DIR, "latent_reg_out_normal_mlp")
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_PATH  = os.path.join(OUT_DIR, "latent_regressor.pkl")
METRICS_TXT = os.path.join(OUT_DIR, "metrics.txt")

LATENT_DIM = 64
RANDOM_STATE = 42

# =========================
# Load & merge
# =========================
meta = pd.read_csv(META_PATH, encoding="utf-8-sig")
lat  = pd.read_csv(LATENT_PATH, encoding="utf-8-sig")

meta = meta.drop_duplicates(subset=["case_id"], keep="first").copy()
lat  = lat.drop_duplicates(subset=["case_id"], keep="first").copy()

latent_cols = [c for c in lat.columns if c.startswith("z")]
if len(latent_cols) != LATENT_DIM:
    raise ValueError(
        f"latent cols count={len(latent_cols)} != {LATENT_DIM}. "
        f"Expected z00..z63, got: {latent_cols[:5]}..."
    )

df = pd.merge(meta, lat, on="case_id", how="inner")

print("meta rows:", len(meta))
print("latent rows:", len(lat))
print("merged rows:", len(df))

# =========================
# Features
# =========================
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

need = ["case_id"] + num_cols + cat_cols + latent_cols
missing = [c for c in need if c not in df.columns]
if missing:
    raise ValueError("missing columns in merged df: " + ", ".join(missing))

X = df[num_cols + cat_cols].copy()
Y = df[latent_cols].to_numpy(dtype=np.float32)

# =========================
# Train/valid split
# =========================
X_train, X_valid, y_train, y_valid = train_test_split(
    X, Y, test_size=0.2, random_state=RANDOM_STATE
)

# =========================
# Preprocess + model
# =========================
preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ],
    remainder="drop",
)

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
# Train
# =========================
pipe.fit(X_train, y_train)

# =========================
# Eval
# =========================
y_pred = pipe.predict(X_valid)

mse  = mean_squared_error(y_valid, y_pred)
rmse = float(np.sqrt(mse))
mae  = mean_absolute_error(y_valid, y_pred)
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

joblib.dump(pipe, MODEL_PATH)
print("saved:", MODEL_PATH)

sample_n = min(10, len(X_valid))
sample = pd.DataFrame(y_pred[:sample_n], columns=latent_cols)
sample.insert(0, "case_id", df.loc[X_valid.index[:sample_n], "case_id"].values)
sample.to_csv(os.path.join(OUT_DIR, "pred_latent_sample.csv"), index=False, encoding="utf-8-sig")
print("saved sample preds")

if __name__ == "__main__":
    pass
