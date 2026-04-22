# app.py

# Streamlit: 7入力(タイプ形式) → latent予測 → AE decoder → 影画像表示



import os

import numpy as np

import pandas as pd

from PIL import Image, ImageDraw, ImageFont

import streamlit as st

import streamlit.components.v1 as components

import joblib

import torch

import torch.nn as nn

import time

import io

import base64



# 設定

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
DATASET_DIR = os.path.join(ROOT_DIR, "lb_dataset")



REGRESSOR_PKL = os.path.join(DATASET_DIR, "latent_reg_out", "latent_regressor.pkl")

AE_WEIGHTS    = os.path.join(DATASET_DIR, "ae_full_out", "ae_weights.pt")



# 画像

W, H = 70, 70

PIXEL_COUNT = W * H

LATENT_DIM = 64



# AE学習時のスケール

Y_CLIP_MAX = 5.0



# 表示ルール：0黒、5以上白、10分割

CLIP_MAX = 5.0

LEVELS = 10

SCALE = 12  # 見やすさ（10〜20推奨）



DEVICE = "cuda" if torch.cuda.is_available() else "cpu"



# =========================

# Decoder 定義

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



@st.cache_resource

def load_models():

    reg = joblib.load(REGRESSOR_PKL)



    sd = torch.load(AE_WEIGHTS, map_location=DEVICE)

    dec = Decoder(latent_dim=LATENT_DIM).to(DEVICE)



    # model.decoder.* → decoder.net.*

    dec_sd = {}

    for k, v in sd.items():

        if k.startswith("decoder."):

            dec_sd[k.replace("decoder.", "net.")] = v

    dec.load_state_dict(dec_sd, strict=False)

    dec.eval()



    return reg, dec



# =========================

# 画像化

# =========================

def hours_to_gray(h: float) -> int:

    x = min(max(float(h), 0.0), CLIP_MAX) / CLIP_MAX

    level = int(round(x * (LEVELS - 1)))

    gray = int(round(level * 255.0 / (LEVELS - 1)))

    return gray



def vec4900_to_pil(vec4900_hours: np.ndarray, window_width_mm: float, thk_mm: float) -> Image.Image:

    mat = np.array(vec4900_hours, dtype=float).reshape((H, W), order="F")

    mat = np.flipud(mat)

    gray = np.vectorize(hours_to_gray)(mat).astype(np.uint8)

    img = Image.fromarray(gray, mode="L")

    img = img.resize((W * SCALE, H * SCALE), resample=Image.NEAREST)



    # Overlays (ruler + legend need extra canvas)

    pad = 10

    ruler_h = 40

    legend_w = 110

    base_w, base_h = img.size

    canvas_w = base_w + legend_w + pad * 2

    canvas_h = base_h + ruler_h + pad * 2

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))

    canvas.paste(img.convert("RGB"), (pad, pad))



    draw = ImageDraw.Draw(canvas)

    try:

        font_ruler = ImageFont.truetype("arial.ttf", 18)

        font_legend = ImageFont.truetype("arial.ttf", 16)

        font_label = ImageFont.truetype("arial.ttf", 18)

    except OSError:

        font_ruler = ImageFont.load_default()

        font_legend = ImageFont.load_default()

        font_label = ImageFont.load_default()



    # Rectangle at top-center (wood-like brown)

    px_per_m = (W * SCALE) / 7.0

    rect_w_px = max(1, int(round((window_width_mm / 1000.0) * px_per_m)))

    rect_h_px = max(1, int(round((thk_mm / 1000.0) * px_per_m)))

    rect_x0 = pad + (base_w - rect_w_px) // 2

    rect_y0 = pad

    rect_x1 = rect_x0 + rect_w_px

    rect_y1 = rect_y0 + rect_h_px

    draw.rectangle([rect_x0, rect_y0, rect_x1, rect_y1], fill=(231, 201, 157))



    # Ruler (0-7m, 1m ticks)

    ruler_y0 = pad + base_h + 5

    ruler_y1 = ruler_y0 + 20

    for i in range(0, 8):

        x = pad + int(round(i * px_per_m))

        draw.line([x, ruler_y0, x, ruler_y1], fill=(0, 0, 0), width=1)

        draw.text((x - 6, ruler_y1 + 2), f"{i}", fill=(0, 0, 0), font=font_ruler)

    draw.text((pad, ruler_y1 + 22), "m", fill=(0, 0, 0), font=font_ruler)



    # Grayscale legend (0..5, 10 levels)

    leg_x0 = pad + base_w + 20

    leg_y0 = pad

    block_h = base_h / LEVELS

    for i in range(LEVELS):

        value = (CLIP_MAX / (LEVELS - 1)) * i

        g = hours_to_gray(value)

        y0 = int(round(leg_y0 + i * block_h))

        y1 = int(round(leg_y0 + (i + 1) * block_h))

        draw.rectangle([leg_x0, y0, leg_x0 + 24, y1], fill=(g, g, g), outline=(0, 0, 0))

        draw.text((leg_x0 + 30, y0 + 2), f"{value:.1f}", fill=(0, 0, 0), font=font_legend)



    # Vertical legend label

    label = "Sunlight Time（h）"

    label_x = leg_x0 + 70

    label_y = leg_y0

    for ch in label:

        draw.text((label_x, label_y), ch, fill=(0, 0, 0), font=font_label)

        label_y += font_label.size + 2



    return canvas



def pil_to_base64_png(img: Image.Image) -> str:

    buf = io.BytesIO()

    img.save(buf, format="PNG")

    return base64.b64encode(buf.getvalue()).decode("ascii")



# =========================

# UI

# =========================

st.set_page_config(page_title="Shadow Predictor", layout="centered")



st.title("日射影（床）予測デモ")

st.write("7つの入力をタイプすると、予測された影のグレースケール画像を出力します。")



# season → month/day（あなたのルール）

SEASON_TO_MD = {

    "春分": (3, 21),

    "夏至": (6, 21),

    "秋分": (9, 21),

    "冬至": (12, 21),

}



# orientation_label → deg（0=北、90=東、180=南、270=西）

ORIENT_TO_DEG = {

    "N": 0.0,

    "NE": 45.0,

    "E": 90.0,

    "SE": 135.0,

    "S": 180.0,

    "SW": 225.0,

    "W": 270.0,

    "NW": 315.0,

}



with st.form("inputs"):

    c1, c2 = st.columns(2)



    with c1:

        window_width = st.number_input("窓の幅 w (500〜2000)", min_value=500, max_value=2000, value=1200, step=1)

        window_height = st.number_input("窓の高さ h_win (500〜2000)", min_value=500, max_value=2000, value=1200, step=1)

        sill_height = st.number_input("窓の床からの高さ sill (0〜1500)", min_value=0, max_value=1500, value=800, step=1)

        division_count = st.number_input("分割数 div (2〜15)", min_value=2, max_value=15, value=6, step=1)



    with c2:

        louver_thickness = st.number_input("格子厚 thk (30〜100)", min_value=30, max_value=100, value=60, step=1)

        orientation_label = st.selectbox("方角 (八方位)", ["N","NE","E","SE","S","SW","W","NW"], index=4)

        season_name = st.selectbox("季節", ["春分","夏至","秋分","冬至"], index=1)



    submitted = st.form_submit_button("予測する")



# =========================

# 推論

# =========================

if submitted:

    t0 = time.perf_counter()

    reg, dec = load_models()



    orient_deg = ORIENT_TO_DEG[orientation_label]

    month, day = SEASON_TO_MD[season_name]



    def predict_image(div_count: int, thk_mm: int):

        # regressor????????????Eeta.csv???E

        X = pd.DataFrame([dict(

            window_width=int(window_width),

            window_height=int(window_height),

            orientation_deg=float(orient_deg),

            sill_height=int(sill_height),

            division_count=int(div_count),

            louver_thickness=int(thk_mm),

            month=int(month),

            day=int(day),

            orientation_label=str(orientation_label),

            season_name=str(season_name),

        )])



        # latent??

        z_pred = reg.predict(X)

        z_pred = np.asarray(z_pred, dtype=np.float32)



        # decoder???EE..1E

        with torch.no_grad():

            zb = torch.from_numpy(z_pred).to(DEVICE)

            y01 = dec(zb).cpu().numpy()[0]



        # 0..5h ???E

        y_h = y01 * Y_CLIP_MAX

        return y_h



    y_h_main = predict_image(division_count, louver_thickness)

    y_h_ref = predict_image(2, 30)



    img_main = vec4900_to_pil(y_h_main, window_width, louver_thickness)

    img_ref = vec4900_to_pil(y_h_ref, window_width, 30)

    server_elapsed = time.perf_counter() - t0



    st.caption(f"orientation_deg={orient_deg} / month={month} / day={day}")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            "<div style='text-align:center;font-size:24px;margin-bottom:6px;'>\u683c\u5b50\u7121</div>",
            unsafe_allow_html=True,
        )
        st.image(
            img_ref,
            caption="Predicted shadow map (div=2, thk=30)",
        )
    with col_b:
        st.markdown(
            "<div style='text-align:center;font-size:24px;margin-bottom:6px;'>\u683c\u5b50\u6709</div>",
            unsafe_allow_html=True,
        )
        img_main_b64 = pil_to_base64_png(img_main)
        html_height = img_main.height + 80
        html = """
        <div style="max-width:100%;">
          <img id="pred-img" src="data:image/png;base64,__IMG_B64__" style="max-width:100%;height:auto;" />
          <div id="pred-timer" style="font-family:monospace;font-size:14px;margin-top:6px;">
            render_time_sec: measuring...
          </div>
        </div>
        <script>
          (function() {
            const serverElapsed = __SERVER_ELAPSED__;
            const t0 = performance.now();
            const img = document.getElementById("pred-img");
            const done = function() {
              const clientElapsed = (performance.now() - t0) / 1000.0;
              const total = serverElapsed + clientElapsed;
              const el = document.getElementById("pred-timer");
              el.textContent = "render_time_sec (server+client): " + total.toFixed(3) + " (server=" + serverElapsed.toFixed(3) + ", client=" + clientElapsed.toFixed(3) + ")";
            };
            if (img.complete) {
              done();
            } else {
              img.onload = done;
            }
          })();
        </script>
        """
        html = html.replace("__IMG_B64__", img_main_b64).replace("__SERVER_ELAPSED__", f"{server_elapsed:.6f}")
        components.html(html, height=html_height)
        st.caption("Predicted shadow map (input settings)")

    st.write(


        {

            "pred_h_min": float(y_h_main.min()),

            "pred_h_mean": float(y_h_main.mean()),

            "pred_h_max": float(y_h_main.max()),

        }

    )

