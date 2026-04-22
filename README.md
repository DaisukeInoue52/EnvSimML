# EnvSimML

建具まわりの日射・影のシミュレーション結果を、機械学習で高速に予測するためのプロジェクトです。

GHで日射シミュレーションを回し、そのデータをもとに機械学習で結果を予測します。シミュレーション結果の画像を 70 x 70 = 4900 個のピクセル値として扱い、Autoencoder で潜在表現に圧縮します。その後、窓寸法・方角・季節などの入力条件から潜在表現を予測し、Decoder で画像に復元します。

## フォルダ構成

```text
EnvSimML/
├── README.md
├── requirements.txt
├── evaluation/
│   ├── app.py
│   ├── compare_gt_pred_images.py
│   ├── evaluation.py
│   ├── evaluation_ssim.py
│   ├── evaluation_normal.py
│   └── evaluation_normal_ssim.py
├── lb_dataset/
│   ├── meta.csv
│   ├── pixel_csv/
│   ├── train_ae_weighted_full.py
│   ├── make_latent_csv.py
│   ├── train_latent_regressor.py
│   └── predict_image_from_inputs.py
└── lb_dataset_normal/
    ├── meta_open.csv
    ├── train_ae_weighted_normal.py
    ├── make_latent_normal.py
    ├── train_latent_regressor_normal_mlp.py
    └── app_normal.py
```

## データセット

このプロジェクトでは、2種類のデータセットを分けて扱います。

- `lb_dataset`
  - 格子あり条件を含むデータセットです。
  - `meta.csv` にケースIDと入力条件が入っています。
  - `pixel_csv/` に正解画像のピクセルCSVがあります。
  - `latent.csv` は Autoencoder の Encoder で作成される潜在変数です。
  - `ae_full_out/` と `latent_reg_out/` に学習済みモデルや評価値が出力されます。

- `lb_dataset_normal`
  - 格子なし条件のデータセットです。
  - `meta_open.csv` にケースIDと入力条件が入っています。
  - `pixel_csv_open/` に正解画像のピクセルCSVを置く想定です。
  - `latent_normal.csv` は Autoencoder の Encoder で作成される潜在変数です。
  - `ae_full_out_normal/` と `latent_reg_out_normal_mlp/` に学習済みモデルや評価値が出力されます。

現在のリポジトリには `lb_dataset_normal/pixel_csv_open/` が含まれていない場合があります。その場合でも、学習済みの `ae_weights.pt` と `latent_regressor.pkl` があれば Streamlit アプリでの推論は実行できます。正解CSVを使う再学習・潜在変数作成・評価を行う場合は、`pixel_csv_open/` を追加してください。

添付のGHファイルは７つのインプット（窓の高さ、幅、方角、季節など）をランダムに変化させ、その時の日射量を自動的に保存します。保存されたデータは指定のフォルダに自動的にできます。以下の２つのファイルが作成されます。
`meta.csv` 、`pixel_csv/`

## 環境設定

Python 3.10 以上を推奨します。以下では `python` と書いていますが、macOS などで `python` コマンドが見つからない場合は `python3` に置き換えてください。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows の場合は、仮想環境の有効化を次のようにします。

```bash
.venv\Scripts\activate
```

## 格子ありデータの学習

`lb_dataset` を使う場合の基本的な実行順です。

```bash
python lb_dataset/train_ae_weighted_full.py
python lb_dataset/make_latent_csv.py
python lb_dataset/train_latent_regressor.py
```

各スクリプトは、自分自身のあるフォルダを基準にデータを読み込みます。そのためPC固有の絶対パスを書き換える必要はありません。

主な出力は以下です。

- `lb_dataset/ae_full_out/ae_weights.pt`
- `lb_dataset/latent.csv`
- `lb_dataset/latent_reg_out/latent_regressor.pkl`
- `lb_dataset/latent_reg_out/metrics.txt`

## 格子なしデータの学習

`lb_dataset_normal` を使う場合の基本的な実行順です。

```bash
python lb_dataset_normal/train_ae_weighted_normal.py
python lb_dataset_normal/make_latent_normal.py
python lb_dataset_normal/train_latent_regressor_normal_mlp.py
```

この手順には `lb_dataset_normal/pixel_csv_open/` が必要です。

主な出力は以下です。

- `lb_dataset_normal/ae_full_out_normal/ae_weights.pt`
- `lb_dataset_normal/latent_normal.csv`
- `lb_dataset_normal/latent_reg_out_normal_mlp/latent_regressor.pkl`
- `lb_dataset_normal/latent_reg_out_normal_mlp/metrics.txt`

## 評価

評価用スクリプトは `evaluation/` にまとめています。

格子ありデータの評価:

```bash
python evaluation/evaluation.py
python evaluation/evaluation_ssim.py
```

格子なしデータの評価:

```bash
python evaluation/evaluation_normal.py
python evaluation/evaluation_normal_ssim.py
```

格子あり・格子なしの予測画像を比較する場合:

```bash
python evaluation/compare_gt_pred_images.py
```

評価結果は主に以下へ出力されます。

- `evaluation/evaluation_out/`
- `evaluation/evaluation_out_ssim/`
- `evaluation/evaluation_out_normal/`
- `evaluation/evaluation_out_normal_ssim/`
- `lb_dataset/compare_out/`

## アプリで推論する

格子ありモデルのデモ:

```bash
streamlit run evaluation/app.py
```

格子なしモデルのデモ:

```bash
streamlit run lb_dataset_normal/app_normal.py
```

アプリは学習済みの `latent_regressor.pkl` と `ae_weights.pt` を読み込み、入力条件から影画像を予測します。

## 主な処理の流れ

1. `pixel_csv/` または `pixel_csv_open/` のCSVを読み込む。
2. Autoencoder を学習し、画像を潜在変数に圧縮できるようにする。
3. Encoder で各ケースの潜在変数CSVを作成する。
4. `meta.csv` または `meta_open.csv` の入力条件から潜在変数を予測する回帰モデルを学習する。
5. 回帰モデルの予測潜在変数を Decoder で画像に戻す。
6. 正解画像と予測画像を比較し、MAE、RMSE、R2、SSIM などで評価する。

## 注意

学習済み重み、出力画像、大量のCSVは容量が大きくなりやすいです。GitHub にアップロードする前に、必要に応じて `.gitignore` で除外してください。
