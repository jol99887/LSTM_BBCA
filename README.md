# Prediksi Harga Saham BBCA dengan RNN dan LSTM

## 1. Introduction

Data deret waktu (*time series*) memiliki ketergantungan antar-waktu, sehingga model yang mampu mengingat konteks masa lalu sangat sesuai untuk menanganinya. **Recurrent Neural Network (RNN)** memproses data secara berurutan dengan *hidden state*, namun rentan terhadap masalah *vanishing gradient* pada urutan panjang. **Long Short-Term Memory (LSTM)** mengatasinya melalui mekanisme gerbang (*forget, input, output gate*) dan *cell state* yang menjaga informasi jangka panjang.

Proyek ini memprediksi harga penutupan harian saham **Bank Central Asia (BBCA.JK)** menggunakan SimpleRNN dan LSTM, lalu membandingkannya dengan baseline *naive*. Tujuannya:
1. Membangun model SimpleRNN dan LSTM untuk peramalan harga saham.
2. Membandingkan keduanya dengan baseline secara adil dan stabil (multi-*seed*).
3. Mengevaluasi dengan RMSE, MAE, MAPE, R², dan akurasi arah.

## 2. Case Description

| Item | Keterangan |
|---|---|
| Masalah | Regresi *time series*, *one-step-ahead forecasting* |
| Target model | *Log-return* harian hari ke-*t*; harga direkonstruksi: `Close_t = Close_{t-1} · exp(return)` |
| Input | 30 hari terakhir × 7 fitur, bentuk `(samples, 30, 7)` |
| Model | SimpleRNN dan LSTM (32→16 unit) + Dropout + Dense(16) |
| Baseline | *Naive*: harga hari ini = harga kemarin (return = 0) |
| Split (berdasarkan tanggal) | Train: 2019–2023, Validasi: 2024, **Uji: 2025** |

**Strategi agar hasil stabil**

| Teknik | Dampak |
|---|---|
| Data lebih panjang (2019–2025, 1.705 baris) | Sampel latih lebih banyak, varians hasil turun |
| Memprediksi *return*, bukan harga mentah | Data lebih stasioner |
| 7 fitur (return, volume, MA, RSI, volatilitas, rentang H–L) | Sinyal lebih kaya |
| Model kecil, Dropout, Huber loss, *gradient clipping* | Mengurangi *overfitting* dan pengaruh *outlier* |
| EarlyStopping + ReduceLROnPlateau | Konvergensi lebih halus |
| 5 *seed* + ensemble rata-rata | Hasil dilaporkan mean ± std |

Catatan: harga saham mendekati *random walk*, sehingga baseline *naive* sulit dikalahkan. Proyek ini untuk tujuan edukasi, bukan saran investasi.

## 3. Data Description

- **Sumber**: Yahoo Finance melalui library `yfinance` (data pasar nyata, ticker `BBCA.JK`, Bursa Efek Indonesia).
- **Periode**: 1 Januari 2019 – 30 Desember 2025, harian (hari bursa), total 1.705 baris. Data uji sepenuhnya tahun **2025**, validasi tahun **2024**.
- **Pembagian sampel** (setelah *windowing* 30 hari): train 1.173, validasi 237, uji 236.
- **Data mentah**: `Open, High, Low, Close, Volume`, disimpan di `data/bbca_2019_2025.csv`.

**Fitur turunan**

| Fitur | Definisi |
|---|---|
| `ret` | log-return harian dari Close |
| `vol_chg` | log-perubahan Volume |
| `ma10`, `ma30` | Close / rata-rata bergerak 10 dan 30 hari − 1 |
| `rsi` | RSI 14 hari (÷100) |
| `volat` | simpangan baku return 10 hari |
| `hl` | (High − Low) / Close |

**Praproses**
1. Menghapus nilai kosong dan tak hingga.
2. `StandardScaler` di-*fit* hanya pada data train (mencegah *data leakage*); target diskalakan dengan simpangan baku return train.
3. *Sliding window* 30 hari → return hari berikutnya.
4. Split kronologis berdasarkan tanggal.

## 4. Performance Analysis

**Metrik**
- **RMSE, MAE** (Rupiah) dan **MAPE** (%) pada harga hasil rekonstruksi.
- **R²** pada harga. Nilainya tinggi karena harga bersifat persisten, jadi dibandingkan dengan *naive*.
- **DirAcc** (%): ketepatan arah naik/turun; 50% setara tebakan acak.

**Hasil pada data uji 2025** (5 *seed*: 42–46)

| Model | RMSE (IDR) | MAE (IDR) | MAPE (%) | R² | DirAcc (%) |
|---|---|---|---|---|---|
| Naive (t-1) | **157,021** | **115,678** | **1,354** | **0,928** | – |
| SimpleRNN (mean ± std) | 158,938 ± 0,934 | 116,965 ± 0,841 | 1,369 ± 0,010 | 0,926 ± 0,001 | 48,305 ± 2,680 |
| LSTM (mean ± std) | 161,596 ± 2,848 | 120,688 ± 2,812 | 1,412 ± 0,032 | 0,924 ± 0,003 | 50,424 ± 1,914 |
| SimpleRNN (ensemble) | 157,690 | 115,709 | 1,355 | 0,928 | 50,000 |
| LSTM (ensemble) | 159,448 | 118,794 | 1,390 | 0,926 | 51,271 |

![Learning curve](results/learning_curve.png)
![Prediksi vs aktual](results/prediction.png)
![Sebaran RMSE antar-seed](results/seed_variance.png)

**Analisis**

Pada data uji 2025 (236 hari bursa), baseline *naive* mencatat RMSE terendah (157,02 IDR). SimpleRNN (158,94 ± 0,93) dan LSTM (161,60 ± 2,85) tidak mengalahkan baseline, masing-masing sekitar 1,2% dan 2,9% lebih tinggi.

- **Stabilitas**: simpangan baku antar-*seed* kecil, sehingga pelatihan konsisten. SimpleRNN lebih stabil daripada LSTM.
- **Efek ensemble**: merata-ratakan prediksi lima *seed* menurunkan error (SimpleRNN 157,69; LSTM 159,45). Ensemble SimpleRNN hampir setara *naive* (selisih 0,4%).
- **LSTM vs SimpleRNN**: LSTM tidak menunjukkan keunggulan pada data harian sebanyak ini.
- **Arah**: akurasi arah 48–51% setara tebakan acak, dan selisihnya dari 50% masih dalam batas variasi statistik untuk 236 sampel.
- **R²**: nilai tinggi (0,92–0,93) juga dicapai *naive*, sehingga mencerminkan persistensi harga, bukan kemampuan prediktif model.
- **Kesimpulan**: hasil ini sejalan dengan sifat harga saham yang mendekati *random walk*; harga dan indikator teknikal masa lalu tidak cukup informatif untuk memprediksi pergerakan harian secara andal.

## 5. Coding

**Struktur repositori**
```
.
├── README.md
├── requirements.txt
├── train.py                   # pipeline: data → fitur → model → evaluasi → grafik
├── data/bbca_2019_2025.csv
└── results/
    ├── metrics_per_seed.csv
    ├── metrics_summary.csv
    ├── learning_curve.png
    ├── prediction.png
    └── seed_variance.png
```

**Cara menjalankan (Google Colab)**
```python
!pip install -q yfinance
!python train.py
```

**Fitur dan target (return)**
```python
df["ret"] = np.log(raw["Close"]).diff()
df["ma10"] = raw["Close"] / raw["Close"].rolling(10).mean() - 1
df["rsi"] = rsi(raw["Close"]) / 100
```

**Split berdasarkan tanggal, scaler hanya dari train**
```python
tr_mask = df.index <= "2023-12-31"
scaler = StandardScaler().fit(df.loc[tr_mask, FEATS])
va_mask = (df.index > "2023-12-31") & (df.index <= "2024-12-31")
te_mask = df.index > "2024-12-31"
```

**Arsitektur (LSTM; ganti `LSTM` dengan `SimpleRNN` untuk RNN)**
```python
model = Sequential([
    layers.Input(shape=(30, 7)),
    layers.LSTM(32, return_sequences=True, dropout=0.1),
    layers.Dropout(0.2),
    layers.LSTM(16),
    layers.Dense(16, activation="relu"),
    layers.Dense(1),
])
model.compile(optimizer=optimizers.Adam(1e-3, clipnorm=1.0), loss=tf.keras.losses.Huber())
```

**Multi-seed dan ensemble**
```python
for seed in range(42, 42 + N_SEEDS):
    tf.keras.utils.set_random_seed(seed)
    ...                                   # latih, simpan prediksi
ens = np.mean(seed_preds[kind], axis=0)   # ensemble antar-seed
price_pred = prev_close * np.exp(ens * RET_STD)
```

Kode lengkap: [`train.py`](train.py).
