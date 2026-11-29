"""
Prediksi harga penutupan BBCA.JK dengan SimpleRNN dan LSTM  --  versi STABIL.

Peningkatan stabilitas:
  1. Data lebih panjang (2019-2025); split berdasarkan tanggal (uji = 2025).
  2. Target = log-return harian (lebih stasioner), harga direkonstruksi dari return.
  3. Multi-fitur: return, perubahan volume, rasio MA, RSI, volatilitas, rentang H-L.
  4. Model kecil + Huber loss + EarlyStopping + ReduceLROnPlateau + clipnorm.
  5. Banyak seed (N_SEEDS) -> laporan mean +- std, plus ENSEMBLE rata-rata antar-seed.

Jalankan: python train.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yfinance as yf
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Sequential, layers, callbacks, optimizers

# ---------------- Konfigurasi ----------------
TICKER, START, END = "BBCA.JK", "2019-01-01", "2025-12-31"
TRAIN_END, VAL_END = "2023-12-31", "2024-12-31"   # train <=2023, val=2024, test=2025
WINDOW = 30
EPOCHS = int(os.environ.get("EPOCHS", 150))
N_SEEDS = int(os.environ.get("N_SEEDS", 5))
BATCH = 32

os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)
try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass

# ---------------- 1. Data ----------------
raw = yf.download(TICKER, start=START, end=END, auto_adjust=False, progress=False)
raw.columns = [c[0] if isinstance(c, tuple) else c for c in raw.columns]
raw = raw[["Open", "High", "Low", "Close", "Volume"]].dropna()
raw.to_csv("data/bbca_2019_2025.csv")
print(f"Data: {raw.index[0].date()} s/d {raw.index[-1].date()} ({len(raw)} baris)")

# ---------------- 2. Feature engineering ----------------
def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).rolling(n).mean()
    dn = (-d.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + up / (dn + 1e-9))

df = pd.DataFrame(index=raw.index)
df["Close"] = raw["Close"]
df["ret"] = np.log(raw["Close"]).diff()
df["vol_chg"] = np.log(raw["Volume"].replace(0, np.nan).ffill()).diff()
df["ma10"] = raw["Close"] / raw["Close"].rolling(10).mean() - 1
df["ma30"] = raw["Close"] / raw["Close"].rolling(30).mean() - 1
df["rsi"] = rsi(raw["Close"]) / 100
df["volat"] = df["ret"].rolling(10).std()
df["hl"] = (raw["High"] - raw["Low"]) / raw["Close"]
df = df.replace([np.inf, -np.inf], np.nan).dropna()
FEATS = ["ret", "vol_chg", "ma10", "ma30", "rsi", "volat", "hl"]

# ---------------- 3. Split kronologis berdasarkan tanggal ----------------
tr_mask = df.index <= TRAIN_END
scaler = StandardScaler().fit(df.loc[tr_mask, FEATS])       # fit hanya di train
F = scaler.transform(df[FEATS])
ret = df["ret"].values
RET_STD = ret[tr_mask].std()                                 # skala target
y_all = ret / RET_STD

def windows(mask):
    idx = [i for i in np.where(mask)[0] if i >= WINDOW]
    X = np.stack([F[i - WINDOW:i] for i in idx])
    return X, y_all[idx], np.array(idx)

va_mask = (df.index > TRAIN_END) & (df.index <= VAL_END)
te_mask = df.index > VAL_END
X_tr, y_tr, _ = windows(tr_mask)
X_va, y_va, _ = windows(va_mask)
X_te, y_te, i_te = windows(te_mask)
print("Train/Val/Test:", X_tr.shape, X_va.shape, X_te.shape)

close = df["Close"].values
prev_close = close[i_te - 1]
true_close = close[i_te]
true_ret = ret[i_te]
dates_te = df.index[i_te]

# ---------------- 4. Model ----------------
def build(kind):
    cell = layers.LSTM if kind == "LSTM" else layers.SimpleRNN
    m = Sequential([
        layers.Input(shape=(WINDOW, len(FEATS))),
        cell(32, return_sequences=True, dropout=0.1),
        layers.Dropout(0.2),
        cell(16),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ])
    m.compile(optimizer=optimizers.Adam(1e-3, clipnorm=1.0), loss=tf.keras.losses.Huber())
    return m

def to_price(pred_scaled):
    return prev_close * np.exp(pred_scaled * RET_STD)

def metrics(price_pred):
    err = price_pred - true_close
    pr = np.log(price_pred / prev_close)
    return dict(
        RMSE=float(np.sqrt(np.mean(err ** 2))),
        MAE=float(np.mean(np.abs(err))),
        MAPE=float(np.mean(np.abs(err / true_close)) * 100),
        R2=float(1 - np.sum(err ** 2) / np.sum((true_close - true_close.mean()) ** 2)),
        DirAcc=float(np.mean(np.sign(pr) == np.sign(true_ret)) * 100),
    )

# ---------------- 5. Latihan multi-seed ----------------
rows, seed_preds, hists = [], {"SimpleRNN": [], "LSTM": []}, {}
naive = metrics(prev_close); naive["DirAcc"] = float("nan")   # naive tidak punya arah
rows.append({"Model": "Naive (t-1)", "Seed": "-", **naive})   # return = 0

for kind in ["SimpleRNN", "LSTM"]:
    for s in range(N_SEEDS):
        seed = 42 + s
        tf.keras.utils.set_random_seed(seed)
        model = build(kind)
        cbs = [callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True),
               callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_lr=1e-5)]
        h = model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=EPOCHS,
                      batch_size=BATCH, callbacks=cbs, verbose=0, shuffle=True)
        if s == 0:
            hists[kind] = h.history
        p = model(X_te, training=False).numpy().ravel()
        seed_preds[kind].append(p)
        rows.append({"Model": kind, "Seed": seed, **metrics(to_price(p))})
        print(kind, seed, {k: round(v, 3) for k, v in rows[-1].items() if k not in ("Model", "Seed")})

# Ensemble = rata-rata prediksi antar-seed
for kind in ["SimpleRNN", "LSTM"]:
    ens = np.mean(seed_preds[kind], axis=0)
    rows.append({"Model": f"{kind} (ensemble)", "Seed": "ens", **metrics(to_price(ens))})

per_seed = pd.DataFrame(rows)
per_seed.round(4).to_csv("results/metrics_per_seed.csv", index=False)

# Ringkasan mean +- std
cols = ["RMSE", "MAE", "MAPE", "R2", "DirAcc"]
summ = []
for name, g in per_seed[~per_seed["Model"].str.contains("ensemble")].groupby("Model", sort=False):
    row = {"Model": name}
    for c in cols:
        row[c] = (f"{g[c].mean():.3f} +- {g[c].std(ddof=0):.3f}" if len(g) > 1
                  else ("-" if np.isnan(g[c].iloc[0]) else f"{g[c].iloc[0]:.3f}"))
    summ.append(row)
for _, r in per_seed[per_seed["Model"].str.contains("ensemble")].iterrows():
    summ.append({"Model": r["Model"], **{c: f"{r[c]:.3f}" for c in cols}})
summary = pd.DataFrame(summ)
summary.to_csv("results/metrics_summary.csv", index=False)
print("\n", summary.to_string(index=False))

# ---------------- 6. Grafik ----------------
plt.figure(figsize=(8, 4))
for k, h in hists.items():
    plt.plot(h["loss"], label=f"{k} train"); plt.plot(h["val_loss"], "--", label=f"{k} val")
plt.xlabel("Epoch"); plt.ylabel("Huber loss"); plt.legend(); plt.title("Learning curve (seed pertama)")
plt.tight_layout(); plt.savefig("results/learning_curve.png", dpi=150); plt.close()

plt.figure(figsize=(10, 4.5))
plt.plot(dates_te, true_close, color="black", label="Aktual")
plt.plot(dates_te, prev_close, color="gray", alpha=0.6, label="Naive (t-1)")
for kind in ["SimpleRNN", "LSTM"]:
    plt.plot(dates_te, to_price(np.mean(seed_preds[kind], axis=0)), alpha=0.85, label=f"{kind} (ensemble)")
plt.title(f"{TICKER}: prediksi vs aktual, data uji 2025")
plt.xlabel("Tanggal"); plt.ylabel("Harga penutupan (IDR)"); plt.legend()
plt.tight_layout(); plt.savefig("results/prediction.png", dpi=150); plt.close()

plt.figure(figsize=(7, 4))
data = [per_seed[per_seed["Model"] == k]["RMSE"].values for k in ["SimpleRNN", "LSTM"]]
plt.boxplot(data)
plt.xticks([1, 2], ["SimpleRNN", "LSTM"])
plt.axhline(per_seed[per_seed["Model"] == "Naive (t-1)"]["RMSE"].iloc[0], color="red", ls="--", label="Naive")
plt.ylabel("RMSE (IDR)"); plt.title("Sebaran RMSE antar-seed"); plt.legend()
plt.tight_layout(); plt.savefig("results/seed_variance.png", dpi=150); plt.close()
