import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(page_title="GRU – Temperature Forecast", page_icon="🌡️", layout="wide")

st.title("🌡️ GRU – Gated Recurrent Unit for Temperature Forecasting")
st.markdown("A **GRU** network (a lighter alternative to LSTM with fewer gates) forecasts daily temperature from a synthetic dataset.")

st.sidebar.header("⚙️ Settings")
seq_len  = st.sidebar.slider("Sequence Length",     7,  60, 14)
gru_u1   = st.sidebar.slider("GRU Units Layer 1",  16, 128, 64, step=16)
gru_u2   = st.sidebar.slider("GRU Units Layer 2",   8,  64, 32, step=8)
epochs   = st.sidebar.slider("Epochs",               5,  50, 20)
dropout  = st.sidebar.slider("Dropout",              0.0, 0.5, 0.2, step=0.1)

# ── Generate synthetic temperature data ────────────────────────────────────
@st.cache_data
def gen_temp(n=1500):
    np.random.seed(0)
    t    = np.arange(n)
    temp = 15 + 10 * np.sin(2 * np.pi * t / 365) + np.random.randn(n) * 2
    return temp

temp_data = gen_temp()
st.subheader("🌍 Synthetic Daily Temperature (°C)")
fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(temp_data[:365], color="tomato")
ax.set_xlabel("Day"); ax.set_ylabel("Temp (°C)")
ax.set_title("One year of synthetic temperature")
st.pyplot(fig)

# ── Preprocess ──────────────────────────────────────────────────────────────
def build_seq(data, seq):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data.reshape(-1,1))
    X, y   = [], []
    for i in range(len(scaled) - seq):
        X.append(scaled[i:i+seq])
        y.append(scaled[i+seq])
    X, y   = np.array(X), np.array(y)
    split  = int(len(X) * 0.8)
    return X[:split], X[split:], y[:split], y[split:], scaler

X_tr, X_te, y_tr, y_te, scaler = build_seq(temp_data, seq_len)
st.write(f"Train: **{len(X_tr)}** | Test: **{len(X_te)}**")

if st.button("🚀 Train GRU"):
    with st.spinner("Training GRU …"):
        model = keras.Sequential([
            layers.GRU(gru_u1, return_sequences=True, input_shape=(seq_len, 1)),
            layers.Dropout(dropout),
            layers.GRU(gru_u2),
            layers.Dropout(dropout),
            layers.Dense(1),
        ])
        model.compile(optimizer="adam", loss="mse", metrics=["mae"])
        history = model.fit(X_tr, y_tr, epochs=epochs,
                            batch_size=32, validation_split=0.1, verbose=0)

    mse  = model.evaluate(X_te, y_te, verbose=0)[0]
    preds   = scaler.inverse_transform(model.predict(X_te, verbose=0))
    actuals = scaler.inverse_transform(y_te)

    rmse = np.sqrt(mse)
    st.success(f"✅ Test RMSE: **{rmse:.3f}°C**")

    col1, col2 = st.columns(2)
    with col1:
        fig2, ax2 = plt.subplots()
        ax2.plot(history.history["loss"],     label="Train Loss")
        ax2.plot(history.history["val_loss"], label="Val Loss")
        ax2.set_title("MSE Loss"); ax2.legend()
        st.pyplot(fig2)
    with col2:
        fig3, ax3 = plt.subplots()
        ax3.plot(actuals[:100], label="Actual",    color="tomato")
        ax3.plot(preds[:100],   label="Predicted", color="steelblue", linestyle="--")
        ax3.set_title("Actual vs Predicted (first 100 days)"); ax3.legend()
        st.pyplot(fig3)

    st.session_state["gru_model"]  = model
    st.session_state["gru_scaler"] = scaler

st.subheader("🔮 Forecast Next Day")
user_seq = st.text_input("Enter last temperature readings (comma-separated °C)",
                          value=", ".join([f"{v:.1f}" for v in temp_data[-seq_len:]]))
if st.button("Predict"):
    if "gru_model" not in st.session_state:
        st.warning("Train first.")
    else:
        try:
            vals = np.array([float(v.strip()) for v in user_seq.split(",")])[-seq_len:]
            sc   = st.session_state["gru_scaler"]
            inp  = sc.transform(vals.reshape(-1,1)).reshape(1, seq_len, 1)
            out  = sc.inverse_transform(st.session_state["gru_model"].predict(inp, verbose=0))
            st.metric("Predicted Next Day Temp", f"{out[0][0]:.2f} °C")
        except Exception as e:
            st.error(str(e))

st.markdown("---")
st.markdown("**Architecture:** GRU → Dropout → GRU → Dropout → Dense(1) | GRU has reset & update gates (vs LSTM's 3 gates)")
