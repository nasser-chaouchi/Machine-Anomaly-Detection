import streamlit as st
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import joblib

# --- App title ---
st.title("Pump Sensor Anomaly Detection")

# --- Load model, scaler & PCA ---
try:
    scaler = joblib.load("./model/scaler_lstm.joblib")
    pca = joblib.load("./model/pca_lstm.joblib")
    autoencoder = load_model("./model/autoencoder_lstm_120min.h5")
    autoencoder.compile(optimizer='adam', loss='mse')
    THRESH = joblib.load("./model/threshold_lstm_120min.joblib")
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

SEQ_LEN = 120
ROLL_WINDOW = 30  # rolling window pour mean/std

# --- Function to create sequences ---
def create_sequences(data: np.ndarray, seq_len: int):
    n_samples = data.shape[0] - seq_len
    if n_samples <= 0:
        return np.array([])  # pas assez de lignes
    X = np.lib.stride_tricks.sliding_window_view(data, (seq_len, data.shape[1]))[:n_samples]
    return X.reshape(n_samples, seq_len, data.shape[1])

# --- File uploader ---
uploaded_file = st.file_uploader("Upload CSV of sensor data", type="csv")
if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
        st.write("Data preview:", df.head())

        # --- Encode machine status ---
        if 'machine_status' in df.columns:
            df.replace({'machine_status': {'NORMAL': 0, 'BROKEN': 1, 'RECOVERING': 2}}, inplace=True)

        # --- Drop unnecessary columns & fill NA ---
        drop_cols = [c for c in ['sensor_15', 'sensor_50', 'Unnamed: 0'] if c in df.columns]
        df.drop(drop_cols, axis=1, inplace=True)
        df.fillna(method='ffill', inplace=True)

        # --- Convert timestamp and sort ---
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp').set_index('timestamp')

        # --- Add rolling mean & std features ---
        sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
        for c in sensor_cols:
            df[f"{c}_rmean"] = df[c].rolling(ROLL_WINDOW, min_periods=1).mean()
            df[f"{c}_rstd"]  = df[c].rolling(ROLL_WINDOW, min_periods=1).std().fillna(0)

        # --- Prepare feature columns for scaling (exclude machine_status) ---
        feature_cols = [c for c in df.columns if c != "machine_status"]

        # --- Scale only sensor features ---
        df_scaled = df.copy()
        df_scaled[feature_cols] = scaler.transform(df[feature_cols])

        # --- PCA transform ---
        df_pca = pca.transform(df_scaled[feature_cols])

        # --- Create sequences ---
        X = create_sequences(df_pca, SEQ_LEN)
        timestamps = df.index[SEQ_LEN:]  # timestamp de fin de chaque séquence

        if X.size == 0:
            st.warning(f"Not enough rows to create sequences of length {SEQ_LEN}. Please upload more data.")
        else:
            # --- Predict ---
            X_pred = autoencoder.predict(X)
            mse = np.mean(np.mean((X - X_pred) ** 2, axis=2), axis=1)
            anomalies = mse > THRESH

            # --- Prepare results dataframe ---
            results_df = pd.DataFrame({
                "timestamp": timestamps,
                "mse": mse,
                "anomaly": anomalies
            })

            # --- Display anomalies in red ---
            def highlight_anomaly(row):
                color = 'background-color: red' if row.anomaly else ''
                return [color]*len(row)

            st.write("Anomaly detection results:")
            st.dataframe(results_df.style.apply(highlight_anomaly, axis=1))

            st.line_chart(results_df.set_index("timestamp")["mse"])

            # --- Summary ---
            n_anomalies = np.sum(anomalies)
            st.success(f"Detected {n_anomalies} anomalous sequences out of {len(anomalies)} total sequences.")

            # --- Only anomalies tab ---
            anomalies_df = results_df[results_df.anomaly]
            if not anomalies_df.empty:
                st.subheader("Detected Anomalies")
                st.dataframe(anomalies_df)

            # --- Download results ---
            csv = results_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Download results as CSV",
                data=csv,
                file_name='anomaly_detection_results.csv',
                mime='text/csv',
            )

    except Exception as e:
        st.error(f"Error processing file: {e}")
