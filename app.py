# app.py

import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st
import joblib

from tensorflow.keras.models import load_model

# -----------------------------
# Load model and scaler
# -----------------------------
model = load_model("stock_model.keras")
scaler = joblib.load("scaler.pkl")

st.title("📈 Stock Price Predictor")

stock = st.text_input("Enter stock symbol", "GOOG")
start = "2012-01-01"
end = "2022-12-31"

# -----------------------------
# Download data
# -----------------------------
data = yf.download(stock, start=start, end=end)

st.subheader("Stock Data (2012–2022)")
st.write(data.tail())

# -----------------------------
# Prepare test data
# -----------------------------
close_prices = data[["Close"]]

train_size = int(len(close_prices) * 0.80)
data_train = close_prices.iloc[:train_size]
data_test = close_prices.iloc[train_size:]

last_100_days = data_train.tail(100)
final_data = pd.concat([last_100_days, data_test])

scaled_data = scaler.transform(final_data)

x_test = []
for i in range(100, len(scaled_data)):
    x_test.append(scaled_data[i-100:i])

x_test = np.array(x_test)

# -----------------------------
# Prediction
# -----------------------------
predictions = model.predict(x_test)

# Inverse scaling
scale_factor = 1 / scaler.scale_[0]
predictions = predictions * scale_factor
actual_prices = data_test.values

# -----------------------------
# Plot
# -----------------------------
st.subheader("Prediction vs Actual")

chart_data = pd.DataFrame({
    "Actual Price": actual_prices.flatten(),
    "Predicted Price": predictions.flatten()
})

st.line_chart(chart_data)
