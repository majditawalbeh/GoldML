import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# =========================
# Paths
# =========================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "gold.csv"

# =========================
# Load data
# =========================
df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")

# Remove missing Close
df = df.dropna(subset=["Close"])

# =========================
# Feature Engineering
# =========================
# Lag feature: yesterday's close
df["Close_lag1"] = df["Close"].shift(1)

# Remove first row (no lag available)
df = df.dropna(subset=["Close_lag1"])

# =========================
# Prepare features
# =========================
X = df[["Close_lag1"]]
y = df["Close"]

# =========================
# Train / Test Split
# =========================
split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
y_train = y.iloc[:split_index]

X_test = X.iloc[split_index:]
y_test = y.iloc[split_index:]

# =========================
# Train model
# =========================
model = LinearRegression()
model.fit(X_train, y_train)

# =========================
# Evaluate model
# =========================
y_pred_test = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred_test)

# =========================
# Predict next day
# =========================
last_close = df["Close"].iloc[-1]
next_day_df = pd.DataFrame({"Close_lag1": [last_close]})

predicted_price = model.predict(next_day_df)[0]

# =========================
# Output results
# =========================
last_date = df["Date"].max().date()

print("Last available date:", last_date)
print("Last known Close price:", round(last_close, 2))
print("Predicted Close price for next day:", round(predicted_price, 2))
print("Model evaluation (MAE):", round(mae, 2))
