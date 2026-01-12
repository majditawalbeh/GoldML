import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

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
df = df.dropna(subset=["Close"])

# =========================
# Plot 1: Close price over time
# =========================
plt.figure(figsize=(10, 5))
plt.plot(df["Date"], df["Close"])
plt.title("Gold Close Price Over Time")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.tight_layout()
plt.show()

# =========================
# Plot 2: Daily percentage change
# =========================
df["Daily_Change"] = df["Close"].pct_change() * 100

plt.figure(figsize=(10, 5))
plt.plot(df["Date"], df["Daily_Change"])
plt.axhline(0)
plt.title("Daily Percentage Change of Gold Price")
plt.xlabel("Date")
plt.ylabel("Daily Change (%)")
plt.tight_layout()
plt.show()

# =========================
# Plot 3: Monthly average close price
# =========================
df_monthly = df.set_index("Date")["Close"].resample("ME").mean()

plt.figure(figsize=(10, 5))
plt.plot(df_monthly.index, df_monthly)
plt.title("Monthly Average Close Price of Gold")
plt.xlabel("Date")
plt.ylabel("Average Close Price")
plt.tight_layout()
plt.show()
