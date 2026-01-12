from __future__ import annotations

import logging
from pathlib import Path
from datetime import timedelta

import pandas as pd

try:
    import yfinance as yf
except ImportError as e:
    raise SystemExit(
        "Missing package: yfinance\n"
        "Install it from PyCharm Terminal:\n"
        "  pip install yfinance\n"
    ) from e


# =========================
# Paths (relative to project)
# =========================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "gold.csv"
LOG_PATH = PROJECT_ROOT / "logs" / "update.log"


# =========================
# Logging
# =========================
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)


# =========================
# Helpers
# =========================
def _flatten_columns(cols) -> list[str]:
    """Flatten MultiIndex columns returned by yfinance."""
    flat = []
    for c in cols:
        if isinstance(c, tuple):
            parts = [str(x) for x in c if x not in (None, "", " ")]
            flat.append("_".join(parts) if parts else "col")
        else:
            flat.append(str(c))
    return flat


def _normalize_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Convert numeric-like strings to floats safely."""
    for c in cols:
        if c in df.columns:
            df[c] = (
                df[c]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.replace("%", "", regex=False)
            )
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_existing(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path)

    if "Date" not in df.columns:
        raise ValueError("CSV must contain a 'Date' column")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).copy()
    df["Date"] = df["Date"].dt.normalize()

    df = _normalize_numeric(
        df, ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Chg%"]
    )

    df = (
        df.sort_values("Date")
        .drop_duplicates(subset=["Date"], keep="last")
        .reset_index(drop=True)
    )
    return df


def fetch_new_data(ticker: str, start_date: pd.Timestamp) -> pd.DataFrame:
    """
    Fetch daily OHLCV from Yahoo Finance from start_date onward.
    Stable implementation (no threading).
    """
    logging.info(f"Fetching new data for {ticker} starting from {start_date.date()} ...")

    data = yf.download(
        ticker,
        start=start_date.date(),
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,  # stability on Windows
    )

    if data is None or data.empty:
        logging.info("Yahoo Finance did not return any data.")
        return pd.DataFrame()

    if data.index.name is None:
        data.index.name = "Date"

    data = data.reset_index()
    data.columns = _flatten_columns(data.columns)

    if "Date" not in data.columns:
        data = data.rename(columns={data.columns[0]: "Date"})

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce").dt.normalize()
    data = data.dropna(subset=["Date"]).copy()

    if data.empty:
        logging.info("Yahoo Finance data contains no valid trading dates.")
        return pd.DataFrame()

    latest_yahoo_date = data["Date"].max()
    logging.info(f"Latest date available from Yahoo Finance: {latest_yahoo_date.date()}")

    if latest_yahoo_date < start_date:
        logging.info("Yahoo Finance does not contain newer trading days.")
        return pd.DataFrame()

    if "Adj_Close" in data.columns and "Adj Close" not in data.columns:
        data = data.rename(columns={"Adj_Close": "Adj Close"})

    keep = [
        c for c in ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
        if c in data.columns
    ]
    data = data[keep]

    data = _normalize_numeric(
        data, ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    )

    data = (
        data.sort_values("Date")
        .drop_duplicates(subset=["Date"], keep="last")
        .reset_index(drop=True)
    )

    return data


def update_csv(existing: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    if new.empty:
        logging.info("No new rows fetched.")
        return existing

    all_cols = list(dict.fromkeys(existing.columns.tolist() + new.columns.tolist()))
    existing = existing.reindex(columns=all_cols)
    new = new.reindex(columns=all_cols)

    combined = pd.concat([existing, new], ignore_index=True)
    combined = (
        combined.sort_values("Date")
        .drop_duplicates(subset=["Date"], keep="last")
        .reset_index(drop=True)
    )

    if "Chg%" in combined.columns and "Close" in combined.columns:
        combined["Chg%"] = combined["Close"].pct_change() * 100

    return combined


def main() -> None:
    logging.info("=== Gold data update started ===")
    logging.info(f"Project root: {PROJECT_ROOT}")
    logging.info(f"Data file: {DATA_PATH}")

    df_old = load_existing(DATA_PATH)
    last_date = df_old["Date"].max()
    logging.info(f"Last date in local CSV: {last_date.date()}")

    start_fetch = (last_date + timedelta(days=1)).normalize()

    ticker = "GLD"  # ✅ Official Yahoo-supported Gold ETF

    df_new = fetch_new_data(ticker, start_fetch)
    df_updated = update_csv(df_old, df_new)

    df_out = df_updated.copy()
    df_out["Date"] = df_out["Date"].dt.strftime("%Y-%m-%d")
    df_out.to_csv(DATA_PATH, index=False)

    added = len(df_out) - len(df_old)
    logging.info(
        f"Saved updated CSV. Rows before: {len(df_old)} | after: {len(df_out)} | added: {added}"
    )
    logging.info(f"Log file: {LOG_PATH}")
    logging.info("=== Gold data update finished ===")


if __name__ == "__main__":
    main()
