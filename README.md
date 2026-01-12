# Gold Price Prediction Using Machine Learning

## Project Overview
This project analyzes historical gold price data and applies a simple machine learning model to predict the next trading day's closing price. The project covers the full workflow including data collection, data visualization, model building, model improvement, and evaluation.

---

## Data Source
- Source: Yahoo Finance
- Instrument: GLD (Gold ETF)
- Data Type: Daily historical prices
- Columns: Date, Open, High, Low, Close, Volume

---

## Project Structure

```

GoldML/
├── data/
│   └── gold.csv
├── scripts/
│   ├── update_data.py
│   ├── visualize_data.py
│   └── predict_price.py
├── README.md
└── requirements.txt

```

---

## Scripts Description

### update_data.py
This script updates the local gold price dataset by fetching new trading data from Yahoo Finance. It adds only new trading days, avoids duplicates, and correctly handles weekends and market holidays. Logging is used to track the update process.

### visualize_data.py
This script provides visual analysis of gold price data. It plots the gold closing price over time, daily percentage price changes to analyze volatility, and monthly average closing prices to highlight long-term trends.

### predict_price.py
This script builds a Linear Regression model to predict the next trading day's closing price. The model is improved by adding a lag feature based on the previous day's closing price. Model performance is evaluated using Mean Absolute Error (MAE).

---

## Model Evaluation
- A baseline model using time only produced high error.
- Adding a lag feature significantly improved accuracy.
- The final model achieved a low MAE relative to gold prices.
- ⚠️ This project is for educational purposes only and should not be used for real financial trading decisions.

---

## How to Run the Project

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Update the dataset:
```bash
python scripts/update_data.py
```
3. Visualize the data:
```bash
python scripts/visualize_data.py
```
4. Run the prediction model:
```bash
python scripts/predict_price.py
```
---

## Requirements
- Python 3.10+
- pandas
- numpy
- matplotlib
- scikit-learn
- yfinance

---

## Future Improvements :

- Use advanced models such as Random Forest or LSTM.
- Include additional features like technical indicators.
- Add train-test split based on time series validation.
- Automate daily updates using task scheduling.

---
---

## Author

- - Student Name: Majdi Abdallah Hussain Tawalbeh 
- - " 202410569 "

- - Instructor: DR. Ahmad Abu Shariah

- - University: Ajloun National University
---