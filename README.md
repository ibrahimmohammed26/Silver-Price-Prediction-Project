# Silver Price Volatility Prediction Project

## Project Overview

This project predicts silver price volatility using a Random Forest Regressor machine learning model. The model analyzes historical silver price data to forecast 30-day volatility patterns.

**Developed in:** Visual Studio Code

---

## Key Features

- Downloads and processes historical silver price data
- Engineers features including moving averages (MA_50, MA_200) and daily returns
- Trains a Random Forest model with 100 decision trees
- Achieves 94 percent accuracy (R-squared = 0.94) in predicting volatility
- Generates 30-day volatility forecasts with visualizations

---

## Model Performance

| Metric | Score |
|--------|-------|
| Out-of-Bag Score | 0.9653 (96.5%) |
| R-squared (R²) | 0.9416 (94.2%) |
| Mean Squared Error | 7.97 |

---

## Technologies Used

| Library | Purpose |
|---------|---------|
| pandas | Data manipulation |
| numpy | Numerical operations |
| matplotlib / seaborn | Data visualization |
| scikit-learn | Random Forest, train-test split, metrics |
| xgboost | Alternative model (available but not primary) |

---

## Data Source

- File: silver_prices_historical.csv (loaded from Downloads folder)
- Features used: Open, High, Low, Close, Volume, MA_50, MA_200, Daily_Return, Year, Month
- Target variable: Volatility_30d (30-day rolling volatility)

---

## How to Run

1. Open project in Visual Studio Code
2. Ensure CSV file is in your Downloads folder
3. Install dependencies:
   ```
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost
   ```
4. Run the script:
   ```
   python main.py
   ```

---

## Outputs

- Console output showing model performance metrics
- Historical volatility plot
- 30-day volatility forecast chart
- Forecast summary (range and average)

---

## Key Functions

| Function | Description |
|----------|-------------|
| dataset.set_index("Date") | Converts Date to time series index |
| rolling(window=20).mean() | Creates smoothed trend line |
| train_test_split() | Splits data 80/20 for training/testing |
| RandomForestRegressor() | Trains ensemble model with 100 trees |
| r2_score() / mean_squared_error() | Evaluates model accuracy |

---

## Visualizations Generated

1. Daily volatility over time - Line plot of 10-year volatility
2. Rolling mean trend - 20-day smoothed volatility
3. Histogram distribution - Shows column distributions
4. Historical vs Forecast plot - 60 days historical + 30 days forecast

---

## Notes

- The forecast section currently uses pattern repetition with random noise
- Model performance is excellent (R-squared greater than 0.94)
- All NaN values are handled via dropna() before training

---

## Author

Developed in Visual Studio Code
Silver Price Prediction Project - Machine Learning for Financial Volatility Forecasting

---

## Future Improvements

- Integrate live data API (yfinance)
- Use the trained model for actual predictions (not just pattern repetition)
- Add LSTM deep learning model for comparison
- Deploy as a web dashboard
