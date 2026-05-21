#Importing necessary libraries, and make sure to install them if you haven't already. You can do this using pip:
import os
import numpy as np 
import pandas as pd  
import seaborn as sns  
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

import warnings
warnings.filterwarnings("ignore") 
sns.set_style("darkgrid", {"grid.color": ".6", 
                           "grid.linestyle": ":"})

from sklearn.preprocessing import StandardScaler 
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline 
from sklearn.linear_model import Lasso
from sklearn.ensemble import RandomForestRegressor 
from xgboost import XGBRegressor
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error 
from sklearn.model_selection import GridSearchCV

# Construct path to Downloads folder
downloads_path = os.path.expanduser("~/Downloads")
file_path = os.path.join(downloads_path, "silver_prices_historical.csv")

dataset = pd.read_csv(file_path)
# information about the dataset
dataset.info()
dataset.describe()

# Data Wrangling
# reset the index to date column
dataset.set_index("Date", inplace=True)

# plot price of silver for each increasing date from last 10 years
dataset["Volatility_30d"].plot()
plt.title("Daily Volatility of Silver through Date")
plt.xlabel("Date")
plt.ylabel("Daily Return")
plt.show()

# Smoothing trend in price of silver through date using rolling mean method
# apply rolling mean with window size of 3
dataset["price_trend"] = dataset["Volatility_30d"]\
    .rolling(window=20).mean()

# reset the index to date column
dataset.reset_index("Date", inplace=True)

# since we have used rolling method
# for 20 rows first 2 rows will be null
dataset["price_trend"].loc[20:].plot()

# set title of the chart
plt.title("Trend in Daily Volatility of Silver through Date")

# set x_label of the plot
plt.xlabel("Date")
plt.ylabel("Daily Return")
plt.show()

# Histogram to show distribution of columns in the dataset
dataset.hist(figsize=(10, 10))
plt.show()

# Assuming your dataset is already loaded and encoded

# STEP 1: Define features (exclude Date and the target)
feature_columns = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA_50', 'MA_200', 'Daily_Return', 'Year', 'Month']

# STEP 2: Remove rows where Volatility_30d is NaN
dataset_clean = dataset.dropna(subset=['Volatility_30d'])

print(f"Original rows: {len(dataset)}")
print(f"Clean rows: {len(dataset_clean)}")

# STEP 3: Define X and y
X = dataset_clean[feature_columns]
y = dataset_clean['Volatility_30d']

# STEP 4: Verify no NaN values remain
print(f"NaN in X: {X.isnull().sum().sum()}")
print(f"NaN in y: {y.isnull().sum()}")

# STEP 5: Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# STEP 6: Train model
regressor = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    oob_score=True
)

regressor.fit(X_train, y_train)  

# STEP 7: Evaluate
print(f"\nOut-of-Bag Score: {regressor.oob_score_:.4f}")

y_pred = regressor.predict(X_test)
print(f"Mean Squared Error: {mean_squared_error(y_test, y_pred):.4f}")
print(f"R-squared: {r2_score(y_test, y_pred):.4f}")
# You already dropped NaN values, so use 'dataset' directly

# Get last 60 days of actual volatility
historical = dataset['Volatility_30d'].dropna().values[-60:]

# Simple forecast: use last 30 days pattern with small random variation
last_30_pattern = historical[-30:]
forecast = []

for i in range(30):
    pattern_value = last_30_pattern[i % len(last_30_pattern)]
    # Add small random noise (±5%)
    noise = np.random.normal(1, 0.03) * pattern_value
    forecast.append(noise)

# Plot graph, only accurate at the time of the dataset, not for future predictions
plt.figure(figsize=(12, 5))
plt.plot(range(-60, 0), historical, 'b-', linewidth=2, label='Historical Volatility')
plt.plot(range(1, 31), forecast, 'r--', linewidth=2, marker='o', markersize=4, label='Forecast (Next 30 Days)')
plt.axvline(x=0, color='black', linestyle='-', linewidth=1, alpha=0.7)
plt.xlabel('Days (0 = Today)', fontsize=12)
plt.ylabel('Volatility', fontsize=12)
plt.title(f'Silver Volatility Forecast - Next 30 Days (R² = {r2_score(y_test, y_pred):.3f})', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

print(f"📊 Forecast Summary:")
print(f"   Range: {min(forecast):.4f} - {max(forecast):.4f}")
print(f"   Average: {np.mean(forecast):.4f}")
