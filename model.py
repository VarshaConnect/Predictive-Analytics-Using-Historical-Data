
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# LOAD WEEKLY SALES DATA
df = pd.read_csv("outputs/weekly_sales.csv")

df["Order Date"] = pd.to_datetime(df["Order Date"])
df = df.sort_values("Order Date").reset_index(drop=True)

# PREPARE DATA
df["Week_Number"] = np.arange(len(df))

X = df[["Week_Number"]]
y = df["Revenue"]

# SPLIT DATA CHRONOLOGICALLY
split_point = int(len(df) * 0.8)

X_train = X.iloc[:split_point]
X_test = X.iloc[split_point:]

y_train = y.iloc[:split_point]
y_test = y.iloc[split_point:]

# MODEL 1: LINEAR REGRESSION
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)

# MODEL 2: MOVING AVERAGE
ma_predictions = []
history = list(y_train.astype(float))

for actual in y_test:
    prediction = np.mean(history[-4:])
    ma_predictions.append(prediction)
    history.append(float(actual))

ma_predictions = np.array(ma_predictions)

# EVALUATE BOTH MODELS
lr_mae = mean_absolute_error(y_test, lr_predictions)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_predictions))

ma_mae = mean_absolute_error(y_test, ma_predictions)
ma_rmse = np.sqrt(mean_squared_error(y_test, ma_predictions))

print("\nMODEL COMPARISON")
print("----------------------")

print("\nLinear Regression:")
print("MAE:", round(lr_mae, 2))
print("RMSE:", round(lr_rmse, 2))

print("\nMoving Average:")
print("MAE:", round(ma_mae, 2))
print("RMSE:", round(ma_rmse, 2))

# SELECT MODEL WITH LOWER MAE
if lr_mae <= ma_mae:
    best_model = "Linear Regression"
else:
    best_model = "Moving Average"

print("\nBEST MODEL:", best_model)

# PREDICT THE NEXT FOUR WEEKS
future_dates = pd.date_range(
    start=df["Order Date"].iloc[-1] + pd.Timedelta(days=7),
    periods=4,
    freq="W-SUN"
)

if best_model == "Linear Regression":

    final_model = LinearRegression()
    final_model.fit(X, y)

    future_weeks = np.arange(len(df), len(df) + 4)
    future_X = pd.DataFrame({"Week_Number": future_weeks})

    future_predictions = final_model.predict(future_X)

else:

    history = list(y.astype(float))
    future_predictions = []

    for _ in range(4):
        prediction = np.mean(history[-4:])
        future_predictions.append(prediction)
        history.append(prediction)

    future_predictions = np.array(future_predictions)

# DISPLAY FUTURE PREDICTIONS
print("\nFUTURE SALES PREDICTIONS")
print("----------------------")

for i, prediction in enumerate(future_predictions, start=1):
    print(f"Week {i}: Rs. {prediction:,.2f}")

# SAVE FUTURE PREDICTIONS
forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Predicted Revenue": future_predictions
})

forecast_df.to_csv(
    "outputs/future_predictions.csv",
    index=False
)

# MODEL COMPARISON GRAPH
plt.figure(figsize=(12, 6))

plt.plot(
    df["Order Date"].iloc[split_point:],
    y_test.values,
    marker="o",
    label="Actual Revenue"
)

plt.plot(
    df["Order Date"].iloc[split_point:],
    lr_predictions,
    marker="o",
    label="Linear Regression"
)

plt.plot(
    df["Order Date"].iloc[split_point:],
    ma_predictions,
    marker="o",
    label="Moving Average"
)

plt.title("Actual vs Predicted Weekly Revenue")
plt.xlabel("Date")
plt.ylabel("Revenue (INR)")
plt.legend()
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()

plt.savefig("outputs/model_comparison.png")
plt.close()

# FUTURE PREDICTION GRAPH
plt.figure(figsize=(12, 6))

plt.plot(
    df["Order Date"],
    y,
    marker="o",
    label="Historical Revenue"
)

plt.plot(
    future_dates,
    future_predictions,
    marker="o",
    linestyle="--",
    label=f"Future Predictions ({best_model})"
)

plt.title("Historical and Predicted Sales Revenue")
plt.xlabel("Date")
plt.ylabel("Revenue (INR)")
plt.legend()
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()

plt.savefig("outputs/sales_prediction.png")
plt.close()

print("\nModel comparison graph saved successfully!")
print("Future prediction graph saved successfully!")
print("Future predictions saved successfully!")