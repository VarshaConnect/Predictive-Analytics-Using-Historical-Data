
import pandas as pd
import matplotlib.pyplot as plt

# Load the historical sales dataset
df = pd.read_csv("data/sales_data.csv")

# Convert Order Date into datetime format
df["Order Date"] = pd.to_datetime(
    df["Order Date"], format="%d-%m-%Y"
)

# Sort sales records by date
df = df.sort_values(by="Order Date")
df = df.reset_index(drop=True)

# Display dataset information
print("\nDATASET INFORMATION:")
print(df.info())

# Check for missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# MONTHLY SALES ANALYSIS
df["Month"] = df["Order Date"].dt.to_period("M")
monthly_sales = df.groupby("Month")["Revenue"].sum()

print("\nMONTHLY REVENUE:")
print(monthly_sales)

print("\nTOTAL YEARLY REVENUE:")
print(df["Revenue"].sum())

# Save monthly revenue graph
plt.figure(figsize=(12, 6))
plt.bar(monthly_sales.index.astype(str), monthly_sales.values)
plt.title("Monthly Sales Revenue - 2025")
plt.xlabel("Month")
plt.ylabel("Revenue (INR)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/monthly_revenue.png")
plt.close()

# WEEKLY SALES DATA PREPARATION
weekly_sales = (
    df.set_index("Order Date")["Revenue"]
    .resample("W")
    .sum()
)

# Save weekly sales data
weekly_sales.to_csv("outputs/weekly_sales.csv", header=["Revenue"])

print("\nWEEKLY REVENUE:")
print(weekly_sales)

print("\nWeekly sales data saved successfully!")