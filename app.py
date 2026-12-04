
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Sales Predictive Analytics",
    page_icon="📊",
    layout="wide"
)

# LOAD DATA
@st.cache_data
def load_data():
    sales = pd.read_csv("data/sales_data.csv")
    weekly = pd.read_csv("outputs/weekly_sales.csv")
    predictions = pd.read_csv("outputs/future_predictions.csv")

    sales["Order Date"] = pd.to_datetime(sales["Order Date"], dayfirst=True)
    weekly["Order Date"] = pd.to_datetime(weekly["Order Date"])
    predictions["Date"] = pd.to_datetime(predictions["Date"])

    return sales, weekly, predictions

sales, weekly, predictions = load_data()

# SIDEBAR
st.sidebar.title("Sales Analytics")
st.sidebar.write("Predictive Analytics Dashboard")

page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Sales Analysis", "Prediction & Model"]
)

# HEADER
st.title("Sales Predictive Analytics Dashboard")
st.caption("Historical Sales Analysis and Future Revenue Forecasting")

st.divider()

# OVERVIEW PAGE
if page == "Overview":

    st.subheader("Business Performance Overview")

    total_revenue = sales["Revenue"].sum()
    total_profit = sales["Profit"].sum()
    total_orders = sales["Order ID"].nunique()
    total_quantity = sales["Quantity"].sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Revenue", f"₹{total_revenue:,.0f}")
    col2.metric("Total Profit", f"₹{total_profit:,.0f}")
    col3.metric("Total Orders", f"{total_orders:,}")
    col4.metric("Units Sold", f"{total_quantity:,}")

    st.divider()

    monthly = (
        sales.groupby(sales["Order Date"].dt.to_period("M"))["Revenue"]
        .sum()
        .reset_index()
    )

    monthly["Month"] = monthly["Order Date"].astype(str)

    fig = px.bar(
        monthly,
        x="Month",
        y="Revenue",
        title="Monthly Revenue Performance",
        text_auto=".2s"
    )

    fig.update_layout(
        xaxis_title="Month",
        yaxis_title="Revenue (INR)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Historical Sales Data")
    st.dataframe(sales.head(10), use_container_width=True)

# SALES ANALYSIS PAGE
elif page == "Sales Analysis":

    st.subheader("Detailed Sales Analysis")

    col1, col2 = st.columns(2)

    with col1:
        category_sales = (
            sales.groupby("Category")["Revenue"]
            .sum()
            .reset_index()
        )

        fig_category = px.pie(
            category_sales,
            names="Category",
            values="Revenue",
            title="Revenue by Product Category"
        )

        st.plotly_chart(fig_category, use_container_width=True)

    with col2:
        region_sales = (
            sales.groupby("Region")["Revenue"]
            .sum()
            .reset_index()
        )

        fig_region = px.bar(
            region_sales,
            x="Region",
            y="Revenue",
            title="Revenue by Region",
            text_auto=".2s"
        )

        st.plotly_chart(fig_region, use_container_width=True)

    weekly_fig = px.line(
        weekly,
        x="Order Date",
        y="Revenue",
        markers=True,
        title="Weekly Historical Revenue"
    )

    st.plotly_chart(weekly_fig, use_container_width=True)

    st.subheader("Sales Dataset")
    st.dataframe(sales, use_container_width=True)

# PREDICTION PAGE
elif page == "Prediction & Model":

    st.subheader("Predictive Analytics")

    # PREPARE MODEL DATA
    X = pd.DataFrame({
        "Week_Number": np.arange(len(weekly))
    })

    y = weekly["Revenue"]

    split_point = int(len(weekly) * 0.8)

    X_train = X.iloc[:split_point]
    X_test = X.iloc[split_point:]

    y_train = y.iloc[:split_point]
    y_test = y.iloc[split_point:]

    # LINEAR REGRESSION
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)

    lr_predictions = lr_model.predict(X_test)

    lr_mae = mean_absolute_error(y_test, lr_predictions)
    lr_rmse = np.sqrt(mean_squared_error(y_test, lr_predictions))

    # MOVING AVERAGE
    history = list(y_train.astype(float))
    ma_predictions = []

    for actual in y_test:
        prediction = np.mean(history[-4:])
        ma_predictions.append(prediction)
        history.append(float(actual))

    ma_predictions = np.array(ma_predictions)

    ma_mae = mean_absolute_error(y_test, ma_predictions)
    ma_rmse = np.sqrt(mean_squared_error(y_test, ma_predictions))

    if lr_mae <= ma_mae:
        best_model = "Linear Regression"
    else:
        best_model = "Moving Average"

    # DISPLAY METRICS
    col1, col2, col3 = st.columns(3)

    col1.metric("Linear Regression MAE", f"₹{lr_mae:,.0f}")
    col2.metric("Moving Average MAE", f"₹{ma_mae:,.0f}")
    col3.metric("Best Model", best_model)

    st.divider()

    st.subheader("Model Performance Comparison")

    comparison = pd.DataFrame({
        "Actual Revenue": y_test.values,
        "Linear Regression": lr_predictions,
        "Moving Average": ma_predictions
    })

    comparison["Week"] = np.arange(1, len(comparison) + 1)

    fig_comparison = go.Figure()

    fig_comparison.add_trace(go.Scatter(
        x=comparison["Week"],
        y=comparison["Actual Revenue"],
        mode="lines+markers",
        name="Actual Revenue"
    ))

    fig_comparison.add_trace(go.Scatter(
        x=comparison["Week"],
        y=comparison["Linear Regression"],
        mode="lines+markers",
        name="Linear Regression"
    ))

    fig_comparison.add_trace(go.Scatter(
        x=comparison["Week"],
        y=comparison["Moving Average"],
        mode="lines+markers",
        name="Moving Average"
    ))

    fig_comparison.update_layout(
        title="Actual vs Predicted Revenue",
        xaxis_title="Test Week",
        yaxis_title="Revenue (INR)"
    )

    st.plotly_chart(fig_comparison, use_container_width=True)

    st.write("**RMSE Comparison**")

    rmse_data = pd.DataFrame({
        "Model": ["Linear Regression", "Moving Average"],
        "RMSE": [lr_rmse, ma_rmse]
    })

    fig_rmse = px.bar(
        rmse_data,
        x="Model",
        y="RMSE",
        title="Root Mean Squared Error Comparison",
        text_auto=".2s"
    )

    st.plotly_chart(fig_rmse, use_container_width=True)

    st.divider()

    st.subheader("Future Sales Predictions")

    st.write(f"Selected forecasting model: **{best_model}**")

    st.dataframe(predictions, use_container_width=True)

    fig_forecast = go.Figure()

    fig_forecast.add_trace(go.Scatter(
        x=weekly["Order Date"],
        y=weekly["Revenue"],
        mode="lines+markers",
        name="Historical Revenue"
    ))

    fig_forecast.add_trace(go.Scatter(
        x=predictions["Date"],
        y=predictions["Predicted Revenue"],
        mode="lines+markers",
        line=dict(dash="dash"),
        name="Future Predictions"
    ))

    fig_forecast.update_layout(
        title="Historical and Future Revenue Forecast",
        xaxis_title="Date",
        yaxis_title="Revenue (INR)"
    )

    st.plotly_chart(fig_forecast, use_container_width=True)

    st.info(
        "Forecasts are based on one year of historical data. "
        "They are experimental estimates and should not be treated "
        "as guaranteed future revenue."
    )

st.sidebar.divider()
st.sidebar.caption("Predictive Analytics Internship Project")