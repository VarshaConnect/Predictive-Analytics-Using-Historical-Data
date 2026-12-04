
# Predictive Analytics Using Historical Data

## Project Overview
This project analyzes historical sales data and uses machine learning techniques to predict future sales revenue.

It compares two forecasting models:
- Linear Regression
- Moving Average

An interactive Streamlit dashboard is developed to display sales analysis, model performance, and future revenue predictions.

## Objectives
- Analyze historical sales data.
- Identify monthly and weekly revenue trends.
- Prepare and preprocess the dataset.
- Train and compare predictive models.
- Evaluate model performance using MAE and RMSE.
- Predict sales revenue for the next four weeks.
- Visualize results using an interactive dashboard.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Plotly
- Streamlit

## Project Structure
```text
Predictive_Analytics/
|
|-- data/
|   |-- sales_data.csv
|
|-- outputs/
|   |-- monthly_revenue.png
|   |-- weekly_sales.csv
|   |-- future_predictions.csv
|   |-- sales_prediction.png
|   |-- model_comparison.png
|
|-- data_analysis.py
|-- model.py
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
```

## Methodology
1. Load and examine the historical sales dataset.
2. Check for missing values and prepare the date column.
3. Analyze monthly and weekly sales revenue.
4. Train Linear Regression and Moving Average models.
5. Evaluate both models using MAE and RMSE.
6. Select the model with the lower MAE.
7. Predict revenue for the next four weeks.
8. Display the results in a Streamlit dashboard.

## Dashboard Features
- Business performance overview
- Monthly revenue analysis
- Revenue by product category
- Revenue by region
- Weekly historical sales trends
- Predictive model comparison
- Future sales revenue predictions

## How to Run the Project

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run Data Analysis
```bash
python data_analysis.py
```

### Step 3: Train the Predictive Models
```bash
python model.py
```

### Step 4: Launch the Dashboard
```bash
python -m streamlit run app.py
```

## Model Evaluation
The models are evaluated using:

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted values.
- **RMSE (Root Mean Squared Error):** Measures prediction errors while giving greater importance to larger errors.

The model with the lower MAE is selected for future forecasting.

## Limitations
- The project uses one year of historical sales data.
- Only two basic forecasting models are compared.
- Predictions are experimental estimates and are not guaranteed future revenue.
- More historical data and advanced forecasting techniques could improve future predictions.

## Conclusion
This project demonstrates how historical sales data can be analyzed and used for predictive analytics. It combines data preprocessing, machine learning, model evaluation, data visualization, and an interactive dashboard to understand sales trends and estimate future revenue.

---

**Organization:** Thiranex EduTech LLP  
**Internship Task:** Predictive Analytics Using Historical Data