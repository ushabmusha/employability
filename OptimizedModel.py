import pandas as pd
import pickle
from openpyxl import Workbook, load_workbook
from openpyxl.chart import LineChart, Reference

# Load optimized model
with open("trained_models.pkl", "rb") as f:
    trained_models = pickle.load(f)

# Use the tuned Gradient Boosting model
model = trained_models["GradientBoosting_Tuned"]

# Load test data
X_test = pd.read_csv("X_test.csv")
y_test = pd.read_csv("y_test.csv").squeeze()

# Predictions
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# Save predictions into a DataFrame
pred_df = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred,
    "Probability": y_pred_proba
})

# Save to Excel
excel_filename = "FinalPredictionChart.xlsx"
pred_df.to_excel(excel_filename, index=False, sheet_name="Predictions")

# Open Excel to add chart
wb = load_workbook(excel_filename)
ws = wb["Predictions"]

# Create line chart (Actual vs Predicted)
chart = LineChart()
chart.title = "Actual vs Predicted"
chart.y_axis.title = "Value"
chart.x_axis.title = "Index"

# Select data for chart (Actual & Predicted columns)
data = Reference(ws, min_col=1, max_col=2, min_row=1, max_row=len(pred_df)+1)
chart.add_data(data, titles_from_data=True)

# Add chart to sheet
ws.add_chart(chart, "E5")  # Place chart at cell E5

# Save Excel with chart
wb.save(excel_filename)

print(f"✅ Final predictions and chart saved in {excel_filename}")
