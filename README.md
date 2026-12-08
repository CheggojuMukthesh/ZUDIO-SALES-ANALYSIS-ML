# ML-Driven Insights of Zudio Sales and Store Management for Business Growth

## Overview
This is an AI-assisted reconstruction of the academic project described in
**B6 - Zudio Sales.pdf**, Chapters 8–9. It demonstrates retail sales-profit
prediction using Linear Regression and Ridge Regression.

**Data and provenance:** The original source files and dataset were unavailable.
The included CSV files are newly generated fictional retail records, not actual
Zudio data. This implementation is not the original submitted code. The metrics
produced here apply only to the synthetic demonstration, not the original report.

## Workflow
1. Read retail transaction data and check missing values and duplicates.
2. Visualize categories, security features and numeric correlations.
3. Prepare category, store type, security features, price and quantity.
4. Derive revenue (price × quantity).
5. Split data into 80% training and 20% testing (random state 42).
6. Train Linear Regression and Ridge Regression.
7. Compare MAE, MSE, RMSE and R² on held-out data.
8. Predict profit for separate sample transactions.

Unlike the report's independent label encoding, this version uses a fitted
one-hot encoding pipeline for consistent handling of categorical variables.
The synthetic dataset uses a reduced set of report features and contains no
personal information. Revenue is an additional derived feature.

## Run locally
With Python installed, open a terminal in the project folder:
```bash
pip install -r requirements.txt
python generate_data.py
python train.py
```

The generated CSV files are already included, so the data generation step
is optional. Results are saved to `outputs/`, including model comparison,
predictions and charts.

## Files
- `generate_data.py`: creates reproducible synthetic sample data.
- `train.py`: preprocessing, visualization, training and evaluation.
- `data/`: synthetic training and prediction CSV files.
- `requirements.txt`: Python dependencies.

## Limitations
This educational demonstration does not establish real-world performance or
business findings about Zudio. Reproducing the academic results requires the
original dataset and confirmation of its preprocessing and evaluation.
