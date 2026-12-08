"""Reconstructed sales-profit regression workflow based on the project report."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
CAT = ["Category", "Store Type", "Security Features"]
NUM = ["Price", "Quantity", "Revenue"]

def features(df):
    df = df.copy()
    df["Revenue"] = df["Price"] * df["Quantity"]
    return df[CAT + NUM]

def main():
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "data/synthetic_sales.csv").drop_duplicates()
    print(df.head())
    print("Missing values:\n", df.isna().sum())
    df = df.dropna(subset=["Sales Profit"])
    df["Category"].value_counts().plot.bar(title="Synthetic sales by category")
    plt.tight_layout()
    plt.savefig(out / "categories.png")
    plt.close()
    df["Security Features"].value_counts().plot.bar(title="Synthetic security features")
    plt.tight_layout()
    plt.savefig(out / "security.png")
    plt.close()
    corr = df[["Price", "Quantity", "Sales Profit"]].corr()
    fig, ax = plt.subplots()
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(3), corr.columns, rotation=30)
    ax.set_yticks(range(3), corr.columns)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center")
    fig.colorbar(image)
    fig.tight_layout()
    fig.savefig(out / "correlation.png")
    plt.close(fig)
    X_train, X_test, y_train, y_test = train_test_split(
        features(df), df["Sales Profit"], test_size=0.2, random_state=42)
    results = []
    for name, estimator in [("Linear Regression", LinearRegression()),
                            ("Ridge Regression", Ridge(alpha=1.0))]:
        preprocessing = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),
            ("category", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                        OneHotEncoder(handle_unknown="ignore", drop="first")), CAT)
        ])
        model = make_pipeline(preprocessing, estimator)
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        mse = mean_squared_error(y_test, predicted)
        results.append({"Model": name, "MAE": mean_absolute_error(y_test, predicted),
                        "MSE": mse, "RMSE": np.sqrt(mse), "R2": r2_score(y_test, predicted)})
        plt.scatter(y_test, predicted, alpha=.6)
        lo, hi = min(y_test.min(), predicted.min()), max(y_test.max(), predicted.max())
        plt.plot([lo, hi], [lo, hi], "r--")
        plt.xlabel("Actual profit (synthetic)")
        plt.ylabel("Predicted profit")
        plt.title(name)
        plt.tight_layout()
        plt.savefig(out / (name.lower().replace(" ", "_") + ".png"))
        plt.close()
        if name == "Linear Regression":
            unseen = pd.read_csv(ROOT / "data/synthetic_test.csv")
            unseen["Predict"] = model.predict(features(unseen)).round(2)
            unseen.to_csv(out / "predictions.csv", index=False)
    metrics = pd.DataFrame(results)
    metrics.to_csv(out / "metrics.csv", index=False)
    print(metrics.to_string(index=False))

if __name__ == "__main__":
    main()
