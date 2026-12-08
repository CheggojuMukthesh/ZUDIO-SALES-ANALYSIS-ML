"""Generate fictional retail transactions for this demonstration."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

def generate(n, seed):
    rng = np.random.default_rng(seed)
    category = rng.choice(["Men", "Women", "Kids", "Accessories"], n)
    price = rng.integers(199, 1500, n)
    quantity = rng.integers(1, 8, n)
    store = rng.choice(["Outlet", "Flagship", "Express"], n)
    security = rng.choice(["CCTV", "RFID", "Both"], n)
    margin = pd.Series(category).map({"Men": .23, "Women": .28, "Kids": .21, "Accessories": .32}).to_numpy()
    profit = price * quantity * margin + rng.normal(0, 35, n)
    return pd.DataFrame({"Category": category, "Store Type": store,
                         "Security Features": security, "Price": price,
                         "Quantity": quantity, "Sales Profit": profit.round(2)})

if __name__ == "__main__":
    (ROOT / "data").mkdir(exist_ok=True)
    generate(500, 42).to_csv(ROOT / "data/synthetic_sales.csv", index=False)
    generate(10, 99).drop(columns="Sales Profit").to_csv(ROOT / "data/synthetic_test.csv", index=False)
