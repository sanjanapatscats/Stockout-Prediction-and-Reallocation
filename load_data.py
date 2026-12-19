"""
Target y = hours out of stock between 6:00 and 22:00 (hours 6, 7, ..., 21), so y runs 0..16.
This is the same window as the dataset's own column stock_hour6_22_cnt, and the script checks that.
"""
import os
import numpy as np
import pandas as pd

CITIES = [5, 14]            # 5 = training city (median size), 14 = second city used as a test set
OPEN_HR, CLOSE_HR = 6, 22   # hours 6..21 -> 16 hours, so y is 0..16
OUT_DIR = "data"

HF_PATH = "hf://datasets/Dingdong-Inc/FreshRetailNet-50K/"
SPLITS = {"train": "data/train.parquet", "eval": "data/eval.parquet"}


def load_city(city_id):
    """Read train and eval straight from HuggingFace, keeping only rows for one city."""
    parts = []
    for split, file in SPLITS.items():
        part = pd.read_parquet(HF_PATH + file, filters=[("city_id", "==", city_id)])
        part["split"] = split
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    df["dt"] = pd.to_datetime(df["dt"])
    return df


def add_target(df):
    """
    y        = number of hours out of stock between 6:00 and 22:00 (hours_stock_status: 1 = out of stock)
    lam_day  = average sales per hour during the hours it WAS in stock (used later for lost units)
    """
    status = np.stack(df["hours_stock_status"].values)[:, OPEN_HR:CLOSE_HR]
    sales = np.stack(df["hours_sale"].values)[:, OPEN_HR:CLOSE_HR]
    instock = status == 0
    df["y"] = status.sum(axis=1)
    n_in = instock.sum(axis=1)
    df["lam_day"] = np.where(n_in > 0, (sales * instock).sum(axis=1) / np.maximum(n_in, 1), np.nan)
    return df.drop(columns=["hours_sale", "hours_stock_status"])


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    for city in CITIES:
        df = add_target(load_city(city))
        path = f"{OUT_DIR}/city_{city}.parquet"
        df.to_parquet(path, index=False)

        print(f"\n=== city {city} -> {path}")
        print("rows:", len(df), "| stores:", df["store_id"].nunique(), "| products:", df["product_id"].nunique())
        print("dates:", df["dt"].min().date(), "to", df["dt"].max().date())
        print("y matches stock_hour6_22_cnt:", f"{(df['y'] == df['stock_hour6_22_cnt']).mean():.1%} of rows")
        print("y mean:", round(df["y"].mean(), 2), "| variance:", round(df["y"].var(), 2))
        share = df["y"].value_counts(normalize=True).sort_index()
        print("share of days with 0 hours:", round(share.get(0, 0), 3))
        print("share at 14 / 15 / 16 hours:", [round(share.get(k, 0), 3) for k in (14, 15, 16)],
              "<- the full-day spike should be at 16")
