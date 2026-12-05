"""
Download FreshRetailNet-50K, keep one city, build the target.
Output: data/city_<CITY_ID>.parquet (one row = one store x product x day)
Run:    python load_data.py
"""
import os
import numpy as np
import pandas as pd
 
CITY_ID = 5                 # city chosen by median size
OPEN_HR, CLOSE_HR = 8, 20   # we count stockout hours from 8:00 to 20:00 -> y is 0..12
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
    y        = number of hours out of stock between 8:00 and 20:00 (hours_stock_status: 1 = out of stock)
    lam_day  = average sales per hour during the hours it WAS in stock (used later for lost units)
    """
    status = np.stack(df["hours_stock_status"].values)[:, OPEN_HR:CLOSE_HR]
    sales = np.stack(df["hours_sale"].values)[:, OPEN_HR:CLOSE_HR]
    instock = status == 0
    df["y"] = status.sum(axis=1)
    n_in = instock.sum(axis=1)
    df["lam_day"] = np.where(n_in > 0, (sales * instock).sum(axis=1) / np.maximum(n_in, 1), np.nan)
    # the hourly lists are big and we no longer need them
    return df.drop(columns=["hours_sale", "hours_stock_status"])
 
 
if __name__ == "__main__":
    df = load_city(CITY_ID)
    df = add_target(df)
 
    os.makedirs(OUT_DIR, exist_ok=True)
    path = f"{OUT_DIR}/city_{CITY_ID}.parquet"
    df.to_parquet(path, index=False)
 
    # quick checks
    print("saved:", path)
    print("rows:", len(df), "| stores:", df["store_id"].nunique(), "| products:", df["product_id"].nunique())
    print("dates:", df["dt"].min().date(), "to", df["dt"].max().date())
    print(df["split"].value_counts().to_string())
    print("y (stockout hours) mean:", round(df["y"].mean(), 2), "| variance:", round(df["y"].var(), 2))
    print("share of days with 0 stockout hours:", round((df["y"] == 0).mean(), 3))
 