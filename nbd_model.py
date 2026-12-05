"""
 Negative Binomial (NBD) model for daily stockout hours (8:00-20:00).
Input:  data/city_<CITY_ID>.parquet  (made by load_data.py)
Output: results/nbd_summary.txt, results/nbd_predictions_eval.csv
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm

CITY_ID = 5
MAX_HOURS = 12              # 8:00-20:00 window, so y can't be more than 12
OUT_DIR = "results"


# read the data
df = pd.read_parquet(f"data/city_{CITY_ID}.parquet")
df = df.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)


#build the covariates
# Everything must be known on the MORNING of the day we predict -> use yesterday's values.
g = df.groupby(["store_id", "product_id"])
df["y_lag1"] = g["y"].shift(1)                                    # stockout hours yesterday
df["y_lag7mean"] = g["y"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())  # avg of last 7 days
df["sales_lag1"] = g["sale_amount"].shift(1)                      # units sold yesterday (normalized)
df["discount_pct"] = 1 - df["discount"]                           # 0 = no discount, 0.2 = 20% off
df["dow"] = df["dt"].dt.day_of_week                               # 0 = Monday ... 6 = Sunday
df = df.dropna(subset=["y_lag1", "sales_lag1"])                   # first day of each store x product has no "yesterday"

num_cols = ["y_lag1", "y_lag7mean", "sales_lag1", "discount_pct", "holiday_flag", "activity_flag",
            "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]
cat_cols = ["dow", "first_category_id"]              # turned into 0/1 dummy columns
dummies = pd.get_dummies(df[cat_cols].astype(str), drop_first=True, dtype=float)

X = pd.concat([df[num_cols], dummies], axis=1)
X = X.loc[:, X.nunique() > 1]          # drop columns that never change (they break the fit)
X = sm.add_constant(X)
y = df["y"]


# ---------- 3. train on the 90 train days, predict the 7 eval days ----------
is_train = df["split"] == "train"
print("train rows:", is_train.sum(), "| eval rows:", (~is_train).sum())

nbd = sm.NegativeBinomial(y[is_train], X[is_train]).fit(disp=0, maxiter=500)
print(nbd.summary())
print(f"\nAIC = {nbd.aic:.1f} | BIC = {nbd.bic:.1f} | alpha = {nbd.params['alpha']:.3f}")


# ---------- 4. save results ----------
pred = df.loc[~is_train, ["store_id", "product_id", "first_category_id", "dt", "y"]].copy()
pred["y_hat"] = np.clip(nbd.predict(X[~is_train]), 0, MAX_HOURS)  # predicted stockout hours

# lam = avg units sold per in-stock hour, per store x product, from TRAIN days only
lam = df[is_train].groupby(["store_id", "product_id"])["lam_day"].mean().rename("lam")
pred = pred.join(lam, on=["store_id", "product_id"])
pred["lam"] = pred["lam"].fillna(pred["lam"].median())
pred["lost_units_hat"] = pred["y_hat"] * pred["lam"]              # expected lost units = hours x rate

os.makedirs(OUT_DIR, exist_ok=True)
with open(f"{OUT_DIR}/nbd_summary.txt", "w") as f:
    f.write(nbd.summary().as_text())
    f.write(f"\nAIC = {nbd.aic:.1f} | BIC = {nbd.bic:.1f}\n")
pred.to_csv(f"{OUT_DIR}/nbd_predictions_eval.csv", index=False)
print(f"\nsaved files in {OUT_DIR}/")
