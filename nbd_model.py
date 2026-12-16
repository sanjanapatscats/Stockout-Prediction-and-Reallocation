"""
Negative Binomial (NBD) model for daily stockout hours (8:00-20:00), ALL stores in the city.
One model is fit on every store x product in the city. Store dummies (store_id) let each
store have its own baseline level of stockouts, the same way the Poisson notebook does it.

Input:  data/city_<CITY_ID>.parquet  (made by load_data.py)
Output: results/nbd_summary.txt          full model table
        results/nbd_predictions_eval.csv  one row per store x product x eval day (used for allocation)
        results/nbd_by_store.csv          how well the model does in each store
        results/nbd_aic_bic.csv           AIC / BIC / log-likelihood for model comparison
Run:    python nbd_model.py
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm

CITY_ID = 5
MAX_HOURS = 12              # 8:00-20:00 window, so y can't be more than 12
OUT_DIR = "results"

NUM_COLS = ["y_lag1", "y_lag7mean", "sales_lag1", "discount_pct", "holiday_flag", "activity_flag",
            "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]
CAT_COLS = ["dow", "first_category_id", "store_id"]   # turned into 0/1 dummy columns


# ---------- 1. read the data (all stores in the city) ----------
df = pd.read_parquet(f"data/city_{CITY_ID}.parquet")
df = df.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)
print("stores:", df["store_id"].nunique(), "| products:", df["product_id"].nunique(),
      "| store x product pairs:", df.groupby(["store_id", "product_id"]).ngroups)


# ---------- 2. build the covariates ----------
# Everything must be known on the MORNING of the day we predict -> use yesterday's values.
# groupby store x product so one store's history never leaks into another store.
g = df.groupby(["store_id", "product_id"])
df["y_lag1"] = g["y"].shift(1)                                    # stockout hours yesterday
df["y_lag7mean"] = g["y"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())  # avg of last 7 days
df["sales_lag1"] = g["sale_amount"].shift(1)                      # units sold yesterday (normalized)
df["discount_pct"] = 1 - df["discount"]                           # 0 = no discount, 0.2 = 20% off
df["dow"] = df["dt"].dt.day_of_week                               # 0 = Monday ... 6 = Sunday
df = df.dropna(subset=["y_lag1", "sales_lag1"])                   # first day of each store x product has no "yesterday"

dummies = pd.get_dummies(df[CAT_COLS].astype(str), drop_first=True, dtype=float)
X = pd.concat([df[NUM_COLS], dummies], axis=1)
X = X.loc[:, X.nunique() > 1]          # drop columns that never change (they break the fit)
X = sm.add_constant(X)
y = df["y"]


# ---------- 3. train on the 90 train days, predict the 7 eval days ----------
is_train = df["split"] == "train"
print("train rows:", is_train.sum(), "| eval rows:", (~is_train).sum())

nbd = sm.NegativeBinomial(y[is_train], X[is_train]).fit(disp=0, maxiter=500)
print(nbd.summary())
print(f"\nAIC = {nbd.aic:.1f} | BIC = {nbd.bic:.1f} | alpha = {nbd.params['alpha']:.3f}")
if not nbd.mle_retvals["converged"]:
    print("warning: NBD did not converge, try a larger maxiter")


# ---------- 4. predictions for the eval days ----------
pred = df.loc[~is_train, ["store_id", "product_id", "first_category_id", "dt", "y", "y_lag1"]].copy()
pred["y_hat"] = np.clip(nbd.predict(X[~is_train]), 0, MAX_HOURS)  # predicted stockout hours

# lam = avg units sold per in-stock hour, per store x product, from TRAIN days only
lam = df[is_train].groupby(["store_id", "product_id"])["lam_day"].mean().rename("lam")
pred = pred.join(lam, on=["store_id", "product_id"])
pred["lam"] = pred["lam"].fillna(pred["lam"].median())
pred["lost_units_hat"] = pred["y_hat"] * pred["lam"]              # expected lost units = hours x rate

# errors: our model vs. the simple rule "today = yesterday"
pred["err_nbd"] = (pred["y"] - pred["y_hat"]).abs()
pred["err_yesterday"] = (pred["y"] - pred["y_lag1"]).abs()
print(f"\nMAE on eval days: NBD {pred['err_nbd'].mean():.3f} | same as yesterday {pred['err_yesterday'].mean():.3f}")

# the same numbers, one row per store
by_store = pred.groupby("store_id").agg(
    rows=("y", "size"),
    actual_mean_hours=("y", "mean"),
    predicted_mean_hours=("y_hat", "mean"),
    mae_nbd=("err_nbd", "mean"),
    mae_same_as_yesterday=("err_yesterday", "mean"),
).round(3)
print("\nper store (eval days):\n", by_store.to_string())


# ---------- 5. save results ----------
os.makedirs(OUT_DIR, exist_ok=True)
with open(f"{OUT_DIR}/nbd_summary.txt", "w") as f:
    f.write(nbd.summary().as_text())
    f.write(f"\nAIC = {nbd.aic:.1f} | BIC = {nbd.bic:.1f}\n")
pd.DataFrame([{"model": "NBD", "AIC": round(nbd.aic, 1), "BIC": round(nbd.bic, 1),
               "log_likelihood": round(nbd.llf, 1)}]).to_csv(f"{OUT_DIR}/nbd_aic_bic.csv", index=False)
by_store.to_csv(f"{OUT_DIR}/nbd_by_store.csv")
pred.drop(columns=["y_lag1", "err_nbd", "err_yesterday"]).to_csv(f"{OUT_DIR}/nbd_predictions_eval.csv", index=False)
print(f"\nsaved files in {OUT_DIR}/")
