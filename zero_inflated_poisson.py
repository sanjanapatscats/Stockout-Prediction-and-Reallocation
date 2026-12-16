"""
Zero-Inflated Poisson (ZIP) model for daily stockout hours (8:00-20:00).
Same data, features and train/eval split as the NBD script, so results are comparable.
Input:  data/city_<CITY_ID>.parquet  (made by load_data.py, all stores in the city)
Output: results/zip_summary.txt, results/zip_predictions_eval.csv
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.discrete.count_model import ZeroInflatedPoisson

cityId = 5
maxHours = 12            # 8:00-20:00 window, so y can't be more than 12
outDir = "results"

numCols = ["y_lag1", "y_lag7mean", "sales_lag1", "discount_pct", "holiday_flag", "activity_flag",
           "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]
catCols = ["dow", "first_category_id", "store_id"]   # store_id added so AIC matches the other models
# zero part: which store x product x day rows are "never stocked out" days.
# Keep it small: recent stockout history is the strongest signal.
inflationCols = ["y_lag1", "y_lag7mean"]


def loadCityData(cityId):
    """Read all stores in the city. Raises an error if the file has no rows."""
    df = pd.read_parquet(f"data/city_{cityId}.parquet")
    if df.empty:
        raise ValueError(f"No rows for city {cityId}")
    return df.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)


def addFeatures(df):
    """Same covariates as NBD. Everything is from yesterday or earlier."""
    g = df.groupby(["store_id", "product_id"])
    df["y_lag1"] = g["y"].shift(1)
    df["y_lag7mean"] = g["y"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    df["sales_lag1"] = g["sale_amount"].shift(1)
    df["discount_pct"] = 1 - df["discount"]
    df["dow"] = df["dt"].dt.day_of_week
    return df.dropna(subset=["y_lag1", "sales_lag1"])


def buildMatrices(df):
    """Count-model matrix X and zero-model matrix Z."""
    dummies = pd.get_dummies(df[catCols].astype(str), drop_first=True, dtype=float)
    X = pd.concat([df[numCols], dummies], axis=1)
    X = X.loc[:, X.nunique() > 1]
    X = sm.add_constant(X)
    Z = sm.add_constant(df[inflationCols])
    return X, Z


def fitModels(y, X, Z, isTrain, maxIter=500):
    """Poisson first (baseline and start values), then ZIP."""
    pois = sm.Poisson(y[isTrain], X[isTrain]).fit(disp=0, maxiter=maxIter)
    # statsmodels order: inflation params first, then count params
    start = np.r_[np.zeros(Z.shape[1]), pois.params.values]
    zip_ = ZeroInflatedPoisson(y[isTrain], X[isTrain], exog_infl=Z[isTrain], inflation="logit").fit(
        start_params=start, method="bfgs", maxiter=maxIter, disp=0)
    return pois, zip_


def scoreModel(name, model, y, X, Z, mask, **kw):
    """Predicted mean hours (clipped to 12), zero share and errors on the masked rows."""
    pred = np.clip(model.predict(X[mask], **kw), 0, maxHours)
    err = y[mask] - pred
    print(f"{name:8s} MAE {np.abs(err).mean():.3f} | RMSE {np.sqrt((err**2).mean()):.3f}")
    return pred


def main():
    df = addFeatures(loadCityData(cityId))
    X, Z = buildMatrices(df)
    y = df["y"]
    isTrain = df["split"] == "train"
    print("stores:", df["store_id"].nunique(), "| train rows:", isTrain.sum(), "| eval rows:", (~isTrain).sum())

    pois, zip_ = fitModels(y, X, Z, isTrain)
    print(zip_.summary())
    print(f"\nPoisson AIC = {pois.aic:.1f} | ZIP AIC = {zip_.aic:.1f} | ZIP BIC = {zip_.bic:.1f}")
    print(f"zero share: actual {(y[isTrain] == 0).mean():.3f} | "
          f"Poisson {np.exp(-pois.predict(X[isTrain])).mean():.3f} | "
          f"ZIP {zip_.predict(X[isTrain], exog_infl=Z[isTrain], which='prob-zero').mean():.3f}")
    if zip_.bse.isna().any():
        print("warning: some standard errors are NaN, predictions are still usable")

    # evaluate on the held-out eval days
    ev = ~isTrain
    scoreModel("Poisson", pois, y, X, Z, ev)
    yHat = scoreModel("ZIP", zip_, y, X, Z, ev, exog_infl=Z[ev])

    pred = df.loc[ev, ["store_id", "product_id", "first_category_id", "dt", "y"]].copy()
    pred["y_hat"] = yHat
    pred["p_zero"] = zip_.predict(X[ev], exog_infl=Z[ev], which="prob-zero")

    # lost units = hours x per-hour sales rate (train days only), same as NBD
    lam = df[isTrain].groupby(["store_id", "product_id"])["lam_day"].mean().rename("lam")
    pred = pred.join(lam, on=["store_id", "product_id"])
    pred["lam"] = pred["lam"].fillna(pred["lam"].median())
    pred["lost_units_hat"] = pred["y_hat"] * pred["lam"]

    os.makedirs(outDir, exist_ok=True)
    with open(f"{outDir}/zip_summary.txt", "w") as f:
        f.write(zip_.summary().as_text())
        f.write(f"\nPoisson AIC = {pois.aic:.1f} | ZIP AIC = {zip_.aic:.1f} | ZIP BIC = {zip_.bic:.1f}\n")
    pred.to_csv(f"{outDir}/zip_predictions_eval.csv", index=False)
    print(f"\nsaved files in {outDir}/")


if __name__ == "__main__":
    main()