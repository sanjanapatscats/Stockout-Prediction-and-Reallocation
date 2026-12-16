"""
Zero-Inflated Negative Binomial (ZINB) model for daily stockout hours (8:00-20:00).
Same setup as zero_inflated_poisson.py (same data, features, zero part and train/eval split),
but the count part is Negative Binomial instead of Poisson, so it can handle overdispersion.
Store dummies are included, same as nbd_model.py, so all stores in the city are in one model.

Input:  data/city_<cityId>.parquet  (made by load_data.py, all stores in the city)
Output: results/zinb_summary.txt, results/zinb_predictions_eval.csv,
        results/zinb_by_store.csv, results/zinb_aic_bic.csv
Run:    python zinb_model.py
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP

cityId = 5
maxHours = 12            # 8:00-20:00 window, so y can't be more than 12
outDir = "results"

numCols = ["y_lag1", "y_lag7mean", "sales_lag1", "discount_pct", "holiday_flag", "activity_flag",
           "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]
catCols = ["dow", "first_category_id", "store_id"]
# zero part: which store x product x day rows are "never stocked out" days.
# Same as the ZIP script: recent stockout history is the strongest signal.
inflationCols = ["y_lag1", "y_lag7mean"]


def loadCityData(cityId):
    """Read all stores in the city. Raises an error if the file has no rows."""
    df = pd.read_parquet(f"data/city_{cityId}.parquet")
    if df.empty:
        raise ValueError(f"No rows for city {cityId}")
    return df.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)


def addFeatures(df):
    """Same covariates as NBD and ZIP. Everything is from yesterday or earlier."""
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


def fitModels(y, X, Z, isTrain, maxIter=1000):
    """Plain NBD first (baseline and start values), then ZINB."""
    nbd = sm.NegativeBinomial(y[isTrain], X[isTrain]).fit(disp=0, maxiter=maxIter)
    # statsmodels order for ZINB: inflation params first, then count params, then alpha.
    # nbd.params is already "count params, then alpha", so we just put zeros in front.
    start = np.r_[np.zeros(Z.shape[1]), nbd.params.values]
    zinb = ZeroInflatedNegativeBinomialP(y[isTrain], X[isTrain], exog_infl=Z[isTrain],
                                         inflation="logit", p=2).fit(
        start_params=start, method="bfgs", maxiter=maxIter, disp=0)
    return nbd, zinb


def scoreModel(name, model, y, X, mask, **kw):
    """Predicted mean hours (clipped to 12) and errors on the masked rows."""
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

    nbd, zinb = fitModels(y, X, Z, isTrain)
    print(zinb.summary())
    print(f"\nNBD AIC = {nbd.aic:.1f} | ZINB AIC = {zinb.aic:.1f} | ZINB BIC = {zinb.bic:.1f}")
    nbZeroShare = np.asarray(nbd.predict(X[isTrain], which="prob"))[:, 0].mean()   # NBD's P(y = 0), averaged
    print(f"zero share: actual {(y[isTrain] == 0).mean():.3f} | "
          f"NBD {nbZeroShare:.3f} | "
          f"ZINB {zinb.predict(X[isTrain], exog_infl=Z[isTrain], which='prob-zero').mean():.3f}")
    if not zinb.mle_retvals["converged"]:
        print("warning: ZINB did not converge, try a larger maxIter")
    if zinb.bse.isna().any():
        print("warning: some standard errors are NaN, predictions are still usable")

    # evaluate on the held-out eval days
    ev = ~isTrain
    scoreModel("NBD", nbd, y, X, ev)
    yHat = scoreModel("ZINB", zinb, y, X, ev, exog_infl=Z[ev])

    pred = df.loc[ev, ["store_id", "product_id", "first_category_id", "dt", "y"]].copy()
    pred["y_hat"] = yHat
    pred["p_zero"] = zinb.predict(X[ev], exog_infl=Z[ev], which="prob-zero")

    # lost units = hours x per-hour sales rate (train days only), same as NBD and ZIP
    lam = df[isTrain].groupby(["store_id", "product_id"])["lam_day"].mean().rename("lam")
    pred = pred.join(lam, on=["store_id", "product_id"])
    pred["lam"] = pred["lam"].fillna(pred["lam"].median())
    pred["lost_units_hat"] = pred["y_hat"] * pred["lam"]

    # how well the model does in each store
    byStore = (pred.assign(err=(pred["y"] - pred["y_hat"]).abs())
               .groupby("store_id")
               .agg(rows=("y", "size"), actual_mean_hours=("y", "mean"),
                    predicted_mean_hours=("y_hat", "mean"), mae_zinb=("err", "mean"))
               .round(3))
    print("\nper store (eval days):\n", byStore.to_string())

    os.makedirs(outDir, exist_ok=True)
    with open(f"{outDir}/zinb_summary.txt", "w") as f:
        f.write(zinb.summary().as_text())
        f.write(f"\nNBD AIC = {nbd.aic:.1f} | ZINB AIC = {zinb.aic:.1f} | ZINB BIC = {zinb.bic:.1f}\n")
    pd.DataFrame([{"model": m, "AIC": round(r.aic, 1), "BIC": round(r.bic, 1), "log_likelihood": round(r.llf, 1)}
                  for m, r in [("NBD", nbd), ("ZINB", zinb)]]).to_csv(f"{outDir}/zinb_aic_bic.csv", index=False)
    byStore.to_csv(f"{outDir}/zinb_by_store.csv")
    pred.to_csv(f"{outDir}/zinb_predictions_eval.csv", index=False)
    print(f"\nsaved files in {outDir}/")


if __name__ == "__main__":
    main()
