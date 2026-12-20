"""
Fit all six count models on the same setup and compare them.

  Poisson, NBD                     plain count models (statsmodels)
  ZIP, ZINB                        zero-inflated                    (zmi_count.py, full-day part off)
  ZMIP, ZMINB                      zero- AND full-day-inflated      (zmi_count.py)
The four inflated models cap the count at 16 hours, as the data does. The plain Poisson / NBD do not,
so they waste some probability on impossible values above 16; that is part of what we compare.

Target: stockout hours between 6:00 and 22:00 (0..16).
Run one split, or all three:
    python run_models.py official      # dataset's 90 train / 7 test days
    python run_models.py 70-30         # first 70% of days train, last 30% test
    python run_models.py city14        # train on city 5, test on city 14
    python run_models.py all
Output per split, in results/<split>/:
    model_comparison.csv   one row per model: AIC, BIC, test log-likelihood, MAE, RMSE, zero and full-day shares
    summaries.txt          full coefficient tables
    predictions_test.csv   one row per store x product x test day, with every model's prediction
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import nbinom, poisson
from setup_data import MAX_HOURS, get_split, build_matrices
from zmi_count import ZeroMaxInflated

warnings.filterwarnings("ignore")      # statsmodels prints many harmless convergence/overflow notes
M = MAX_HOURS
KEYS = ["store_id", "product_id", "first_category_id", "dt", "y"]


def probs_plain(mu, alpha=None):
    """P(0) and P(>= 16) for a plain Poisson / NB with mean mu."""
    if alpha is None:
        return np.exp(-mu), poisson.sf(M - 1, mu)
    r = 1 / alpha
    p = r / (r + mu)
    return nbinom.pmf(0, r, p), nbinom.sf(M - 1, r, p)


def fit_all(y, X, Z):
    """Fit the six models on the training rows. Each later model starts from an earlier one's estimates,
    which helps the bigger models converge."""
    fits = {}
    print("fitting Poisson, NBD ...", flush=True)
    fits["Poisson"] = sm.Poisson(y, X).fit(disp=0, maxiter=500)
    fits["NBD"] = sm.NegativeBinomial(y, X).fit(disp=0, maxiter=500)
    kz = Z.shape[1]
    pois = fits["Poisson"].params.values
    nb = fits["NBD"].params
    nb_start = np.r_[nb.drop("alpha").values, np.log(nb["alpha"])]
    # start: zero part at 0, full-day part at a small probability, count part from Poisson / NBD
    full0 = np.r_[np.log((y == M).mean() + 1e-3), np.zeros(kz - 1)]
    print("fitting ZIP, ZINB, ZMIP, ZMINB (a few minutes) ...", flush=True)
    fits["ZIP"] = ZeroMaxInflated(y, X, Z, M, "poisson", full=False).fit(np.r_[np.zeros(kz), pois])
    fits["ZINB"] = ZeroMaxInflated(y, X, Z, M, "nb", full=False).fit(np.r_[np.zeros(kz), nb_start])
    # ZMIP / ZMINB contain ZIP / ZINB as a special case (full-day probability = 0), so we start them
    # from the ZIP / ZINB answer. We try two starting points for the full-day part (tiny and ~ the
    # observed share) and keep the better fit, so the bigger model can never end up worse than the smaller one.
    for big, small, dist in (("ZMIP", "ZIP", "poisson"), ("ZMINB", "ZINB", "nb")):
        p = fits[small].params.values
        tries = [ZeroMaxInflated(y, X, Z, M, dist).fit(np.r_[p[:kz], f0, p[kz:]])
                 for f0 in (np.r_[-8.0, np.zeros(kz - 1)], full0)]
        fits[big] = max(tries, key=lambda t: t.llf)
    return fits


def evaluate(name, res, y, X, Z):
    """Test-set numbers for one model."""
    y = np.asarray(y, float)
    if name in ("ZIP", "ZINB", "ZMIP", "ZMINB"):
        pr = res.predict(X, Z)
        y_hat, p0, pM = pr["y_hat"].values, pr["p_zero"].values, pr["p_full"].values
        ll = res.loglikeobs(res.params.values, X, Z, y)
    else:
        mu = np.asarray(res.predict(X))
        alpha = res.params["alpha"] if name == "NBD" else None
        cls = sm.NegativeBinomial if name == "NBD" else sm.Poisson
        ll = cls(y, X).loglikeobs(res.params.values)
        y_hat = np.clip(mu, 0, M)
        p0, pM = probs_plain(mu, alpha)
    err = y - y_hat
    row = {"model": name, "AIC": round(res.aic, 1), "BIC": round(res.bic, 1),
           "train_loglik": round(res.llf, 1),
           "test_loglik_per_row": round(np.mean(ll), 4),   # higher = better; fair across all models
           "MAE": round(np.abs(err).mean(), 3), "RMSE": round(np.sqrt((err ** 2).mean()), 3),
           "pred_share_0": round(np.mean(p0), 3), "actual_share_0": round((y == 0).mean(), 3),
           "pred_share_16": round(np.mean(pM), 3), "actual_share_16": round((y == M).mean(), 3)}
    if name == "NBD":
        row["alpha"] = round(res.params["alpha"], 3)
    if name in ("ZINB", "ZMINB"):
        row["alpha"] = round(np.exp(res.params["log_alpha"]), 3)
    return row, y_hat


def run(split):
    print(f"\n================ split: {split} ================")
    train, test = get_split(split)
    use_store = split != "city14"
    X_tr, X_te, Z_tr, Z_te = build_matrices(train, test, use_store)
    print(f"train rows {len(train)} ({train['dt'].min().date()} to {train['dt'].max().date()}) | "
          f"test rows {len(test)} ({test['dt'].min().date()} to {test['dt'].max().date()}) | "
          f"store dummies: {use_store}")

    fits = fit_all(train["y"], X_tr, Z_tr)
    rows, pred = [], test[KEYS].copy()
    for name, res in fits.items():
        conv = res.converged if hasattr(res, "converged") else res.mle_retvals["converged"]
        row, y_hat = evaluate(name, res, test["y"], X_te, Z_te)
        row["converged"] = conv
        rows.append(row)
        pred[f"yhat_{name}"] = y_hat
    zm = fits["ZMINB"].predict(X_te, Z_te)
    pred["ZMINB_p_zero"], pred["ZMINB_p_full"] = zm["p_zero"].values, zm["p_full"].values

    # lam = units sold per in-stock hour, from the training rows (for the revenue step later)
    lam = train.groupby(["store_id", "product_id"])["lam_day"].mean().rename("lam")
    pred = pred.join(lam, on=["store_id", "product_id"])

    table = pd.DataFrame(rows)
    print(table.to_string(index=False))

    out = f"results/{split}"
    os.makedirs(out, exist_ok=True)
    table.to_csv(f"{out}/model_comparison.csv", index=False)
    pred.to_csv(f"{out}/predictions_test.csv", index=False)
    with open(f"{out}/summaries.txt", "w") as f:
        for name, res in fits.items():
            f.write(f"\n\n######## {name} ########\n")
            f.write(res.summary() if isinstance(res, ZeroMaxInflated) else res.summary().as_text())
    print(f"saved {out}/")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "official"
    for s in (["official", "70-30", "city14"] if arg == "all" else [arg]):
        run(s)
