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
    fits["NBD"] = sm.NegativeBinomial(y, X).fit(disp=0, maxiter=500)
    kz = Z.shape[1]
    nb = fits["NBD"].params
    nb_start = np.r_[nb.drop("alpha").values, np.log(nb["alpha"])]
    print("fitting ZIP, ZINB, ZMIP, ZMINB (a few minutes) ...", flush=True)
    fits["ZINB"] = ZeroMaxInflated(y, X, Z, M, "nb", full=False).fit(np.r_[np.zeros(kz), nb_start])
    print("Trivial")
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

    #Do price prediction:
    last = (test.sort_values(["store_id", "product_id", "dt"])
                .groupby(["store_id", "product_id"]).tail(1)
                .reset_index(drop=True))
    # print(last.head())
    scen = last.copy()
    scen["holiday_flag"] = 0
    scen["activity_flag"] = 0
    scen["precpt"] = 0
    scen["discount_pct"] = 0.0      
    scen["dow"] = 0                 
    scen["avg_temperature"] = 15
    scen["avg_humidity"] = 40
    scen["avg_wind_level"] = 4
    _, X_sc, _, Z_sc = build_matrices(train, scen, use_store)
    zp = fits["ZINB"].predict(X_sc, Z_sc)
    # print(zp.head())
    scen_out = scen[["store_id", "product_id", "first_category_id", "dt"]].copy()
    scen_out["yhat_ZINB"] = zp["y_hat"].values      # expected stockout hours
    scen_out["p_zero"] = zp["p_zero"].values        # P(0 hours)
    scen_out["p_full"] = zp["p_full"].values        # P(all 16 hours)
    scen_out = scen_out.join(lam, on=["store_id", "product_id"])

    yhat_by_pair = dict(zip(zip(scen["store_id"], scen["product_id"]), zp["y_hat"]))
    lam_by_pair = dict(zip(zip(scen["store_id"], scen["product_id"]), scen_out["lam"]))
    stock_by_pair = dict(zip(zip(last["store_id"], last["product_id"]), last["stock_hour6_22_cnt"]))
    print(np.max(list(lam_by_pair.values())), np.min(list(lam_by_pair.values())), np.mean(list(lam_by_pair.values())), np.std(list(lam_by_pair.values())))
    #Map product_id to price
    prices = dict()
    sku_prices = pd.read_csv('skuPrices.csv')
    for _,row in sku_prices.iterrows():
        prod = row['productId']
        p = row['basePrice']
        if prod not in prices: prices[prod]=p
        else: print("duplicate")

    sales = dict()
    real_sales = dict()
    for (store,prod) in yhat_by_pair:
        sales[(store,prod)] = prices[prod]*yhat_by_pair[(store,prod)]*lam_by_pair[(store,prod)]*100
        real_sales[(store,prod)] = prices[prod]*stock_by_pair[(store,prod)]*lam_by_pair[(store,prod)]*100
    ranked = sorted(sales.items(), key=lambda kv: kv[1], reverse=True)
    print(ranked[:5])
    print(f"Total saved with 10 restocks: {np.sum([i[1] for i in ranked[:10]])}")

    real_ranked = sorted(real_sales.items(), key=lambda kv: kv[1], reverse=True)
    print(real_ranked[:5])
    print(f"Total saved with 10 real restocks: {np.sum([i[1] for i in real_ranked[:10]])}")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "official"
    for s in (["official", "70-30", "city14"] if arg == "all" else [arg]):
        run(s)
