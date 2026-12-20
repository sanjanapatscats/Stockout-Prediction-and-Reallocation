"""
Figure for the report: share of test rows at each number of stockout hours (0..16),
actual vs predicted by the three negative binomial models (NBD, ZINB, zero-and-16-inflated NB).

Run from the same folder as run_models.py (it uses setup_data.py, zmi_count.py and data/):
    python plot_nb_dist.py            # 70-30 split (same split as the ZIP section's Figure 2)
    python plot_nb_dist.py city14     # train city 5, test city 14
Takes about 3-5 minutes (it refits the three models).
Output: results/<split>/nb_distribution.png
"""
import os
import sys
import warnings
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import nbinom
from setup_data import MAX_HOURS, get_split, build_matrices
from zmi_count import ZeroMaxInflated

warnings.filterwarnings("ignore")
M = MAX_HOURS
K = np.arange(M + 1)


def pmf_nbd(res, X):
    """Average predicted P(y = k), k = 0..16, for the plain NBD (P(16) = P(count >= 16))."""
    mu = np.asarray(res.predict(X))
    r = 1 / res.params["alpha"]
    p = r / (r + mu)
    P = nbinom.pmf(K[:M][None, :], r, p[:, None])
    return np.r_[P.mean(axis=0), nbinom.sf(M - 1, r, p).mean()]


def pmf_inflated(res, X, Z):
    """Average predicted P(y = k), k = 0..16, for a ZINB / zero-and-16-inflated NB (capped at 16)."""
    logpi, mu, lf, f, dmu, dal, S = res._pieces(res.params.values, np.asarray(X, float),
                                                 np.asarray(Z, float), None)
    pi = np.exp(logpi)                                   # columns: safe (0), full day (16), normal
    P = np.zeros((len(mu), M + 1))
    P[:, :M] = pi[:, [2]] * f
    P[:, 0] += pi[:, 0]
    P[:, M] = pi[:, 1] + pi[:, 2] * S
    return P.mean(axis=0)


def main(split):
    train, test = get_split(split)
    X_tr, X_te, Z_tr, Z_te = build_matrices(train, test, use_store=split != "city14")
    y = train["y"]
    kz = Z_tr.shape[1]

    print("fitting NBD ...", flush=True)
    nbd = sm.NegativeBinomial(y, X_tr).fit(disp=0, maxiter=500)
    nb_start = np.r_[nbd.params.drop("alpha").values, np.log(nbd.params["alpha"])]
    print("fitting ZINB ...", flush=True)
    zinb = ZeroMaxInflated(y, X_tr, Z_tr, M, "nb", full=False).fit(np.r_[np.zeros(kz), nb_start])
    print("fitting zero-and-16-inflated NB ...", flush=True)
    p = zinb.params.values
    full0 = np.r_[np.log((y == M).mean() + 1e-3), np.zeros(kz - 1)]
    tries = [ZeroMaxInflated(y, X_tr, Z_tr, M, "nb").fit(np.r_[p[:kz], f0, p[kz:]])
             for f0 in (np.r_[-8.0, np.zeros(kz - 1)], full0)]
    zminb = max(tries, key=lambda t: t.llf)

    actual = np.bincount(test["y"].astype(int), minlength=M + 1) / len(test)
    preds = {"NBD": pmf_nbd(nbd, X_te),
             "ZINB": pmf_inflated(zinb, X_te, Z_te),
             "Zero and 16 inflated NB": pmf_inflated(zminb, X_te, Z_te)}
    styles = {"NBD": ("#1f77b4", "o", "-"), "ZINB": ("#d62728", "s", "-"),
              "Zero and 16 inflated NB": ("#2ca02c", "^", "--")}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, ks in zip(axes, (K, K[1:])):
        ax.bar(ks, actual[ks], color="lightgrey", label="Actual")
        for name, pr in preds.items():
            c, m, ls = styles[name]
            ax.plot(ks, pr[ks], color=c, marker=m, linestyle=ls, markersize=4, label=name)
        ax.set_xticks(ks)
        ax.set_xlabel("Stockout hours (6:00 to 22:00)")
        ax.set_ylabel("Share of test rows")
    axes[0].set_title("All values")
    axes[1].set_title("Zoom: 1 to 16 hours")
    axes[0].legend(frameon=False)
    fig.tight_layout()

    out = f"results/{split}"
    os.makedirs(out, exist_ok=True)
    fig.savefig(f"{out}/nb_distribution.png", dpi=200)
    print(f"saved {out}/nb_distribution.png")
    print("share at 0  | actual", round(actual[0], 3), {k: round(v[0], 3) for k, v in preds.items()})
    print("share at 16 | actual", round(actual[M], 3), {k: round(v[M], 3) for k, v in preds.items()})
    pf = zminb.predict(X_te, Z_te)["pi_fullday"]
    print("zero-and-16 NB: average full-day state probability", round(pf.mean(), 4))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "70-30")
