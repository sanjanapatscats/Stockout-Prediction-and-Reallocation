"""
Zero- and 15-inflated Poisson models for daily stockout hours (6:00-22:00, so y is 0..16).
Models fit on the same train rows and compared by AIC/BIC and test error:
    1. Poisson                      (baseline)
    2. Zero-inflated Poisson (ZIP)  (statsmodels)
    3. Zero- and 15-inflated Poisson (custom): extra mass at 0 AND at 15 hours

Split: 70% train / 30% test on city 5 (by date, see splitMode), plus city 14 as a second test set.

Input:  data/city_<cityId>.parquet  (made by load_data.py, all stores in the city; y = stockout hours 6:00-22:00)
Output: results/figures/*.png (graphs for the report),
        results/zip_summary.txt, results/zip_aic_bic.csv, results/zip_test_scores.csv,
        results/zip_predictions_test.csv, results/zip_predictions_city<testCityId>.csv
Run:    python zero_inflated_poisson.py
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import poisson as poissonDist
from statsmodels.base.model import GenericLikelihoodModel
from statsmodels.discrete.count_model import ZeroInflatedPoisson

trainCityId = 5
testCityId = 14           # second test set: a different city, never used for fitting
maxHours = 16             # 6:00-22:00 window = 16 hours, so y can't be more than 16
spikeValue = 16          # the second inflated value (besides 0)
trainShare = 0.7          # 70% train / 30% test
splitMode = "time"        # "time": first 70% of the days train, last 30% test. "random": random 70% of rows.
randomSeed = 42
maxIter = 1000
outDir = "results"
hours = np.arange(maxHours + 1)       # 0..16, used for the predicted distributions

numCols = ["y_lag1", "y_lag7mean", "sales_lag1", "discount_pct", "holiday_flag", "activity_flag",
           "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]
catCols = ["dow", "first_category_id", "store_id"]
# zero part and 15 part: recent stockout history is the strongest signal.
inflationCols = ["y_lag1", "y_lag7mean"]


# ---------- data ----------

def loadCityData(cityId, required=True):
    """Read all stores in the city. Raises an error if the file has no rows (or is missing and required)."""
    path = f"data/city_{cityId}.parquet"
    if not os.path.exists(path):
        if required:
            raise FileNotFoundError(f"{path} not found. Run load_data.py for city {cityId} first.")
        print(f"{path} not found, skipping city {cityId}")
        return None
    df = pd.read_parquet(path)
    if df.empty:
        raise ValueError(f"No rows for city {cityId}")
    return df.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)


def checkTarget(df, name):
    """The target must be the 6:00-22:00 count. Print where the values pile up."""
    y = df["y"]
    print(f"{name}: y from {y.min():.0f} to {y.max():.0f} | share at 0: {(y == 0).mean():.3f} | "
          f"at {spikeValue}: {(y == spikeValue).mean():.3f} | at {maxHours}: {(y == maxHours).mean():.3f}")
    if y.max() > maxHours:
        raise ValueError(f"{name}: y goes above {maxHours}. Is the file built with the 6:00-22:00 window?")
    if y.max() <= 12:
        print(f"warning: {name} never goes above 12. It looks like the old 8:00-20:00 window. "
              f"Re-run load_data.py with the 6:00-22:00 window.")
    top = (y.value_counts(normalize=True).loc[lambda s: s.index >= 13]).sort_values(ascending=False)
    if len(top) and top.index[0] != spikeValue and top.iloc[0] > 3 * (y == spikeValue).mean() + 0.01:
        print(f"warning: {name} piles up at {top.index[0]:.0f} hours ({top.iloc[0]:.3f}), not at {spikeValue}. "
              f"Set spikeValue = {top.index[0]:.0f} at the top of the script.")


def addFeatures(df):
    """Same covariates as before. Everything is from yesterday or earlier."""
    g = df.groupby(["store_id", "product_id"])
    df["y_lag1"] = g["y"].shift(1)
    df["y_lag7mean"] = g["y"].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    df["sales_lag1"] = g["sale_amount"].shift(1)
    df["discount_pct"] = 1 - df["discount"]
    df["dow"] = df["dt"].dt.day_of_week
    return df.dropna(subset=["y_lag1", "sales_lag1"])


def splitTrainTest(df):
    """70% train, 30% test. 'time' keeps the order of days (train on the past, test on the future)."""
    if splitMode == "random":
        rng = np.random.default_rng(randomSeed)
        isTrain = pd.Series(rng.random(len(df)) < trainShare, index=df.index)
    else:
        days = np.sort(df["dt"].unique())
        nTrainDays = int(round(trainShare * len(days)))
        cutoff = days[nTrainDays - 1]
        isTrain = df["dt"] <= cutoff
        print(f"time split: {nTrainDays} train days (up to {pd.Timestamp(cutoff).date()}), "
              f"{len(days) - nTrainDays} test days")
    return isTrain


def buildMatrices(df, columns=None):
    """Count-model matrix X and zero/15-model matrix Z.
    columns=None: build the training matrix. Otherwise line up another city with the training columns
    (stores and categories the model never saw simply get 0, i.e. the baseline)."""
    dummies = pd.get_dummies(df[catCols].astype(str), drop_first=columns is None, dtype=float)
    X = pd.concat([df[numCols], dummies], axis=1)
    if columns is None:
        X = X.loc[:, X.nunique() > 1]
        X = sm.add_constant(X)
    else:
        X["const"] = 1.0
        X = X.reindex(columns=columns, fill_value=0.0)
    Z = sm.add_constant(df[inflationCols])
    return X, Z


# ---------- the custom zero- and 15-inflated Poisson ----------

class ZeroSpikePoisson(GenericLikelihoodModel):
    """Each row is in one of three states: 'always 0', 'always spikeValue', or 'count' (a Poisson).
    State probabilities come from a multinomial logit on Z (the count state is the reference)."""

    def __init__(self, endog, exog, exogInfl, spike, **kwds):
        self.exogInfl = np.asarray(exogInfl, dtype=float)
        self.spike = spike
        self.kX = np.asarray(exog).shape[1]
        self.kZ = self.exogInfl.shape[1]
        zNames = list(exogInfl.columns)
        extra = [f"zero_{c}" for c in zNames] + [f"spike_{c}" for c in zNames]
        super().__init__(endog, exog, extra_params_names=extra, **kwds)

    def stateProbs(self, params, Z):
        g0 = params[self.kX:self.kX + self.kZ]
        g1 = params[self.kX + self.kZ:self.kX + 2 * self.kZ]
        a0, a1 = Z @ g0, Z @ g1
        m = np.maximum(0.0, np.maximum(a0, a1))          # for numerical stability
        e0, e1, ec = np.exp(a0 - m), np.exp(a1 - m), np.exp(-m)
        d = e0 + e1 + ec
        return e0 / d, e1 / d, ec / d                    # P(always 0), P(always spike), P(count)

    def loglikeobs(self, params):
        params = np.asarray(params, dtype=float)
        lam = np.exp(np.clip(np.asarray(self.exog) @ params[:self.kX], -20, 20))
        w0, w1, wc = self.stateProbs(params, self.exogInfl)
        y = np.asarray(self.endog)
        p = wc * poissonDist.pmf(y, lam) + w0 * (y == 0) + w1 * (y == self.spike)
        return np.log(np.maximum(p, 1e-300))

    def predictParts(self, params, X, Z):
        """Mean hours, P(y = 0) and P(y = spike) for each row."""
        params = np.asarray(params, dtype=float)
        lam = np.exp(np.clip(np.asarray(X, dtype=float) @ params[:self.kX], -20, 20))
        w0, w1, wc = self.stateProbs(params, np.asarray(Z, dtype=float))
        pmf = wc[:, None] * poissonDist.pmf(hours[None, :], lam[:, None])
        pmf[:, 0] += w0
        pmf[:, self.spike] += w1
        return {"mean": w1 * self.spike + wc * lam,
                "pZero": w0 + wc * np.exp(-lam),
                "pSpike": w1 + wc * poissonDist.pmf(self.spike, lam),
                "pmfMean": pmf.mean(axis=0)}


# ---------- fitting ----------

def aicBic(result, n):
    """Same formula for every model: AIC = 2k - 2 logL, BIC = k ln(n) - 2 logL."""
    k = len(result.params)
    return 2 * k - 2 * result.llf, k * np.log(n) - 2 * result.llf, result.llf, k


def fitModels(y, X, Z):
    pois = sm.Poisson(y, X).fit(disp=0, maxiter=maxIter)

    # ZIP: statsmodels order is inflation params first, then count params
    start = np.r_[np.zeros(Z.shape[1]), pois.params.values]
    zip_ = ZeroInflatedPoisson(y, X, exog_infl=Z, inflation="logit").fit(
        start_params=start, method="bfgs", maxiter=maxIter, disp=0)

    # zero + 15 model: our order is count params, zero-state params, 15-state params
    p0, p1 = (y == 0).mean(), max((y == spikeValue).mean(), 0.005)
    pc = max(1 - 0.8 * p0 - 0.8 * p1, 0.05)
    g0, g1 = np.zeros(Z.shape[1]), np.zeros(Z.shape[1])
    g0[0], g1[0] = np.log(0.8 * p0 / pc), np.log(0.8 * p1 / pc)
    spike = ZeroSpikePoisson(y, X, Z, spikeValue).fit(
        start_params=np.r_[pois.params.values, g0, g1], method="bfgs", maxiter=maxIter, disp=0)
    return pois, zip_, spike


# ---------- predicting and scoring ----------

def predictPoisson(model, X):
    lam = np.asarray(model.predict(X))
    return {"mean": lam, "pZero": np.exp(-lam), "pSpike": poissonDist.pmf(spikeValue, lam),
            "pmfMean": poissonDist.pmf(hours[None, :], lam[:, None]).mean(axis=0)}


def predictZip(model, X, Z):
    mean = np.asarray(model.predict(X, exog_infl=Z))
    lam = np.asarray(model.predict(X, exog_infl=Z, which="mean-main"))
    notInflated = np.asarray(model.predict(X, exog_infl=Z, which="prob-main"))
    pmf = notInflated[:, None] * poissonDist.pmf(hours[None, :], lam[:, None])
    pmf[:, 0] += 1 - notInflated
    return {"mean": mean,
            "pZero": np.asarray(model.predict(X, exog_infl=Z, which="prob-zero")),
            "pSpike": notInflated * poissonDist.pmf(spikeValue, lam),
            "pmfMean": pmf.mean(axis=0)}


def predictAll(pois, zip_, spike, X, Z):
    return {"Poisson": predictPoisson(pois, X),
            "ZIP": predictZip(zip_, X, Z),
            f"Zero+{spikeValue}": spike.model.predictParts(np.asarray(spike.params), X, Z)}


def scoreModels(preds, y, title):
    """MAE, RMSE (mean prediction clipped to 0..maxHours) and predicted vs actual share at 0 and at the spike."""
    rows = []
    for name, p in preds.items():
        err = y.values - np.clip(p["mean"], 0, maxHours)
        rows.append({"test set": title, "model": name, "MAE": np.abs(err).mean(),
                     "RMSE": np.sqrt((err ** 2).mean()),
                     "pred zero share": np.mean(p["pZero"]), "pred spike share": np.mean(p["pSpike"])})
    out = pd.DataFrame(rows).round(3)
    print(f"\n{title}: actual zero share {(y == 0).mean():.3f} | actual {spikeValue} share {(y == spikeValue).mean():.3f}")
    print(out.drop(columns="test set").to_string(index=False))
    return out


def buildPredictionTable(df, preds, lamRate):
    """One row per test row, with predicted hours from each model and lost units from the zero+spike model."""
    keep = ["store_id", "product_id", "first_category_id", "dt", "y"]
    pred = df[keep].copy()
    for name, p in preds.items():
        pred[f"y_hat_{name}"] = np.clip(p["mean"], 0, maxHours)
    best = preds[f"Zero+{spikeValue}"]
    pred["p_zero"], pred["p_spike"] = best["pZero"], best["pSpike"]
    pred = pred.join(lamRate, on=["store_id", "product_id"])
    pred["lam"] = pred["lam"].fillna(pred["lam"].median())
    pred["lost_units_hat"] = pred[f"y_hat_Zero+{spikeValue}"] * pred["lam"]
    return pred


# ---------- figures ----------

figDir = f"{outDir}/figures"
modelColors = {"Poisson": "#257de0", "ZIP": "#f47230", f"Zero+{spikeValue}": "#00b894"}
modelMarkers = {"Poisson": "o", "ZIP": "s", f"Zero+{spikeValue}": "^"}   # shapes too, so colors are not the only cue
inkPrimary, inkSecondary, gridColor, actualColor = "#191919", "#666666", "#e6e6e6", "#c4c4c4"


def styleAxis(ax, grid="y"):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=inkSecondary, labelsize=9)
    ax.xaxis.label.set_color(inkSecondary)
    ax.yaxis.label.set_color(inkSecondary)
    ax.title.set_color(inkPrimary)
    ax.set_axisbelow(True)
    ax.grid(True, axis=grid, color=gridColor, linewidth=0.8)


def plotDistribution(plt, y, preds, title, path):
    """Actual share of rows at each hour (grey bars) vs what each model implies (lines)."""
    actual = np.bincount(y.astype(int), minlength=maxHours + 1) / len(y) * 100
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1, 1.5]})
    for ax, start, sub in zip(axes, [0, 1], ["all hours", "zoom: 1 to 16 hours, zero left out"]):
        h = hours[start:]
        ax.bar(h, actual[start:], color=actualColor, width=0.8, label="Actual")
        for name, p in preds.items():
            ax.plot(h, p["pmfMean"][start:] * 100, color=modelColors[name], marker=modelMarkers[name], markersize=5.5,
                    linewidth=1.8, markeredgecolor="white", markeredgewidth=1, label=name)
        ax.set_xlabel("Stockout hours in the day (6:00 to 22:00)")
        ax.set_ylabel("Share of rows (%)")
        ax.set_title(sub, fontsize=10, loc="left")
        styleAxis(ax)
    # direct labels: the zero bar and the spike
    axes[0].annotate(f"{actual[0]:.0f}% actual", (0, actual[0]), xytext=(2.2, actual[0] * 0.97), fontsize=9,
                     color=inkPrimary, va="top")
    spikeTop = max([actual[spikeValue]] + [p["pmfMean"][spikeValue] * 100 for p in preds.values()])
    note = f"at {spikeValue} hours:\nactual {actual[spikeValue]:.1f}%\n" + "\n".join(
        f"{n} {p['pmfMean'][spikeValue] * 100:.1f}%" for n, p in preds.items())
    axes[1].annotate(note, (spikeValue, spikeTop), xytext=(0.66, 0.62), textcoords="axes fraction", fontsize=8.5,
                     color=inkPrimary, va="top", arrowprops=dict(arrowstyle="-", color="#999999", lw=0.8))
    for ax in axes:
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(title, x=0.01, ha="left", y=0.995, fontsize=11, color=inkPrimary)
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.94), ncol=len(labels), frameon=False,
               fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def calibrationPoints(pZero, y, bins=10):
    d = pd.DataFrame({"p": np.asarray(pZero), "z": (y.values == 0).astype(float)})
    d["bin"] = pd.qcut(d["p"], bins, duplicates="drop")
    g = d.groupby("bin", observed=True).agg(p=("p", "mean"), z=("z", "mean"))
    return g["p"].values * 100, g["z"].values * 100


def plotCalibration(plt, y, preds, title, path):
    """When a model says 'P(zero) = 80%', how often is the row really zero? Points on the dashed line are ideal."""
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.plot([0, 100], [0, 100], color="#999999", linestyle="--", linewidth=1)
    for name, p in preds.items():
        px, py = calibrationPoints(p["pZero"], y)
        ax.plot(px, py, color=modelColors[name], marker=modelMarkers[name], markersize=6, linewidth=1.8,
                markeredgecolor="white", markeredgewidth=1, label=name)
    ax.set_xlabel("Predicted chance of zero stockout hours (%)")
    ax.set_ylabel("Actual share of zero days (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.text(62, 52, "perfect", fontsize=8.5, color=inkSecondary, rotation=34)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(title, fontsize=10.5, loc="left")
    styleAxis(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plotFitScores(plt, fit, path):
    """AIC on the training rows. Lower is better."""
    fig, ax = plt.subplots(figsize=(7, 2.9))
    names = list(fit["model"])[::-1]
    values = list(fit["AIC"])[::-1]
    bars = ax.barh(names, values, color=[modelColors[n] for n in names], height=0.55)
    for bar, v in zip(bars, values):
        ax.text(v, bar.get_y() + bar.get_height() / 2, f"  {v:,.0f}", va="center", fontsize=9, color=inkPrimary)
    ax.set_xlim(0, max(values) * 1.18)
    ax.set_xlabel("AIC on the training rows (lower is better)")
    ax.set_title("Model fit", fontsize=10.5, loc="left")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    styleAxis(ax, grid="x")
    ax.tick_params(axis="y", labelsize=10, colors=inkPrimary)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plotErrors(plt, scores, path):
    """MAE and RMSE on each test set, one bar per model."""
    scores = scores.reset_index(drop=True)
    sets = list(dict.fromkeys(scores["test set"]))
    models = list(dict.fromkeys(scores["model"]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=False)
    width = 0.26
    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        for j, name in enumerate(models):
            vals = [scores[(scores["test set"] == t) & (scores["model"] == name)][metric].iloc[0] for t in sets]
            xs = np.arange(len(sets)) + (j - (len(models) - 1) / 2) * width
            ax.bar(xs, vals, width=width, color=modelColors[name], edgecolor="white", linewidth=2, label=name)
            for x, v in zip(xs, vals):
                ax.text(x, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, color=inkPrimary)
        ax.set_xticks(np.arange(len(sets)))
        ax.set_xticklabels(sets, fontsize=9)
        ax.set_ylabel(f"{metric} (hours)")
        ax.set_title(metric, fontsize=10.5, loc="left")
        ax.set_ylim(0, scores[metric].max() * 1.15)
        styleAxis(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def makePlots(fit, scores, testSets):
    """Save the figures for the report. Skipped (with a message) if matplotlib is not installed."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping figures (pip install matplotlib)")
        return
    os.makedirs(figDir, exist_ok=True)
    plt.rcParams["font.family"] = "sans-serif"
    for i, (title, (y, preds)) in enumerate(testSets.items()):
        tag = "city" + title.split()[1]
        plotDistribution(plt, y, preds, f"Stockout hours: actual vs model, {title}", f"{figDir}/fig_distribution_{tag}.png")
        if i == 0:
            plotCalibration(plt, y, preds, f"Predicted vs actual chance of zero, {title}", f"{figDir}/fig_zero_calibration.png")
    plotFitScores(plt, fit, f"{figDir}/fig_fit_aic.png")
    plotErrors(plt, scores, f"{figDir}/fig_test_errors.png")
    print(f"saved figures in {figDir}/")


def main():
    df = addFeatures(loadCityData(trainCityId))
    checkTarget(df, f"city {trainCityId}")
    X, Z = buildMatrices(df)
    y = df["y"]
    isTrain = splitTrainTest(df)
    isTest = ~isTrain
    print(f"stores: {df['store_id'].nunique()} | train rows: {isTrain.sum()} | test rows: {isTest.sum()}")

    pois, zip_, spike = fitModels(y[isTrain], X[isTrain], Z[isTrain])
    print(spike.summary())
    if not spike.mle_retvals["converged"]:
        print("warning: zero+spike model did not converge, try a larger maxIter")
    if np.isnan(spike.bse).any():
        print("warning: some standard errors are NaN, predictions are still usable")

    n = int(isTrain.sum())
    fit = pd.DataFrame([dict(zip(["AIC", "BIC", "log_likelihood", "n_params"], aicBic(r, n)), model=m)
                        for m, r in [("Poisson", pois), ("ZIP", zip_), (f"Zero+{spikeValue}", spike)]])
    fit = fit[["model", "AIC", "BIC", "log_likelihood", "n_params"]].round(1)
    print("\nfit on train rows:\n", fit.to_string(index=False))

    # test 1: the 30% held-out part of city 5
    predsTest = predictAll(pois, zip_, spike, X[isTest], Z[isTest])
    titleTest = f"city {trainCityId} test (30%)"
    scores = [scoreModels(predsTest, y[isTest], titleTest)]
    testSets = {titleTest: (y[isTest], predsTest)}
    lamTrain = df[isTrain].groupby(["store_id", "product_id"])["lam_day"].mean().rename("lam")
    predTest = buildPredictionTable(df[isTest], predsTest, lamTrain)

    # test 2: a different city, never used for fitting
    predCity = None
    other = loadCityData(testCityId, required=False)
    if other is not None:
        other = addFeatures(other)
        checkTarget(other, f"city {testCityId}")
        Xo, Zo = buildMatrices(other, columns=list(X.columns))
        predsOther = predictAll(pois, zip_, spike, Xo, Zo)
        titleOther = f"city {testCityId} (other city)"
        scores.append(scoreModels(predsOther, other["y"], titleOther))
        testSets[titleOther] = (other["y"], predsOther)
        lamOther = other.groupby(["store_id", "product_id"])["lam_day"].mean().rename("lam")
        predCity = buildPredictionTable(other, predsOther, lamOther)

    os.makedirs(outDir, exist_ok=True)
    with open(f"{outDir}/zip_summary.txt", "w") as f:
        f.write(zip_.summary().as_text() + "\n\n" + spike.summary().as_text() + "\n")
    fit.to_csv(f"{outDir}/zip_aic_bic.csv", index=False)
    pd.concat(scores).to_csv(f"{outDir}/zip_test_scores.csv", index=False)
    predTest.to_csv(f"{outDir}/zip_predictions_test.csv", index=False)
    if predCity is not None:
        predCity.to_csv(f"{outDir}/zip_predictions_city{testCityId}.csv", index=False)
    makePlots(fit, pd.concat(scores), testSets)
    print(f"\nsaved files in {outDir}/")


if __name__ == "__main__":
    main()