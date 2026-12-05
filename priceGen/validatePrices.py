"""Sanity checks that the prices make sense in context. Each check returns a dict with a pass flag."""
import numpy as np

from config import globalMaxPrice, globalMinPrice


def checkStapleCorrelation(skuPrices, maxCorr=-0.2):
    """Across the catalog, more staple-like SKUs should be cheaper (negative rank correlation)."""
    corr = skuPrices["basePrice"].rank().corr(skuPrices["stapleScore"].rank())
    return {"name": "stapleVsPriceCorrelation", "value": round(float(corr), 3),
            "rule": f"<= {maxCorr}", "passed": bool(corr <= maxCorr)}


def checkWithinRange(skuPrices, tolerance=1.001):
    """Every price must sit inside its second-level category's LLM range."""
    outside = ((skuPrices["basePrice"] < skuPrices["rangeLow"] / tolerance)
               | (skuPrices["basePrice"] > skuPrices["rangeHigh"] * tolerance))
    # rounding to 0.1 and the global clip can nudge prices slightly; allow 0.1 CNY slack
    slack = ((skuPrices["basePrice"] < skuPrices["rangeLow"] - 0.1)
             | (skuPrices["basePrice"] > skuPrices["rangeHigh"] + 0.1))
    return {"name": "priceInsideCategoryRange", "value": int(slack.sum()),
            "rule": "0 SKUs outside range", "passed": bool(slack.sum() == 0)}


def checkTopStaplesNotExpensive(skuPrices):
    """The top 10% most staple-like SKUs must not be in the top price decile of their own category."""
    topStaples = skuPrices[skuPrices["stapleScore"] >= skuPrices["stapleScore"].quantile(0.9)]
    inCategoryRank = skuPrices.groupby("secondCategoryId")["basePrice"].rank(pct=True)
    share = float((inCategoryRank.loc[topStaples.index] > 0.9).mean())
    return {"name": "topStaplesInTopPriceDecile", "value": round(share, 3),
            "rule": "<= 0.10", "passed": share <= 0.10}


def checkGlobalBounds(skuPrices):
    outside = int(((skuPrices["basePrice"] < globalMinPrice) | (skuPrices["basePrice"] > globalMaxPrice)).sum())
    return {"name": "globalPriceBounds", "value": outside,
            "rule": f"all prices in [{globalMinPrice}, {globalMaxPrice}]", "passed": outside == 0}


def checkWithinThirdCategoryOrdering(skuPrices):
    """Inside a third-level category, price should fall as staple score rises (mean rank correlation)."""
    def groupCorr(group):
        if len(group) < 3:
            return np.nan
        return group["basePrice"].rank().corr(group["stapleScore"].rank())
    meanCorr = float(skuPrices.groupby("thirdCategoryId").apply(groupCorr, include_groups=False).mean())
    return {"name": "withinThirdCategoryOrdering", "value": round(meanCorr, 3),
            "rule": "<= -0.2", "passed": meanCorr <= -0.2}


def runAllChecks(skuPrices):
    checks = [checkStapleCorrelation(skuPrices), checkWithinRange(skuPrices),
              checkTopStaplesNotExpensive(skuPrices), checkGlobalBounds(skuPrices),
              checkWithinThirdCategoryOrdering(skuPrices)]
    return {"checks": checks, "allPassed": all(c["passed"] for c in checks)}
