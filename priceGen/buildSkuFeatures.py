"""Tier 4 inputs: one row per SKU describing how it sells, plus a 'staple score'."""
import numpy as np
import pandas as pd

from config import eveningHours, morningHours, openHoursCount, stapleSignals, tierColumns
from loadData import iterBatches

rawColumnsNeeded = [
    "management_group_id", "first_category_id", "second_category_id", "third_category_id",
    "product_id", "store_id", "sale_amount", "hours_sale", "stock_hour6_22_cnt",
    "discount", "avg_temperature",
]


def summarizeBatch(batch):
    """Sums per SKU for one batch. Sums (not means) so batches can be added together exactly."""
    hours = np.array(batch["hoursSale"].tolist(), dtype=np.float32)  # (rows, 24)
    sales = batch["saleAmount"].to_numpy(dtype=np.float64)
    temp = batch["avgTemperature"].to_numpy(dtype=np.float64)

    work = pd.DataFrame({
        "productId": batch["productId"].to_numpy(),
        "n": 1,
        "nActive": (sales > 0).astype(int),
        "sumSales": sales,
        "sumSales2": sales ** 2,
        "sumTemp": temp,
        "sumTemp2": temp ** 2,
        "sumSalesTemp": sales * temp,
        "sumStockoutHours": batch["stockoutHours"].to_numpy(dtype=np.float64),
        "sumDiscount": batch["discount"].to_numpy(dtype=np.float64),
        "sumActiveHours": (hours > 0).sum(axis=1),
    })
    hourColumns = [f"h{h}" for h in range(24)]
    work[hourColumns] = hours
    return work.groupby("productId").sum()


def readHierarchy(batch):
    """Product -> category ids (one row per product)."""
    return batch[tierColumns].drop_duplicates("productId")


def buildSkuFeatures(parquetPaths):
    """Stream through the data once and return a SKU-level feature table."""
    partialSums, hierarchyParts, storePairs = [], [], []
    for batch in iterBatches(parquetPaths, rawColumnsNeeded):
        partialSums.append(summarizeBatch(batch))
        hierarchyParts.append(readHierarchy(batch))
        storePairs.append(batch[["productId", "storeId"]].drop_duplicates())

    totals = pd.concat(partialSums).groupby(level=0).sum()
    hierarchy = pd.concat(hierarchyParts).drop_duplicates("productId").set_index("productId")
    storePairs = pd.concat(storePairs).drop_duplicates()
    nStoresTotal = storePairs["storeId"].nunique()

    features = hierarchy.join(totals)
    features["nStores"] = storePairs.groupby("productId").size()
    features = addDerivedFeatures(features, nStoresTotal)
    features = addStapleScore(features)
    return features.reset_index()


def pearsonFromSums(n, sx, sy, sxy, sxx, syy):
    """Pearson correlation from running sums; 0 where a SKU has no variance."""
    numerator = n * sxy - sx * sy
    denominator = np.sqrt((n * sxx - sx ** 2) * (n * syy - sy ** 2))
    return np.where(denominator > 0, numerator / np.where(denominator > 0, denominator, 1), 0.0)


def addDerivedFeatures(features, nStoresTotal):
    n = features["n"]
    hourTotals = features[[f"h{h}" for h in range(24)]]
    totalSales = hourTotals.sum(axis=1).replace(0, np.nan)

    features["meanDailySales"] = features["sumSales"] / n
    features["activeDayShare"] = features["nActive"] / n
    features["storeCoverage"] = features["nStores"] / nStoresTotal
    features["activeHoursPerDay"] = features["sumActiveHours"] / n
    features["morningShare"] = (features[[f"h{h}" for h in morningHours]].sum(axis=1) / totalSales).fillna(0)
    features["eveningShare"] = (features[[f"h{h}" for h in eveningHours]].sum(axis=1) / totalSales).fillna(0)
    features["tempCorr"] = pearsonFromSums(
        n, features["sumTemp"], features["sumSales"], features["sumSalesTemp"],
        features["sumTemp2"], features["sumSales2"],
    )
    features["stockoutRate"] = features["sumStockoutHours"] / (n * openHoursCount)
    features["meanDiscount"] = features["sumDiscount"] / n
    return features


def addStapleScore(features):
    """Average percentile rank of the staple signals: 1.0 = sold constantly everywhere, 0.0 = rare."""
    ranks = features[stapleSignals].rank(pct=True)
    features["stapleScore"] = ranks.mean(axis=1)
    return features
