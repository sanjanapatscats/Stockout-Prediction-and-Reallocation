"""Tiers 3-4: turn category price ranges and sales behavior into one base price per SKU, then apply discounts."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from config import (globalMaxPrice, globalMinPrice, quantileNoiseStd, randomSeed,
                    skuWeight, thirdCategoryWeight)


def rankInsideGroup(values, groupKeys):
    """Rank 0..1 inside each group (0 = lowest value). Groups of one get 0.5."""
    grouped = values.groupby(groupKeys)
    rank = grouped.rank(method="average")
    size = grouped.transform("count")
    return ((rank - 1) / (size - 1).where(size > 1, 1)).where(size > 1, 0.5)


def addThirdCategoryRank(features):
    """Tier 3: rank of each third-level category's average staple score among its siblings."""
    thirdStaple = (features.groupby(["secondCategoryId", "thirdCategoryId"])["stapleScore"]
                   .mean().rename("thirdStaple").reset_index())
    thirdStaple["thirdRank"] = rankInsideGroup(thirdStaple["thirdStaple"], thirdStaple["secondCategoryId"])
    return features.merge(thirdStaple[["secondCategoryId", "thirdCategoryId", "thirdRank"]],
                          on=["secondCategoryId", "thirdCategoryId"])


def addSkuRank(features):
    """Tier 4: rank of each SKU's staple score among SKUs of the same third-level category."""
    features["skuRank"] = rankInsideGroup(features["stapleScore"], features["thirdCategoryId"])
    return features


def computePriceQuantile(features):
    """Position (0 = cheap end, 1 = expensive end) inside the category range. High staple score -> cheap."""
    cheapness = thirdCategoryWeight * features["thirdRank"] + skuWeight * features["skuRank"]
    rng = np.random.default_rng([randomSeed, 1])
    noise = rng.normal(0, quantileNoiseStd, len(features))
    return (1 - cheapness + noise).clip(0, 1)


def quantileToPrice(quantile, low, high):
    """Interpolate on a log scale (prices are right-skewed), then round to 0.1 CNY."""
    logPrice = np.log(low) + quantile * (np.log(high) - np.log(low))
    return np.exp(logPrice).round(1).clip(globalMinPrice, globalMaxPrice)


def assignSkuPrices(features, secondLabels):
    """Return one row per SKU with its base price and the pieces that produced it."""
    features = addSkuRank(addThirdCategoryRank(features.copy()))
    features["priceQuantile"] = computePriceQuantile(features)
    features["rangeLow"] = features["secondCategoryId"].map(lambda c: secondLabels[c]["priceLowCny"])
    features["rangeHigh"] = features["secondCategoryId"].map(lambda c: secondLabels[c]["priceHighCny"])
    features["archetype"] = features["secondCategoryId"].map(lambda c: secondLabels[c]["archetype"])
    features["basePrice"] = quantileToPrice(features["priceQuantile"].to_numpy(),
                                            features["rangeLow"].to_numpy(),
                                            features["rangeHigh"].to_numpy())
    return features


def applyPricesToData(parquetPaths, skuPrices, outPath, batchSize=500_000):
    """Stream the original data and write it back with base_price and price (= base_price x discount, discount capped at 1)."""
    basePriceMap = skuPrices.set_index("productId")["basePrice"]
    writer = None
    for path in parquetPaths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batchSize):
            table = pa.Table.from_batches([batch])
            productIds = pd.Series(table.column("product_id").to_numpy())
            basePrice = productIds.map(basePriceMap).to_numpy()
            discount = np.minimum(table.column("discount").to_numpy(), 1.0)
            table = table.append_column("base_price", pa.array(basePrice))
            table = table.append_column("price", pa.array((basePrice * discount).round(2)))
            if writer is None:
                writer = pq.ParquetWriter(outPath, table.schema)
            writer.write_table(table)
    writer.close()
